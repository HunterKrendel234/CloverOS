"""Tests for peripheral software fallbacks and message construction."""

from __future__ import annotations

import builtins
import ctypes as ct
from concurrent.futures import Future
import math
import sys
import time
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import rclpy
from clover_msgs.msg import LedState
from clover_msgs.srv import GetTelemetry, SetLEDEffect
from mavros_msgs.msg import RCIn, State, StatusText
from mavros_msgs.srv import CommandLong
from rclpy.impl.implementation_singleton import rclpy_implementation
from sensor_msgs.msg import BatteryState, Imu, Range
from std_srvs.srv import SetBool, Trigger

from clover_peripherals.autocalib_node import AutoCalibNode, GRAVITY_M_S2
from clover_peripherals.clover_client import CloverClient
from clover_peripherals.led_node import EFFECTS, LedNode
from clover_peripherals.selfcheck import Selfcheck
from clover_peripherals.vl53l1x_node import VL53L1XNode, _RangingMeasurement, _STApi


class PeripheralTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rclpy.init()

    @classmethod
    def tearDownClass(cls) -> None:
        rclpy.shutdown()

    def _landing_client(self):
        client = CloverClient()
        self.addCleanup(client.destroy_node)
        client.land = Mock(return_value=Trigger.Response(success=True))
        client.get_telemetry = Mock()
        clock = self.enterContext(patch("clover_peripherals.clover_client.time"))
        clock.monotonic.return_value = 0.0

        def advance(seconds):
            clock.monotonic.return_value += seconds

        clock.sleep.side_effect = advance
        return client

    def test_land_wait_allows_initial_offboard_until_landing_and_disarm(self) -> None:
        client = self._landing_client()
        client.get_telemetry.side_effect = [
            GetTelemetry.Response(connected=True, armed=True, mode="OFFBOARD"),
            GetTelemetry.Response(connected=True, armed=True, mode="OFFBOARD"),
            GetTelemetry.Response(connected=True, armed=True, mode="AUTO.LAND"),
            GetTelemetry.Response(connected=True, armed=False, mode="POSCTL"),
        ]
        self.assertIs(client.land_wait(), client.land.return_value)
        client.land.assert_called_once_with()
        self.assertEqual(client.get_telemetry.call_count, 4)

    def test_land_wait_rejects_unexpected_armed_modes(self) -> None:
        client = self._landing_client()
        for modes in (
            ("POSCTL",), ("OFFBOARD", "STABILIZED"),
            ("AUTO.LAND", "OFFBOARD"), ("AUTO.LAND", "POSCTL"),
        ):
            with self.subTest(modes=modes):
                client.get_telemetry.side_effect = [
                    GetTelemetry.Response(connected=True, armed=True, mode=mode) for mode in modes
                ]
                with self.assertRaisesRegex(RuntimeError, f"mode: {modes[-1]}"):
                    client.land_wait()

    def test_land_wait_times_out_if_offboard_persists(self) -> None:
        client = self._landing_client()
        client.get_telemetry.return_value = GetTelemetry.Response(connected=True, armed=True, mode="OFFBOARD")
        with self.assertRaisesRegex(TimeoutError, "Timed out waiting for disarm"):
            client.land_wait(timeout_sec=0.5)

    def test_land_wait_rejects_disconnected_telemetry_before_disarm(self) -> None:
        client = self._landing_client()
        client.get_telemetry.side_effect = [
            GetTelemetry.Response(connected=True, armed=True, mode="OFFBOARD"),
            GetTelemetry.Response(connected=False, armed=False),
        ]
        with self.assertRaisesRegex(RuntimeError, "disconnected or stale"):
            client.land_wait()

    def _calibration_node(self):
        clock = Mock()
        clock.monotonic.return_value = 10.0
        clock.time.return_value = 100.0
        clock_patch = patch("clover_peripherals.autocalib_node.time", clock)
        clock_patch.start()
        self.addCleanup(clock_patch.stop)
        node = AutoCalibNode()
        self.addCleanup(node.destroy_node)

        node._led_client = Mock()
        led_response = Future()
        led_response.set_result(SetLEDEffect.Response(success=True))
        node._led_client.call_async.return_value = led_response
        node._command_client = Mock()
        node._command_client.call_async.side_effect = lambda _request: Future()
        node._on_state(State(connected=True, system_status=3))
        return node, clock

    def _feed_stationary(self, node, clock, duration: float, distance: float = 0.1):
        start = clock.monotonic.return_value
        message = Imu()
        message.linear_acceleration.z = GRAVITY_M_S2
        for index in range(round(duration * 10) + 1):
            clock.monotonic.return_value = start + index / 10.0
            node._on_state(State(connected=True, system_status=3))
            node._on_range(Range(range=distance))
            node._on_imu(message)

    def _request_manual_calibration(self, node, clock, distance: float = 0.1):
        node._on_range(Range(range=distance))
        self.assertTrue(node._on_trigger(Trigger.Request(), Trigger.Response()).success)
        self.assertEqual(node._phase, "prechecking")
        node._command_client.call_async.assert_not_called()
        self._feed_stationary(node, clock, 2.1, distance)
        node._tick()
        self.assertEqual(node._phase, "starting_led")

    def _start_calibration(self):
        node, clock = self._calibration_node()
        self._request_manual_calibration(node, clock)
        node._tick()
        return node, clock

    def _advance_with_fcu_heartbeat(self, node, clock, when: float) -> None:
        while clock.monotonic.return_value < when:
            clock.monotonic.return_value = min(clock.monotonic.return_value + 1.0, when)
            node._on_state(State(connected=True, system_status=3))

    def _assert_calibration_command(self, request, params: tuple[float, ...]) -> None:
        self.assertEqual(request.command, 241)
        self.assertEqual(tuple(getattr(request, f"param{i}") for i in range(1, 8)), params)

    def test_autocalib_sends_gyro_then_level_and_confirms_via_statustext(self) -> None:
        node, clock = self._start_calibration()
        self._assert_calibration_command(
            node._command_client.call_async.call_args.args[0], (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        )
        node._on_status(StatusText(text="[cal] calibration done: gyro"))
        self._feed_stationary(node, clock, 1.1)
        node._tick()
        node._command_client.call_async.assert_called_once()

        node._future.set_result(CommandLong.Response(success=True, result=0))
        node._tick()
        node._tick()
        self.assertEqual(node._command_client.call_async.call_count, 2)
        self._assert_calibration_command(
            node._command_client.call_async.call_args.args[0], (0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0)
        )

        node._future.set_result(CommandLong.Response(success=True, result=0))
        node._tick()
        node._on_status(StatusText(text="calibration complete"))
        self._feed_stationary(node, clock, 1.1)
        node._tick()
        self.assertEqual(node._last_result, "gyro and level horizon calibration completed")

    def test_autocalib_requires_a_new_calibrating_to_standby_transition_per_stage(self) -> None:
        node, clock = self._start_calibration()
        for stage in range(2):
            node._future.set_result(CommandLong.Response(success=True, result=0))
            node._tick()
            node._on_state(State(connected=True, system_status=3))
            self._feed_stationary(node, clock, 1.1)
            node._tick()
            self.assertEqual(node._command_client.call_async.call_count, stage + 1)
            self.assertEqual(node._last_result, "")
            node._on_state(State(connected=True, system_status=2))
            node._on_state(State(connected=True, system_status=3))
            self._feed_stationary(node, clock, 1.1)
            node._tick()
        self.assertEqual(node._command_client.call_async.call_count, 2)
        self.assertEqual(node._last_result, "gyro and level horizon calibration completed")

    def test_autocalib_fails_immediately_on_motion_or_rejected_command(self) -> None:
        for failure in ("motion during calibration", "PX4 command was rejected"):
            with self.subTest(failure=failure):
                node, _ = self._start_calibration()
                node._on_state(State(connected=True, system_status=2))
                node._on_state(State(connected=True, system_status=3))
                if failure == "motion during calibration":
                    node._on_status(StatusText(text=failure))
                else:
                    node._future.set_result(CommandLong.Response(success=False, result=2))
                    node._tick()
                self.assertIn(failure, node._last_result)
                self.assertEqual(node._phase, "restore_indicator")
                node._command_client.call_async.assert_called_once()

    def test_autocalib_starts_for_finite_and_below_minimum_ground_range(self) -> None:
        for distance, expected_baseline in ((0.25, 0.25), (-math.inf, 0.0)):
            with self.subTest(distance=distance):
                node, clock = self._calibration_node()
                self._request_manual_calibration(node, clock, distance)
                self.assertEqual(node._range_baseline, expected_baseline)
                node._tick()
                node._command_client.call_async.assert_called_once()

    def test_autocalib_uses_near_ground_readings_with_stationary_precheck(self) -> None:
        node, clock = self._calibration_node()
        close = Range(min_range=0.0, max_range=0.05, range=0.018)
        node._on_ground_range(close)
        self.assertTrue(node._on_trigger(Trigger.Request(), Trigger.Response()).success)
        sample = Imu()
        sample.linear_acceleration.z = GRAVITY_M_S2
        start = clock.monotonic.return_value
        for step in range(22):
            clock.monotonic.return_value = start + 0.1 * step
            node._on_state(State(connected=True, system_status=3))
            node._on_ground_range(close)
            node._on_imu(sample)
        node._tick()
        self.assertEqual(node._phase, "starting_led")
        self.assertAlmostEqual(node._range_baseline, 0.018)

    def test_autocalib_defaults_to_paused_with_no_idle_polling_or_imu(self) -> None:
        node, clock = self._calibration_node()
        self._advance_with_fcu_heartbeat(node, clock, 10.0 + 2.0 * node._interval)
        node._on_range(Range(range=0.05))
        node._status_tick()
        self.assertEqual(node._public_state(clock.monotonic.return_value), "paused")
        self.assertTrue(node._timer.is_canceled())
        self.assertIsNone(node._imu_sub)
        self.assertIsNone(node._status_sub)
        node._led_client.call_async.assert_not_called()
        node._command_client.call_async.assert_not_called()
        self.assertTrue(node._on_trigger(Trigger.Request(), Trigger.Response()).success)
        self.assertEqual(node._phase, "prechecking")
        self.assertIsNotNone(node._imu_sub)
        node._command_client.call_async.assert_not_called()
        self._feed_stationary(node, clock, 2.1, distance=0.05)
        node._tick()
        self.assertEqual(node._phase, "starting_led")
        node._tick()
        node._command_client.call_async.assert_called_once()
        self.assertFalse(node._timer.is_canceled())
        self.assertIsNotNone(node._status_sub)
        node._on_set_paused(SetBool.Request(data=True), SetBool.Response())
        node._tick()
        self.assertTrue(node._timer.is_canceled())
        self.assertIsNone(node._status_sub)

    def _feed_preflight(self, node, clock, *, range_m=0.05, gyro_x=0.0, tilt=False, imu=True) -> None:
        node._on_set_paused(SetBool.Request(data=False), SetBool.Response())
        due = node._schedule.next_due
        self._advance_with_fcu_heartbeat(node, clock, due - 3.0)
        node._status_tick()
        self.assertIsNotNone(node._imu_sub)
        message = Imu()
        message.linear_acceleration.z = GRAVITY_M_S2
        message.angular_velocity.x = gyro_x
        if tilt:
            message.linear_acceleration.x = GRAVITY_M_S2 / 2.0
            message.linear_acceleration.z = GRAVITY_M_S2 * math.sqrt(0.75)
        for remaining in range(30, -1, -1):
            clock.monotonic.return_value = due - remaining / 10.0
            node._on_range(Range(range=range_m))
            if imu:
                node._on_imu(message)

    def test_manual_calibration_rejects_moving_or_armed_vehicle_before_command(self) -> None:
        for armed in (False, True):
            with self.subTest(armed=armed):
                node, clock = self._calibration_node()
                node._on_range(Range(range=0.1))
                self.assertTrue(node._on_trigger(Trigger.Request(), Trigger.Response()).success)
                if armed:
                    node._on_state(State(connected=True, armed=True, system_status=4))
                else:
                    end = node._deadline + 0.1
                    self._advance_with_fcu_heartbeat(node, clock, end)
                    node._on_range(Range(range=0.1))
                    moving = Imu()
                    moving.linear_acceleration.z = GRAVITY_M_S2
                    moving.angular_velocity.x = 0.1
                    node._on_imu(moving)
                node._tick()
                self.assertEqual(node._phase, "waiting")
                node._led_client.call_async.assert_not_called()
                node._command_client.call_async.assert_not_called()

    def test_periodic_calibration_requires_finite_ground_range_and_stationary_level_imu(self) -> None:
        for readings in (
            {"imu": False}, {"gyro_x": 0.1}, {"tilt": True},
            {"range_m": -math.inf}, {"range_m": 0.10}, {"range_m": math.nan},
        ):
            with self.subTest(readings=readings):
                node, clock = self._calibration_node()
                self._feed_preflight(node, clock, **readings)
                node._status_tick()
                node._led_client.call_async.assert_not_called()
                node._command_client.call_async.assert_not_called()
                self.assertTrue(node._timer.is_canceled())
                self.assertIsNone(node._imu_sub)

    def test_periodic_rechecks_vehicle_state_before_first_command(self) -> None:
        for change in ("armed", "imu stale", "range lost"):
            with self.subTest(change=change):
                node, clock = self._calibration_node()
                self._feed_preflight(node, clock)
                node._status_tick()
                self.assertEqual(node._phase, "starting_led")
                if change == "armed":
                    node._on_state(State(connected=True, armed=True, system_status=4))
                elif change == "imu stale":
                    clock.monotonic.return_value += 0.4
                    node._on_range(Range(range=0.05))
                else:
                    node._on_range(Range(range=math.nan))
                node._tick()
                node._command_client.call_async.assert_not_called()
                self.assertEqual(node._phase, "restore_indicator")

    def test_periodic_calibration_sends_first_stage_and_rejects_motion_before_second(self) -> None:
        node, clock = self._calibration_node()
        self._feed_preflight(node, clock)
        node._status_tick()
        node._tick()
        node._command_client.call_async.assert_called_once()
        node._future.set_result(CommandLong.Response(success=True))
        node._tick()
        node._on_status(StatusText(text="calibration done"))
        message = Imu()
        message.linear_acceleration.z = GRAVITY_M_S2
        for _ in range(9):
            clock.monotonic.return_value += 0.1
            node._on_range(Range(range=0.05))
            node._on_imu(message)
            node._tick()
        clock.monotonic.return_value += 0.15
        node._on_range(Range(range=0.05))
        message.angular_velocity.x = 0.1
        node._on_imu(message)
        node._tick()
        node._command_client.call_async.assert_called_once()
        self.assertIn("stationary", node._last_result)

    def test_autocalib_skips_and_rejects_invalid_ground_range(self) -> None:
        for distance, age in ((0.26, 0.0), (math.inf, 0.0), (math.nan, 0.0), (0.1, 2.1), (None, 0.0)):
            with self.subTest(distance=distance, age=age):
                node, clock = self._calibration_node()
                due = clock.monotonic.return_value + node._initial_delay
                self._advance_with_fcu_heartbeat(node, clock, due - age)
                if distance is not None:
                    node._on_range(Range(range=distance))
                self._advance_with_fcu_heartbeat(node, clock, due)
                node._tick()
                response = node._on_trigger(Trigger.Request(), Trigger.Response())
                self.assertFalse(response.success)
                self.assertIn("дрон на земле", response.message)
                self.assertEqual(node._phase, "waiting")
                node._led_client.call_async.assert_not_called()
                node._command_client.call_async.assert_not_called()

    def test_autocalib_aborts_for_movement_or_lost_range_and_restores_led(self) -> None:
        cases = (
            ("starting_led", math.nan),
            ("command_pending", math.inf),
            ("waiting_status", 0.19),  # On ground, but more than 4 cm from baseline.
            ("settling", 0.26),  # Within 4 cm, but above the ground threshold.
            ("settling", None),  # Range becomes stale before stage two.
        )
        for phase, distance in cases:
            with self.subTest(phase=phase, distance=distance):
                node, clock = self._calibration_node()
                node._on_led_state(LedState(effect="fill", r=12, g=34, b=56, active=True))
                self._request_manual_calibration(node, clock, 0.24)
                if phase != "starting_led":
                    node._tick()
                if phase in {"waiting_status", "settling"}:
                    node._future.set_result(CommandLong.Response(success=True, result=0))
                    node._tick()
                if phase == "settling":
                    node._on_status(StatusText(text="calibration done"))

                if distance is None:
                    clock.monotonic.return_value += node._range_timeout + 0.1
                    node._tick()
                else:
                    node._on_range(Range(range=distance))
                self.assertEqual(node._phase, "restore_indicator")
                self.assertEqual(node._last_result, "rangefinder changed during calibration; calibration aborted")
                self.assertEqual(node._command_client.call_async.call_count, int(phase != "starting_led"))
                requests = [call.args[0] for call in node._led_client.call_async.call_args_list]
                self.assertEqual(
                    [(request.effect, request.r, request.g, request.b) for request in requests],
                    [("blink_fast", 255, 100, 0), ("flash", 255, 0, 0)],
                )
                clock.monotonic.return_value += node._failure_hold + 0.1
                node._tick()
                restored = node._led_client.call_async.call_args.args[0]
                self.assertEqual((restored.effect, restored.r, restored.g, restored.b), ("fill", 12, 34, 56))
                node._tick()
                self.assertEqual(node._phase, "waiting")

    def test_led_effects_and_rainbow_colors(self) -> None:
        self.assertEqual(
            EFFECTS,
            {
                "fill",
                "blink",
                "blink_fast",
                "fade",
                "wipe",
                "flash",
                "rainbow",
                "rainbow_fill",
            },
        )
        for position in range(255):
            color = LedNode._rainbow(position)
            self.assertEqual(len(color), 3)
            self.assertTrue(all(0 <= channel <= 255 for channel in color))

    def test_led_falls_back_when_ws281x_library_is_missing(self) -> None:
        original_import = builtins.__import__

        def import_without_ws281x(name, *args, **kwargs):
            if name == "rpi_ws281x":
                raise ImportError("hardware library unavailable in test")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=import_without_ws281x):
            node = LedNode()
        try:
            self.assertFalse(node._hardware_enabled)
            self.assertIsNone(node._driver)
            self.assertEqual(node._effect, "fill")
        finally:
            node.destroy_node()

    def test_led_renders_startup_color_and_clears_strip_after_ros_shutdown(self) -> None:
        driver = Mock()
        ws281x = SimpleNamespace(
            PixelStrip=Mock(return_value=driver), Color=lambda *rgb: rgb, WS2811_STRIP_GRB=0,
        )
        declare_parameter = LedNode.declare_parameter

        def declare_startup_rgb(self, name, *args, **kwargs):
            if name == "startup_rgb":
                return SimpleNamespace(value=[12, 24, 36])
            return declare_parameter(self, name, *args, **kwargs)

        with patch.dict(sys.modules, {"rpi_ws281x": ws281x}), patch.object(
            LedNode, "declare_parameter", declare_startup_rgb
        ):
            node = LedNode()
        try:
            driver.begin.assert_called_once()
            self.assertEqual(ws281x.PixelStrip.call_args.kwargs["strip_type"], ws281x.WS2811_STRIP_GRB)
            driver.setPixelColor.assert_any_call(0, (12, 24, 36))
            driver.show.assert_called_once()
            self.assertEqual(node._last_state, ("fill", 12, 24, 36, True))

            request = SetLEDEffect.Request(effect="fill", r=1, g=2, b=3)
            self.assertTrue(node._set_effect(request, SetLEDEffect.Response()).success)
            self.assertEqual(node._last_state, ("fill", 1, 2, 3, True))
            self.assertTrue(node._animation_timer.is_canceled())
            self.assertEqual(node._heartbeat_timer.timer_period_ns, 500_000_000)
            driver.reset_mock()
            with patch.object(node, "_state_publisher") as publisher:
                for _ in range(10):
                    node._set_effect(request, SetLEDEffect.Response())
                    node._animate()
                publisher.publish.assert_not_called()
                node._publish_state()
                publisher.publish.assert_called_once()
            driver.setPixelColor.assert_not_called()
            driver.show.assert_not_called()
        finally:
            driver.reset_mock()
            with patch.object(rclpy, "ok", return_value=False), patch.object(node, "_state_publisher") as publisher:
                node.destroy_node()
                publisher.publish.assert_not_called()
        driver.setPixelColor.assert_any_call(0, (0, 0, 0))
        driver.show.assert_called_once()

    def test_rangefinder_stays_silent_without_hardware(self) -> None:
        node = self._rangefinder_node()
        self.assertIsNone(node._worker)
        node._publish_sample()
        node._publisher.publish.assert_not_called()

    def test_led_notifications_only_change_on_fcu_rc_and_mode_events(self) -> None:
        now = 10.0
        with patch("clover_peripherals.led_node.time", SimpleNamespace(monotonic=lambda: now)):
            with patch.object(LedNode, "_initialize_strip"):
                node = LedNode()
            self.addCleanup(node.destroy_node)

            self.assertEqual(node._last_state, ("fill", 255, 255, 255, True))
            state = State(connected=True, mode="STABILIZED")
            node._on_fcu_state(state)
            self.assertEqual(node._effect, "rainbow")

            manual = SetLEDEffect.Request(effect="fill", r=12, g=34, b=56)
            node._set_effect(manual, SetLEDEffect.Response())
            node._on_fcu_state(state)
            node._on_rc(RCIn(channels=[0, 1000, 1000, 1000]))
            node._check_rc()
            self.assertEqual(node._last_state, ("fill", 12, 34, 56, True))

            node._on_rc(RCIn(channels=[1000, 1500, 2000, 2200]))
            self.assertEqual(node._last_state, ("fill", 12, 34, 56, True))
            now += 2.1
            node._check_rc()
            node._on_rc(RCIn(channels=[1500] * 4))
            self.assertEqual(node._last_state, ("fill", 12, 34, 56, True))
            for mode, color in (
                ("ACRO", (245, 155, 0)),
                ("ALTCTL", (255, 255, 40)),
                ("POSCTL", (50, 100, 220)),
                ("OFFBOARD", (220, 20, 250)),
            ):
                with self.subTest(mode=mode):
                    state.mode = mode
                    node._on_fcu_state(state)
                    self.assertEqual((node._effect, node._color), ("fill", color))

            now += 2.1
            node._check_rc()
            self.assertEqual(node._color, (220, 20, 250))
            state.mode = "POSCTL"
            node._on_fcu_state(state)
            self.assertEqual(node._color, (50, 100, 220))
            for mode in ("AUTO.LAND", "AUTO.RTL", "AUTO.MISSION", "RATTITUDE"):
                state.mode = mode
                node._on_fcu_state(state)
                self.assertEqual(node._color, (50, 100, 220))
            node._on_rc(RCIn(channels=[1500] * 4))
            now += 2.1
            node._check_rc()
            self.assertEqual(node._effect, "rainbow")
            node._set_effect(manual, SetLEDEffect.Response())
            node._on_fcu_state(State(connected=False))
            self.assertFalse(node._user_effect_active)
            self.assertEqual((node._effect, node._color), ("blink", (255, 50, 50)))

    def _led_with_user_effect(self):
        with patch.object(LedNode, "_initialize_strip"):
            node = LedNode()
        self.addCleanup(node.destroy_node)
        node._on_fcu_state(State(connected=True, mode="POSCTL"))
        request = SetLEDEffect.Request(effect="blink", r=12, g=34, b=56)
        self.assertTrue(node._set_effect(request, SetLEDEffect.Response()).success)
        return node

    def test_led_preserves_user_effect_through_flight_and_disarmed_return(self) -> None:
        node = self._led_with_user_effect()
        for auto_mode in ("AUTO.LAND", "AUTO.RTL", "AUTO.MISSION"):
            with self.subTest(auto_mode=auto_mode):
                for mode, armed in (("OFFBOARD", True), (auto_mode, True), ("POSCTL", False)):
                    node._on_fcu_state(State(connected=True, mode=mode, armed=armed))
                    self.assertEqual((node._effect, node._color), ("blink", (12, 34, 56)))

    def test_led_rc_mode_switch_overrides_user_effect(self) -> None:
        node = self._led_with_user_effect()
        node._on_fcu_state(State(connected=True, mode="STABILIZED"))
        self.assertEqual(node._last_state, ("fill", 30, 180, 50, True))
        node._on_fcu_state(State(connected=True, mode="OFFBOARD"))
        self.assertEqual(node._last_state, ("fill", 220, 20, 250, True))

    def test_led_pilot_takeover_overrides_user_effect(self) -> None:
        for mode in ("OFFBOARD", "AUTO.LAND"):
            with self.subTest(mode=mode):
                node = self._led_with_user_effect()
                node._on_fcu_state(State(connected=True, mode=mode, armed=True))
                node._on_fcu_state(State(connected=True, mode="POSCTL", armed=True))
                self.assertEqual(node._last_state, ("fill", 50, 100, 220, True))

    def test_led_low_battery_uses_cell_voltage_or_pack_voltage_on_transitions(self) -> None:
        with patch.object(LedNode, "_initialize_strip"):
            node = LedNode()
        self.addCleanup(node.destroy_node)
        node._on_fcu_state(State(connected=True, mode="STABILIZED"))
        node._on_battery(BatteryState(voltage=11.4, cell_voltage=[1.9, 3.7, 3.8]))
        self.assertEqual(node._effect, "rainbow")
        low_cells = BatteryState(voltage=11.4, cell_voltage=[3.55, 4.0, 4.0])
        node._on_battery(low_cells)
        self.assertEqual((node._effect, node._color), ("blink_fast", (255, 0, 0)))

        node._set_effect(SetLEDEffect.Request(effect="fill", r=42), SetLEDEffect.Response())
        node._on_battery(low_cells)
        node._on_battery(BatteryState(voltage=math.nan))
        self.assertEqual(node._color, (42, 0, 0))
        node._on_battery(BatteryState(voltage=11.4))
        self.assertEqual(node._effect, "rainbow")
        node._on_battery(BatteryState(voltage=10.65))
        self.assertEqual((node._effect, node._color), ("blink_fast", (255, 0, 0)))

    def test_led_coalesces_fcu_errors_without_restarting_flash(self) -> None:
        clock = self.enterContext(patch("clover_peripherals.led_node.time"))
        clock.monotonic.return_value = 10.0
        with patch.object(LedNode, "_initialize_strip"):
            node = LedNode()
        self.addCleanup(node.destroy_node)
        node._on_fcu_status(StatusText(severity=3, text="[lpe] vision position timeout"))
        node._on_fcu_status(StatusText(severity=4, text="warning"))
        self.assertEqual((node._effect, node._color), ("fill", (255, 255, 255)))
        error = StatusText(severity=3, text="PX4 sensor error")
        with patch.object(node, "_state_publisher") as publisher:
            node._on_fcu_status(error)
            self.assertEqual((node._effect, node._color), ("flash", (255, 0, 0)))
            self.assertFalse(node._animation_timer.is_canceled())
            clock.monotonic.return_value = 10.2
            node._on_fcu_status(error)
            self.assertEqual(node._effect_started, 10.0)
            publisher.publish.assert_called_once()
            node._animate()
            clock.monotonic.return_value = 10.6
            node._animate()
            self.assertEqual((node._effect, node._color), ("fill", (255, 255, 255)))
            self.assertTrue(node._animation_timer.is_canceled())
            count = publisher.publish.call_count
            node._on_fcu_status(error)
            self.assertEqual(publisher.publish.call_count, count)
        clock.monotonic.return_value = 15.0
        node._on_fcu_status(error)
        self.assertEqual(node._effect, "flash")

    def _rangefinder_node(self):
        with patch.dict(sys.modules, {"VL53L1X": None}):
            node = VL53L1XNode()
        self.addCleanup(node.destroy_node)
        self.enterContext(patch.object(node, "_publisher"))
        return node

    def test_rangefinder_publishes_first_and_following_samples_without_clamping(self) -> None:
        node = self._rangefinder_node()
        for status, distance in ((0, 0.05), (6, 1.25), (11, 4.0)):
            node._queue_sample(time.monotonic(), distance, status)
            node._publish_sample()
        messages = [call.args[0] for call in node._publisher.publish.call_args_list]
        self.assertEqual(len(messages), 3)
        for message, distance in zip(messages, (0.05, 1.25, 4.0)):
            self.assertAlmostEqual(message.range, distance, places=6)
            self.assertEqual(message.header.frame_id, "rangefinder")
            self.assertEqual(message.radiation_type, Range.INFRARED)
            self.assertAlmostEqual(message.field_of_view, 0.471239)
            self.assertEqual((message.min_range, message.max_range), (0.0, 4.0))
        stamps = [(msg.header.stamp.sec, msg.header.stamp.nanosec) for msg in messages]
        self.assertEqual(stamps, sorted(set(stamps)))

    def test_rangefinder_skips_rejected_or_expired_samples_without_replay(self) -> None:
        node = self._rangefinder_node()
        node._queue_sample(time.monotonic(), 1.2, 0)
        node._publish_sample()
        for distance, status in (
            (1.2, 3), (1.2, 2), (1.2, 7), (math.nan, 0), (math.inf, 0), (0.0, 0), (4.1, 0)
        ):
            node._queue_sample(time.monotonic(), distance, status)
            node._publish_sample()
        node._queue_sample(time.monotonic() - node._measurement_period_ms / 1000.0 - 0.02, 1.3, 0)
        node._publish_sample()
        node._publisher.publish.assert_called_once()
        node._queue_sample(time.monotonic(), 0.5, 0)
        node._publish_sample()
        self.assertEqual(node._publisher.publish.call_count, 2)
        self.assertEqual(node._publisher.publish.call_args.args[0].range, 0.5)

    def test_rangefinder_uses_configured_statuses_for_both_topics(self) -> None:
        node = self._rangefinder_node()
        with patch.object(node, "_ground_publisher") as ground:
            for status in (0, 3, 6, 7, 11):
                node._queue_sample(time.monotonic(), 0.018, status)
                node._publish_sample()
            self.assertEqual(node._publisher.publish.call_count, 3)
            self.assertEqual(ground.publish.call_count, 3)
            self.assertEqual(node._publisher.publish.call_args.args[0].max_range, 4.0)
            self.assertAlmostEqual(ground.publish.call_args.args[0].max_range, 0.05)
            self.assertAlmostEqual(ground.publish.call_args.args[0].range, 0.018)
            node._pass_statuses.add(7)
            node._queue_sample(time.monotonic(), 0.82, 7)
            node._publish_sample()
            self.assertAlmostEqual(node._publisher.publish.call_args.args[0].range, 0.82)

    def test_selfcheck_rejects_duplicate_timestamps_on_range_topic(self) -> None:
        first = Range(min_range=0.0, max_range=4.0, range=0.5)
        first.header.stamp.sec = 1
        second = Range(min_range=0.0, max_range=4.0, range=0.75)
        second.header.stamp.sec = 2
        check = SimpleNamespace(range_samples=[(9.8, first), (9.9, second)])
        ok, detail = Selfcheck.range_status(check, 10.0)
        self.assertTrue(ok)
        self.assertIn("0.75 m", detail)
        check.range_samples.append((10.0, second))
        ok, detail = Selfcheck.range_status(check, 10.0)
        self.assertFalse(ok)
        self.assertIn("duplicate", detail)

    def test_native_rangefinder_uses_reference_settings_and_fresh_st_sample(self) -> None:
        library = Mock()
        initialise_argtypes = [ct.c_uint8, ct.c_uint8]
        library.initialise.argtypes = initialise_argtypes
        library.VL53L1_SetPresetMode.return_value = 0
        library.VL53L1_SetDistanceMode.return_value = 0
        library.VL53L1_SetMeasurementTimingBudgetMicroSeconds.return_value = 0
        library.VL53L1_SetLimitCheckValue.return_value = 0
        library.VL53L1_SetInterMeasurementPeriodMilliSeconds.return_value = 0
        library.VL53L1_StartMeasurement.side_effect = [-4, 0]
        library.VL53L1_GetMeasurementDataReady.return_value = 0
        library.VL53L1_ClearInterruptAndStartMeasurement.return_value = 0
        api = _STApi(library)
        self.assertIs(library.initialise.argtypes, initialise_argtypes)
        self.assertIs(library.initialise.restype, ct.c_void_p)
        self.assertEqual(library.stopRanging.argtypes, [ct.c_void_p])
        api.start(42, 3, 100, 0.4)
        library.VL53L1_SetPresetMode.assert_called_once_with(42, 3)
        library.VL53L1_SetDistanceMode.assert_called_once_with(42, 3)
        library.VL53L1_SetMeasurementTimingBudgetMicroSeconds.assert_called_once_with(42, 100000)
        library.VL53L1_SetLimitCheckValue.assert_called_once_with(42, 1, 26214)
        self.assertEqual([call.args for call in library.VL53L1_SetInterMeasurementPeriodMilliSeconds.call_args_list],
                         [(42, 104), (42, 105)])
        self.assertIsNone(api.read(42))
        library.VL53L1_GetRangingMeasurementData.assert_not_called()

        def ready(_device, result):
            ct.cast(result, ct.POINTER(ct.c_uint8)).contents.value = 1
            return 0

        def read(_device, result):
            sample = ct.cast(result, ct.POINTER(_RangingMeasurement)).contents
            sample.distance_mm, sample.range_status = 1250, 7
            return 0

        library.VL53L1_GetMeasurementDataReady.side_effect = ready
        library.VL53L1_GetRangingMeasurementData.side_effect = read
        sample = api.read(42)
        self.assertEqual((sample.distance_mm, sample.range_status), (1250, 7))
        library.VL53L1_ClearInterruptAndStartMeasurement.assert_called_once_with(42)

    def test_rangefinder_falls_back_when_st_api_is_unavailable(self) -> None:
        wrapper = SimpleNamespace(_TOF_LIBRARY=object(), VL53L1X=Mock())
        for error in (AttributeError("missing ST symbol"), OSError("ST API unavailable")):
            with (
                self.subTest(error=error),
                patch.dict(sys.modules, {"VL53L1X": wrapper}),
                patch("clover_peripherals.vl53l1x_node._STApi", side_effect=error),
                patch.object(VL53L1XNode, "_read_loop") as read_loop,
                patch.object(VL53L1XNode, "get_logger") as get_logger,
            ):
                node = VL53L1XNode()
                node.destroy_node()
                read_loop.assert_called_once_with(wrapper.VL53L1X, None)
                self.assertIn(str(error), get_logger.return_value.warning.call_args.args[0])

    def test_rangefinder_blocking_read_leaves_ros_callbacks_free(self) -> None:
        reading = Event()
        release = Event()
        sensor = Mock(spec=["open", "set_timing", "start_ranging", "get_distance",
                            "get_range_status", "stop_ranging", "close"])

        def blocking_distance():
            reading.set()
            release.wait(2.0)
            return 1200

        sensor.get_distance.side_effect = blocking_distance
        sensor.get_range_status.return_value = 0
        with patch.dict(sys.modules, {"VL53L1X": SimpleNamespace(VL53L1X=lambda **_: sensor)}):
            node = VL53L1XNode()
        publisher = Mock()
        try:
            self.assertTrue(reading.wait(1.0))
            self.assertFalse(release.is_set())
            with patch.object(node, "_publisher", publisher):
                node._publish_sample()
            publisher.publish.assert_not_called()
            self.assertEqual(
                [call[0] for call in sensor.method_calls[:4]],
                ["open", "set_timing", "start_ranging", "get_distance"],
            )
            sensor.set_timing.assert_called_once_with(100000, 104)
            sensor.start_ranging.assert_called_once_with(3)
        finally:
            release.set()
            node.destroy_node()
        sensor.stop_ranging.assert_called_once()
        sensor.close.assert_called_once()

    def test_rangefinder_exits_during_shutdown_without_retrying_publish(self) -> None:
        node = self._rangefinder_node()
        with patch.object(rclpy, "ok", return_value=False):
            node._queue_sample(time.monotonic(), 1.2, 0)
        node._publish_sample()
        node._publisher.publish.assert_not_called()
        node._queue_sample(time.monotonic(), 1.2, 0)
        node._publisher.publish.side_effect = rclpy_implementation.RCLError("context is invalid")
        with patch.object(rclpy, "ok", side_effect=[True, False]):
            node._publish_sample()
        node._publisher.publish.assert_called_once()


if __name__ == "__main__":
    unittest.main()
