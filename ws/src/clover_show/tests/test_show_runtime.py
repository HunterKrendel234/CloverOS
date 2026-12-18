"""Exercise the native ROS 2 adapters with ROS endpoints represented by test doubles."""

from __future__ import annotations

import importlib
import math
import select
import socket
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, call, patch

from clover_show.animation import Frame
from clover_show.protocol import StreamDecoder, create_action_message, create_request


class FakeNode:
    def __init__(self, name):
        self.name = name
        self.subscriptions = {}
        self.services = {}
        self.graph_clients = {}
        self.logger = Mock()

    def create_client(self, service_type, name):
        client = Mock()
        self.graph_clients[name] = (service_type, client)
        return client

    def create_service(self, service_type, name, callback):
        self.services[name] = (service_type, callback)

    def create_publisher(self, message_type, name, qos):
        return Mock()

    def create_subscription(self, message_type, name, callback, qos):
        self.subscriptions[name] = (message_type, callback, qos)

    def create_timer(self, period, callback, **kwargs):
        return Mock()

    def get_logger(self):
        return self.logger

    def get_clock(self):
        return SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=100_000_000_000))


class ParameterType:
    PARAMETER_INTEGER = 2
    PARAMETER_DOUBLE = 3


def service_type(name):
    def request(**fields):
        return SimpleNamespace(value=SimpleNamespace(), **fields)

    return type(name, (), {"Request": staticmethod(request), "Response": SimpleNamespace})


def ros_modules(sensor_qos):
    modules = {}

    def add(name, **fields):
        module = ModuleType(name)
        vars(module).update(fields)
        modules[name] = module

    services = {
        "clover_msgs.srv": "GetTelemetry Navigate NavigateGlobal SetAttitude SetLEDEffect SetPosition SetRates SetVelocity",
        "mavros_msgs.srv": "CommandBool CommandLong ParamSetV2 SetMode",
        "rcl_interfaces.srv": "GetParameters",
        "std_srvs.srv": "Trigger",
    }
    for group, names in services.items():
        add(group, **{name: service_type(name) for name in names.split()})
    messages = {
        "geometry_msgs.msg": "PoseStamped PoseWithCovarianceStamped TransformStamped",
        "mavros_msgs.msg": "Altitude PositionTarget State",
        "sensor_msgs.msg": "BatteryState Range",
        "std_msgs.msg": "Bool Float64",
    }
    for group, names in messages.items():
        add(group, **{name: type(name, (SimpleNamespace,), {}) for name in names.split()})
    raw = modules["mavros_msgs.msg"].PositionTarget
    raw.IGNORE_PX, raw.IGNORE_PY, raw.IGNORE_PZ, raw.FRAME_LOCAL_NED = 1, 2, 4, 1
    add("rclpy", ok=lambda: True, init=Mock(), try_shutdown=Mock())
    add("rclpy.node", Node=FakeNode)
    add("rclpy.callback_groups", MutuallyExclusiveCallbackGroup=object)
    add("rclpy.executors", ExternalShutdownException=type("ExternalShutdownException", (Exception,), {}),
        MultiThreadedExecutor=Mock())
    add("rclpy.qos", qos_profile_sensor_data=sensor_qos)
    add("rcl_interfaces.msg", ParameterType=ParameterType)
    add("tf2_ros", StaticTransformBroadcaster=Mock())
    add("ament_index_python.packages", get_package_share_directory=Mock(side_effect=LookupError))
    add("geographiclib.geodesic", Geodesic=SimpleNamespace(WGS84=Mock()))
    return modules


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.sensor_qos = object()
        patcher = patch.dict(sys.modules, ros_modules(self.sensor_qos))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client_module = importlib.import_module("clover_show.client")
        self.failsafe_module = importlib.import_module("clover_show.failsafe")
        self.addCleanup(self._remove_adapters)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "client.ini"
        with patch.object(self.client_module.CloverShowNode, "_git_version", return_value="test"):
            self.node = self.client_module.CloverShowNode(str(self.path))
        self.watchdog = self.failsafe_module.FailsafeNode(config=self.node.config)

    @staticmethod
    def _remove_adapters():
        for name in ("client", "failsafe", "ros_control"):
            sys.modules.pop(f"clover_show.{name}", None)

    def connect_fcu(self, *, armed=False, mode="OFFBOARD"):
        message = SimpleNamespace(connected=True, armed=armed, mode=mode, system_status=4 if armed else 3)
        self.node._state_callback(message)
        self.watchdog._state(message)

    def test_ros_graph_wiring_and_request_fields(self):
        expected = {
            "/navigate": "Navigate", "/navigate_global": "NavigateGlobal", "/set_position": "SetPosition",
            "/set_velocity": "SetVelocity", "/set_attitude": "SetAttitude", "/set_rates": "SetRates",
            "/get_telemetry": "GetTelemetry", "/land": "Trigger", "/simple_offboard/release": "Trigger",
            "/emergency_land": "Trigger", "/led/set_effect": "SetLEDEffect", "/mavros/set_mode": "SetMode",
            "/mavros/cmd/arming": "CommandBool", "/mavros/cmd/command": "CommandLong",
            "/mavros/param/get_parameters": "GetParameters", "/mavros/param/set": "ParamSetV2",
        }
        self.assertEqual({name: cls.__name__ for name, (cls, _) in self.node.graph_clients.items()}, expected)
        self.assertEqual(self.watchdog.services["/emergency_land"][0].__name__, "Trigger")
        self.assertEqual(self.watchdog.subscriptions["/mavros/vision_pose/pose_cov"][0].__name__,
                         "PoseWithCovarianceStamped")
        self.assertEqual(self.node.subscriptions["/emergency"][2], 10)
        for topic, (_, _, qos) in (self.node.subscriptions | self.watchdog.subscriptions).items():
            if topic.startswith(("/mavros/", "/rangefinder/")):
                self.assertIs(qos, self.sensor_qos, topic)
        with patch.object(self.node.control, "call", return_value=None) as call:
            self.node.control.navigate(z=1, frame_id="body", auto_arm=True)
            request = call.call_args.args[1]
            self.assertTrue(request.auto_arm)
            self.assertEqual((request.frame_id, request.z), ("body", 1.0))
            self.assertTrue(math.isnan(request.yaw))
            self.assertGreater(call.call_args.kwargs["timeout"], 7)
            self.node.control.get_params("CAL_GYRO0_ID", "CAL_MAG0_ID")
            self.assertEqual(call.call_args.args[1].names, ["CAL_GYRO0_ID", "CAL_MAG0_ID"])
            self.node.control.set_param("BAT_N_CELLS", integer=3)
            self.assertEqual(call.call_args.args[1].value.integer_value, 3)
            self.node.control.set_led("wipe", 255, 0, 0)
            request = call.call_args.args[1]
            self.assertEqual((request.effect, request.r, request.g, request.b), ("wipe", 255, 0, 0))

    def test_pending_telemetry_serializes_only_the_same_service(self):
        control = self.node.control
        telemetry = control.clients["get_telemetry"]
        pending = Future()
        started = threading.Event()

        def request(_request):
            started.set()
            return pending

        telemetry.call_async.side_effect = request
        landed = Future()
        landed.set_result("land accepted")
        control.clients["land"].call_async.return_value = landed
        with ThreadPoolExecutor(max_workers=1) as executor:
            first = executor.submit(control.get_telemetry, "map")
            try:
                self.assertTrue(started.wait(1.0))
                self.assertIsNone(control.get_telemetry("body", timeout=0.02))
                telemetry.call_async.assert_called_once()
                self.assertEqual(control.call("land", object(), timeout=0.5), "land accepted")
            finally:
                pending.set_result("position")
            self.assertEqual(first.result(timeout=1.0), "position")
        self.assertEqual(control.get_telemetry("body"), "position")
        self.assertEqual(telemetry.call_async.call_count, 2)

    def test_watchdog_tracks_covariance_and_ignores_velocity_only_raw_targets(self):
        self.connect_fcu(armed=True)
        watchdog = self.watchdog
        watchdog.config.set("FAILSAFE", "enabled", True)
        watchdog.config.set("FAILSAFE", "vision_pose_timeout", 2.0)
        watchdog.arm_started = time.monotonic() - 4
        stamp = SimpleNamespace(sec=99, nanosec=500_000_000)
        header = SimpleNamespace(stamp=stamp, frame_id="map")
        pose = SimpleNamespace(position=SimpleNamespace(x=10.0, y=0.0, z=0.0))
        cov_type, callback, _ = watchdog.subscriptions["/mavros/vision_pose/pose_cov"]
        callback(cov_type(header=header, pose=SimpleNamespace(pose=pose)))
        watchdog.local_pose = self.failsafe_module.PoseStamped(header=header, pose=pose)
        raw = self.failsafe_module.PositionTarget(
            header=header, coordinate_frame=1, type_mask=1, position=SimpleNamespace(x=0.0, y=0.0, z=0.0))
        watchdog.setpoint_raw = raw
        watchdog._watchdog()
        self.assertIsNone(watchdog.action)
        raw.type_mask = 0
        watchdog._watchdog()
        self.assertEqual(watchdog.action, "emergency_land")
        watchdog._action_tick()
        request = watchdog.set_attitude_client.call_async.call_args.args[0]
        self.assertFalse(request.auto_arm)
        self.assertEqual(request.frame_id, "body")
        self.assertEqual((request.roll, request.pitch), (0.0, 0.0))

    def test_watchdog_uses_valid_fresh_native_range_then_mavros(self):
        watchdog = self.watchdog
        watchdog._range("mavros", SimpleNamespace(range=0.2, min_range=0.05, max_range=4.0))
        watchdog._range("native", SimpleNamespace(range=0.5, min_range=0.05, max_range=4.0))
        self.assertEqual(watchdog._range_m(time.monotonic()), 0.5)
        watchdog._range("native", SimpleNamespace(range=0.0, min_range=0.05, max_range=4.0))
        self.assertEqual(watchdog._range_m(time.monotonic()), 0.2)
        self.assertTrue(math.isinf(watchdog._range_m(time.monotonic() + 2.0)))

    def test_disabled_watchdog_and_stale_emergency_cannot_send_commands(self):
        self.connect_fcu(armed=False)
        self.watchdog._watchdog()
        self.watchdog._action_tick()
        self.watchdog.mode_client.call_async.assert_not_called()
        self.connect_fcu(armed=True, mode="POSCTL")
        response = self.watchdog._emergency_service(None, SimpleNamespace())
        self.assertFalse(response.success)
        self.connect_fcu(armed=True)
        response = self.watchdog._emergency_service(None, SimpleNamespace())
        self.assertTrue(response.success)
        self.watchdog.state_received -= 5
        self.watchdog._action_tick()
        self.assertIsNone(self.watchdog.action)
        self.watchdog.set_attitude_client.call_async.assert_not_called()

    def test_takeoff_confirms_relative_climb_at_show_speed(self):
        self.connect_fcu(armed=True)
        control = self.node.control = Mock()
        control.get_telemetry.side_effect = [
            SimpleNamespace(connected=True, armed=True, mode="OFFBOARD", x=1.0, y=2.0, z=z)
            for z in (12.0, 12.3, 12.9)
        ]
        self.node.takeoff(1.0, "aruco_map")
        control.navigate.assert_called_once_with(z=1.0, speed=1.5, frame_id="body", auto_arm=True)
        self.assertEqual(control.get_telemetry.call_count, 3)
        control.set_led.assert_called_with("blink_fast", 0, 255, 0)
        self.node.logger.warning.assert_not_called()

    def test_takeoff_timeout_reports_partial_climb_and_keeps_green_indication(self):
        self.connect_fcu(armed=True)
        control = self.node.control = Mock()
        self.node.config.set("FLIGHT", "takeoff_time", 0.07)
        control.get_telemetry.side_effect = [
            SimpleNamespace(connected=True, armed=True, mode="OFFBOARD", x=1.0, y=2.0, z=z)
            if z is not None else None for z in (12.0, 12.1, None, 12.4)
        ]
        with patch.object(self.client_module, "time") as clock:
            clock.monotonic.return_value = self.node._state_received

            def advance(seconds):
                clock.monotonic.return_value += seconds

            clock.sleep.side_effect = advance
            self.node.takeoff(1.0, "aruco_map")
        self.node.logger.warning.assert_called_once()
        warning = self.node.logger.warning.call_args.args[0]
        for detail in ("start_z=12.0", "last_z=12.4", "height=1.0", "samples=2", "OFFBOARD"):
            self.assertIn(detail, warning)
        self.assertEqual(control.set_led.call_args_list, [
            call("wipe", 255, 0, 0), call("blink_fast", 0, 255, 0)])

    def test_takeoff_and_waypoint_timeouts_still_run_fly_and_land(self):
        self.connect_fcu(armed=True)
        self.node.config.set("FLIGHT", "takeoff_time", 0.0)
        self.node.config.set("FLIGHT", "reach_first_point_time", 0.0)
        control = self.node.control = Mock()
        control.get_telemetry.return_value = SimpleNamespace(connected=True, x=0.0, y=0.0, z=0.0)
        landed = threading.Event()
        self.node.land = Mock(side_effect=lambda **kwargs: landed.set())
        self.addCleanup(self.node.runner.stop, wait=True)
        frames = [Frame(i, 1.0, 2.0, 3.0, math.nan, 1, 2, 3, 0.0, action)
                  for i, action in enumerate(("takeoff", "reach", "fly", "land"))]
        self.node.runner.start(frames, time.time())
        self.assertTrue(landed.wait(1.0))
        control.set_position.assert_called_once()
        self.assertEqual(self.node.logger.warning.call_count, 2)
        warnings = self.node.logger.warning.call_args_list
        self.assertIn("samples=0", warnings[0].args[0])
        self.assertIn("reach timed out", warnings[1].args[0])
        control.set_led.assert_any_call("blink_fast", 0, 255, 0)

    def test_takeoff_rejected_or_cancelled_does_not_signal_success(self):
        self.connect_fcu(armed=True)
        control = self.node.control = Mock()
        control.get_telemetry.return_value = SimpleNamespace(connected=True, x=0.0, y=0.0, z=0.0)
        control.navigate.return_value = SimpleNamespace(success=False, message="Arming denied")
        with self.assertRaisesRegex(RuntimeError, "Arming denied"):
            self.node.takeoff(1.0, "map")
        control.set_led.assert_called_with("fill", 0, 0, 0)

        control.set_led.reset_mock()

        def cancel(**kwargs):
            self.node.runner.stop()
            return SimpleNamespace(success=True)

        control.navigate.side_effect = cancel
        self.node.takeoff(1.0, "map")
        control.set_led.assert_called_once_with("wipe", 255, 0, 0)
        self.node.logger.warning.assert_not_called()

    def test_takeoff_and_waypoint_timeouts_require_fresh_armed_offboard_state(self):
        self.connect_fcu(armed=True)
        control = self.node.control = Mock()
        self.node.config.set("FLIGHT", "takeoff_time", 0.0)
        self.node.config.set("FLIGHT", "reach_first_point_time", 0.0)
        control.get_telemetry.return_value = SimpleNamespace(connected=True, x=0.0, y=0.0, z=0.0)
        for action in ("takeoff", "reach", "reach_arm"):
            frame = Frame(0, 1.0, 2.0, 3.0, math.nan, 1, 2, 3, 0.0, action)
            for state in (None, SimpleNamespace(armed=False, mode="OFFBOARD"),
                          SimpleNamespace(armed=True, mode="POSCTL")):
                with self.subTest(action=action, state=state), patch.object(
                        self.node, "connected_state", side_effect=[self.node.fcu_state, state]):
                    with self.assertRaisesRegex(RuntimeError, "disconnected or stale|left armed OFFBOARD"):
                        self.node.execute_frame(frame)
                    if action == "takeoff":
                        control.set_led.assert_called_with("fill", 0, 0, 0)
        self.node.logger.warning.assert_not_called()

    def test_landing_never_disarms_on_timeout(self):
        self.connect_fcu(armed=True)
        control = self.node.control = Mock()
        self.node.config.set("FLIGHT", "land_timeout", 0.0)
        with self.assertRaisesRegex(RuntimeError, "landing has not been confirmed"):
            self.node.land(use_leds=False)
        control.trigger.assert_called_once_with("land")
        control.set_armed.assert_not_called()

    def test_calibration_skips_only_disabled_magnetometer(self):
        control = self.node.control = Mock()
        for values, expected in (
                ([1, 0, 2, 0, 0], "OK"),
                ([1, 0, 2, 1, 5], "OK"),
                ([1, None, 2, 0, None], "OK"),
                ([1, 0, 2, 1, 0], "mag: uncalibrated"),
                ([1, None, 2, 1, 0], "NO_INFO"),
                ([0, 0, 0, 0, 5], "gyro: uncalibrated; acc: uncalibrated")):
            with self.subTest(values=values):
                control.get_params.return_value = values
                self.assertEqual(self.node.calibration_status(), expected)
                control.get_params.assert_called_with(
                    "CAL_GYRO0_ID", "CAL_MAG0_ID", "CAL_ACC0_ID", "SYS_HAS_MAG", "EKF2_MAG_TYPE")

    def test_telemetry_uses_calibration_ids_battery_fallback_and_configured_frame(self):
        self.connect_fcu()
        self.node.config.set("FLIGHT", "frame_id", "aruco_map")
        control = self.node.control = Mock()
        body = SimpleNamespace(connected=True, vx=-0.2, vy=0.0, vz=0.0, roll=0.0, pitch=0.0, yaw=0.0,
                               roll_rate=0.0, pitch_rate=0.0, yaw_rate=0.0)
        pose = SimpleNamespace(connected=True, x=1.0, y=2.0, z=3.0, yaw=0.0, voltage=12.0)
        control.get_telemetry.side_effect = lambda frame: body if frame == "body" else pose
        control.clients = {
            name: Mock() for name in ("navigate", "set_position", "set_rates", "set_mode",
                                      "get_telemetry", "arming", "land", "param_get")
        }
        control.get_params.side_effect = ([1, 0, None, 1, 0], [3.5, 4.5, 3])
        telemetry = self.node.telemetry()
        self.assertEqual(telemetry["calibration_status"], "mag: uncalibrated")
        self.assertEqual(telemetry["battery"], (12.0, 0.5))
        self.assertEqual(telemetry["current_position"], [1.0, 2.0, 3.0, 0.0, "aruco_map"])
        self.assertIn("-0.200", telemetry["selfcheck"][0])
        self.node._battery_callback(SimpleNamespace(voltage=11.0, percentage=0.75))
        self.assertEqual(self.node.telemetry()["battery"], (12.0, 0.75))
        self.node._state_received -= 5
        self.assertEqual(self.node.telemetry()["mode"], "NO_FCU")

    def test_failed_setpoint_and_external_takeover_cancel_route(self):
        self.connect_fcu(armed=True)
        self.node.control = Mock()
        self.node.control.set_position.return_value = SimpleNamespace(success=False, message="Busy")
        with self.assertRaisesRegex(RuntimeError, "Busy"):
            self.node.execute_frame(Frame(0, 1.0, 2.0, 3.0, math.nan, 0, 0, 0, 0.1))
        self.connect_fcu(armed=True, mode="POSCTL")
        self.assertTrue(self.node.runner.cancelled)

    def test_waypoint_reports_rejection_and_requires_armed_offboard_telemetry(self):
        self.connect_fcu(armed=True)
        self.node.config.set("FLIGHT", "reach_first_point_time", 0.03)
        control = self.node.control = Mock()
        frame = Frame(0, 1.0, 2.0, 3.0, math.nan, 0, 0, 0, 0.1, "reach")
        control.navigate.return_value = SimpleNamespace(success=False, message="Can't transform waypoint")
        with self.assertRaisesRegex(RuntimeError, "Can't transform waypoint"):
            self.node.execute_frame(frame)
        control.get_telemetry.assert_not_called()
        self.node.logger.warning.assert_not_called()

        control.navigate.return_value = SimpleNamespace(success=True)
        telemetry = SimpleNamespace(connected=True, armed=True, mode="POSCTL", x=1.0, y=2.0, z=3.0)
        control.get_telemetry.return_value = telemetry
        self.assertFalse(self.node.reach_point(frame, "aruco_36"))
        telemetry.mode = "OFFBOARD"
        self.assertTrue(self.node.reach_point(frame, "aruco_36"))

    def test_reach_arm_continues_only_on_timeout_with_a_valid_waypoint(self):
        self.connect_fcu()
        self.node.config.set("FLIGHT", "takeoff_time", 0.0)
        control = self.node.control = Mock()
        frame = Frame(1, 1.0, 2.0, math.nan, math.nan, 1, 2, 3, 0.1, "reach_arm")
        with self.assertRaisesRegex(RuntimeError, "Invalid waypoint"):
            self.node.execute_frame(frame)
        control.navigate.assert_not_called()

        def arm(**kwargs):
            self.connect_fcu(armed=True)
            return SimpleNamespace(success=True)

        frame.z = 3.0
        control.navigate.side_effect = arm
        self.node.execute_frame(frame)
        self.assertTrue(control.navigate.call_args.kwargs["auto_arm"])
        self.node.logger.warning.assert_called_once()
        self.assertIn("reach_arm timed out", self.node.logger.warning.call_args.args[0])
        control.set_led.assert_called_once_with("fill", 1, 2, 3)

    def test_landing_reports_rejection_and_disconnected_state(self):
        self.connect_fcu(armed=True)
        control = self.node.control = Mock()
        control.trigger.return_value = SimpleNamespace(success=False, message="set_mode unavailable")
        with self.assertRaisesRegex(RuntimeError, "set_mode unavailable"):
            self.node.land(use_leds=False)
        self.node._state_received -= 5
        with self.assertRaisesRegex(RuntimeError, "disconnected or stale"):
            self.node.land(use_leds=False)

    def test_animation_route_schedules_led_off_and_respects_land_indication(self):
        self.connect_fcu(armed=True)
        self.node.config.set("LED", "land_indication", False)
        self.node.runner = Mock(cancelled=False)
        self.node.control.get_telemetry = Mock(return_value=SimpleNamespace(connected=True, x=0.0, y=0.0, z=0.0))
        self.node.animation_path.write_text("show\n0,0,0,0,0,255,10,20\n1,0,0,1,0,255,10,20\n", encoding="utf-8")
        self.node.reload_animation()
        start = time.time() + 5.0
        self.node.network._start_animation(start)
        frames, scheduled = self.node.runner.start.call_args.args
        self.assertEqual(scheduled, start)
        self.assertEqual(frames[-1].action, "led_off")
        self.assertEqual(frames[-1].get_color(), (0, 0, 0))
        with patch.object(self.node, "land") as land:
            self.node.execute_frame(next(frame for frame in frames if frame.action == "land"))
        land.assert_called_once_with(use_leds=False)

    def test_pause_and_scheduled_resume_delay_the_next_frame(self):
        executed = threading.Event()
        runner = self.client_module.SequenceRunner(lambda frame: executed.set())
        self.addCleanup(runner.stop, wait=True)
        runner.start([Frame(0, 0, 0, 0, math.nan, 0, 0, 0, 0.1)], time.time() + 0.15)
        runner.pause()
        self.assertFalse(executed.wait(0.2))
        runner.resume(time.time() + 0.2)
        self.assertFalse(executed.wait(0.1))
        self.assertTrue(executed.wait(1.0))

    def test_config_file_download_and_upload_with_installed_default_symlink(self):
        installed = Path(__file__).resolve().parents[1] / "config" / "client.ini"
        default = installed.read_bytes()
        self.path.unlink()
        try:
            self.path.symlink_to(installed)
        except OSError:
            # Windows hosts without the symlink privilege can still exercise the resolved target check.
            resolve = Path.resolve
            with patch.object(Path, "resolve", lambda path: installed if path == self.path else resolve(path)):
                self.assertEqual(self.node.network._read_file(r"config\client.ini"), default)
        else:
            self.assertEqual(self.node.network._read_file(r"config\client.ini"), default)
        content = b"id = NewDrone\n[FAILSAFE]\nvision_pose_timeout = 1.5\n"
        self.node.network._receive_file({"filepath": "config/client.ini"}, content)
        self.assertFalse(self.path.is_symlink())
        self.assertEqual(installed.read_bytes(), default)
        self.assertEqual(self.node.network.client_id, "newdrone")
        self.assertEqual(self.watchdog.config.failsafe_vision_pose_timeout, 1.5)
        with self.assertRaises(ValueError):
            self.node.network._receive_file({"filepath": "config/client.ini"}, b"[SERVER]\nport = invalid\n")
        self.assertEqual(self.path.read_bytes(), content)

    def test_server_config_update_validates_before_interrupting_playback(self):
        self.node.runner = Mock()
        self.node.network._action("config", {"config": {"SERVER": {"port": {"__value__": -1}}}})
        self.node.runner.stop.assert_not_called()
        self.node.network._action("config", {"config": {"ANIMATION": {"OUTPUT": {"land": {"__value__": False}}}}})
        self.node.runner.stop.assert_called_once_with(wait=True)
        self.assertFalse(self.node.config.animation_output_land)
        self.node.network._action("id", {"new_id": "BenchDrone"})
        self.assertEqual(self.node.network.client_id, "benchdrone")

    def test_git_version_falls_back_to_installed_cloveros_release(self):
        version_file = Path(self.temporary.name) / "clover-version"
        version_file.write_text("v1.8\n", encoding="utf-8")
        with patch.object(self.client_module.subprocess, "check_output", side_effect=OSError), \
                patch.object(self.client_module, "Path", return_value=version_file):
            self.assertEqual(self.node._git_version(), "v1.8")

    def test_laptop_config_request_over_tcp(self):
        self.node.config.set("BROADCAST", "use", False)
        self.node.config.set("TELEMETRY", "transmit", False)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            listener.settimeout(3)
            self.node.config.merge({"SERVER": {"host": "127.0.0.1", "port": listener.getsockname()[1]}})
            self.node.network.start()
            try:
                connection, _ = listener.accept()
                with connection:
                    connection.settimeout(3)
                    request = create_request("config", 12, kwargs={"send_configspec": True})
                    connection.sendall(request[:11])
                    connection.sendall(request[11:])
                    decoder = StreamDecoder()
                    messages = []
                    while not messages:
                        chunk = connection.recv(4096)
                        self.assertTrue(chunk)
                        messages = decoder.feed(chunk)
                    header, payload = messages[0]
                    self.assertEqual(header["request_id"], 12)
                    value = payload["value"]
                    self.assertEqual(value["config"]["FLIGHT"]["frame_id"]["__value__"], "map")
                    self.assertIn("FAILSAFE", value["configspec"])
            finally:
                self.node.network.stop()

    def test_closed_socket_during_shutdown_is_not_reported_as_connection_reset(self):
        network = self.node.network
        self.node.config.set("TELEMETRY", "transmit", False)
        self.node.logger.reset_mock()

        def closed_during_recv(_size):
            network._stop_event.set()
            raise OSError(9, "Bad file descriptor")

        connection = Mock()
        connection.recv.side_effect = closed_during_recv
        with patch.object(network, "_connect", return_value=connection):
            network._run()
        self.node.logger.warning.assert_not_called()
        connection.close.assert_called_once_with()

    def test_udp_discovery_connects_and_persists_the_laptop_endpoint(self):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender, \
                socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            sender.bind(("127.0.0.1", 0))
            # Reserve the discovery port long enough to get an unused number.
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as port_probe:
                port_probe.bind(("127.0.0.1", 0))
                udp_port = port_probe.getsockname()[1]
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            tcp_port = listener.getsockname()[1]
            self.node.config.merge({"SERVER": {"host": "127.0.0.1", "port": 1},
                                    "TELEMETRY": {"transmit": False}, "BROADCAST": {"port": udp_port}})
            announced = create_action_message("server_ip", kwargs={"host": "127.0.0.1", "port": str(tcp_port)})
            self.node.network.start()
            try:
                destination = ("127.0.0.1", udp_port)
                for _ in range(30):
                    sender.sendto(b"\x00\x02[]", destination)
                    sender.sendto(announced, destination)
                    if select.select([listener], [], [], 0.1)[0]:
                        break
                else:
                    self.fail("Clever Show client did not connect after UDP discovery")
                connection, _ = listener.accept()
                with connection:
                    connection.settimeout(3)
                    connection.sendall(create_request("id", "0042"))
                    decoder = StreamDecoder()
                    messages = []
                    while not messages:
                        chunk = connection.recv(4096)
                        self.assertTrue(chunk)
                        messages = decoder.feed(chunk)
                    header, payload = messages[0]
                    self.assertEqual(header["request_id"], "0042")
                    self.assertEqual(payload["value"], self.node.network.client_id)
                self.assertIn(f"port = {tcp_port}", self.path.read_text(encoding="utf-8"))
            finally:
                self.node.network.stop()

    def test_main_cleans_up_after_external_shutdown(self):
        executor = Mock()
        executor.spin.side_effect = self.client_module.ExternalShutdownException
        with patch.object(self.client_module, "MultiThreadedExecutor", return_value=executor), \
                patch.object(self.client_module, "CloverShowNode") as client, \
                patch.object(self.failsafe_module, "FailsafeNode") as watchdog:
            self.client_module.main([])
        client.return_value.control.stopping.set.assert_called_once()
        client.return_value.network.stop.assert_called_once()
        client.return_value.destroy_node.assert_called_once()
        watchdog.return_value.destroy_node.assert_called_once()
        executor.shutdown.assert_called_once()
        self.client_module.rclpy.try_shutdown.assert_called_once()
