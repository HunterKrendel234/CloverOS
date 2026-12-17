"""Exercise the native ROS 2 adapters with ROS endpoints represented by test doubles."""

from __future__ import annotations

import csv
import importlib
import math
import select
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from clover_show.animation import Frame
from clover_show.protocol import StreamDecoder, create_action_message, create_message, create_request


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
        ready = self.node.control.clients["height_ready"]
        ready.call_async.return_value.result.return_value = SimpleNamespace(success=True, message="session-1")
        self.watchdog = self.failsafe_module.FailsafeNode(config=self.node.config)

    @staticmethod
    def _remove_adapters():
        for name in ("client", "failsafe", "ros_control"):
            sys.modules.pop(f"clover_show.{name}", None)

    def connect_fcu(self, *, armed=False, mode="OFFBOARD"):
        message = SimpleNamespace(connected=True, armed=armed, mode=mode, system_status=4 if armed else 3)
        self.node._state_callback(message)
        self.watchdog._state(message)

    def request(self, name, request_id):
        with patch.object(self.node.network, "_send") as send:
            packet = create_request(name, request_id)
            self.node.network._process_message(*StreamDecoder().feed(packet)[0])
            send.assert_called_once()
            header, payload = StreamDecoder().feed(send.call_args.args[0])[0]
        self.assertEqual(header["message-type"], "response")
        self.assertEqual(header["requested_value"], name)
        self.assertEqual(header["request_id"], request_id)
        self.assertIs(type(header["request_id"]), type(request_id))
        return payload["value"]

    def upload_animation(self, data):
        packet = create_message(data, "binary", "message", {"action": "filetransfer", "filepath": "animation.csv"})
        self.node.network._process_message(*StreamDecoder().feed(packet)[0])

    def wait_for_queue(self):
        runner = self.node.runner
        with runner._condition:
            self.assertTrue(runner._condition.wait_for(lambda: bool(runner._frames), timeout=1))

    def test_registration_ids_and_time_round_trip(self):
        for request_id in ("0042", "id-1", 42):
            with self.subTest(request_id=request_id):
                self.assertEqual(self.request("id", request_id), self.node.network.client_id)
                self.assertTrue(self.request("clover_dir", request_id))
                with patch.object(time, "time", return_value=12345.25):
                    self.assertEqual(self.request("time", request_id), 12345.25)

    def test_bad_csv_cannot_leave_last_animation_ready_for_start(self):
        self.connect_fcu()
        self.node.runner = Mock()
        self.node.control.get_telemetry = Mock(return_value=SimpleNamespace(connected=True, x=0, y=0, z=0))
        self.upload_animation(b"show\n0,0,0,0,0,0,0,0\n1,0,0,1,0,0,0,0\n")
        self.assertEqual(self.node.animation.state, "OK")
        self.upload_animation(b"x" * (csv.field_size_limit() + 1))
        self.assertIn("CSV", self.node.animation.state)
        self.node.network._action("start", {"time": str(time.time())})
        self.node.runner.start.assert_not_called()

    def test_ground_level_must_be_finite_when_checked(self):
        self.connect_fcu()
        self.node.runner = Mock()
        self.node.control.get_telemetry = Mock(return_value=SimpleNamespace(connected=True, x=0, y=0, z=0))
        self.upload_animation(b"show\n0,0,0,0,0,0,0,0\n1,0,0,1,0,0,0,0\n")
        for ground in ("nan", "-inf"):
            with self.subTest(ground=ground):
                self.node.config.set("ANIMATION", "ground_level", ground)
                self.node.network._action("start", {"time": str(time.time())})
                with self.assertRaisesRegex(self.client_module.FrameServiceError, "No playable frames"):
                    self.node.runner.start.call_args.args[0]()
                self.node.runner.start.reset_mock()
        self.node.config.set("ANIMATION", "ground_level", "current")
        self.node.config.set("FLIGHT", "frame_id", "aruco_map")
        self.node.network._action("start", {"time": "12345.25"})
        self.assertTrue(self.node.runner.start.call_args.args[0]())
        self.node.control.get_telemetry.assert_called_with("aruco_map")
        self.node.runner.start.assert_called_once()
        self.assertEqual(self.node.runner.start.call_args.args[1], 12345.25)

    def test_ros_graph_wiring_and_request_fields(self):
        expected = {
            "/navigate": "Navigate", "/navigate_global": "NavigateGlobal", "/set_position": "SetPosition",
            "/set_velocity": "SetVelocity", "/set_attitude": "SetAttitude", "/set_rates": "SetRates",
            "/get_telemetry": "GetTelemetry", "/land": "Trigger", "/simple_offboard/release": "Trigger",
            "/simple_offboard/height_ready": "Trigger",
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

    def test_takeoff_uses_relative_climb_and_landing_never_disarms_on_timeout(self):
        self.connect_fcu(armed=True)
        control = self.node.control = Mock()
        self.node.config.set("FLIGHT", "takeoff_time", 0.0)
        position = SimpleNamespace(connected=True, x=1.0, y=2.0, z=12.0)
        control.get_telemetry.return_value = position
        with self.assertRaisesRegex(RuntimeError, "climb"):
            self.node.takeoff(1.0, "aruco_map")
        control.navigate.assert_called_once_with(z=1.0, frame_id="body", auto_arm=True)
        self.node.config.set("FLIGHT", "land_timeout", 0.0)
        with self.assertRaisesRegex(RuntimeError, "landing has not been confirmed"):
            self.node.land(use_leds=False)
        control.trigger.assert_called_once_with("land")
        control.set_armed.assert_not_called()

    def test_selfcheck_and_start_reject_unconfirmed_height_without_dispatch(self):
        self.connect_fcu()
        self.upload_animation(b"show\n0,0,0,0,0,0,0,0\n1,0,0,1,0,0,0,0\n")
        control = self.node.control
        pose = SimpleNamespace(connected=True, x=0, y=0, z=0, vx=0, vy=0, vz=0,
                               pitch=0, roll=0, yaw=0, pitch_rate=0, roll_rate=0, yaw_rate=0)
        control.get_telemetry = Mock(return_value=pose)
        runner = self.node.runner
        self.addCleanup(runner.stop, wait=True)
        runner._execute = Mock()
        for reply, reason in ((None, "unavailable"), (SimpleNamespace(success=False, message="reset"), "reset"),
                              (SimpleNamespace(success=True, message=""), "session unavailable")):
            with self.subTest(reply=reply), patch.object(control, "call", return_value=reply) as call:
                check = self.request("selfcheck", "0042")
                for action, args in (("start", {"time": time.time()}), ("takeoff", {}), ("takeoff_z", {"z": "1"})):
                    with self.assertLogs("clover_show.client", level="ERROR"):
                        self.node.network._action(action, args)
                        runner._thread.join(2)
                    self.assertFalse(runner._thread.is_alive())
                    self.assertTrue(runner.cancelled)
                    self.assertFalse(runner._frames)
                    self.assertIn(reason, runner.last_task)
                    runner._execute.assert_not_called()
                self.assertIn(reason, str(check))
                self.assertEqual([c.args[0] for c in call.call_args_list], ["height_ready"] * 4)
        with patch.object(control, "get_telemetry", return_value=None), \
                patch.object(control, "get_params", return_value=[None] * 3):
            self.assertEqual(self.request("telemetry", 42)["last_task"], runner.last_task)
        self.assertEqual(self.request("selfcheck", 42), "OK")
        self.node.network._action("takeoff", {})
        runner._thread.join(2)
        runner._execute.assert_called_once()
        self.assertEqual(runner.last_task, "No task")

    def test_reader_can_dispatch_stop_while_height_check_is_pending(self):
        self.connect_fcu()
        runner = self.node.runner
        self.addCleanup(runner.stop, wait=True)
        checking, release, stopped = threading.Event(), threading.Event(), threading.Event()
        self.addCleanup(release.set)
        runner._execute = Mock()

        def delayed_confirmation():
            checking.set()
            release.wait(3)
            return SimpleNamespace(success=True, message="session-1")

        def reader():
            decoder = StreamDecoder()
            for command in ("takeoff", "stop"):
                if command == "stop":
                    checking.wait(2)
                packet = create_action_message(command)
                self.node.network._process_message(*decoder.feed(packet)[0])
            stopped.set()

        with patch.object(self.node.control, "height_ready", side_effect=delayed_confirmation):
            thread = threading.Thread(target=reader)
            thread.start()
            try:
                self.assertTrue(checking.wait(1))
                self.assertTrue(stopped.wait(1), "Stop was blocked by the height RPC on the reader")
                self.assertTrue(runner.cancelled)
            finally:
                release.set()
                thread.join(2)
                runner.stop(wait=True)
        self.assertTrue(runner.cancelled)
        self.assertFalse(runner._frames)
        runner._execute.assert_not_called()
        self.node.control.clients["navigate"].call_async.assert_not_called()

    def test_stop_does_not_wait_for_start_telemetry(self):
        self.connect_fcu()
        self.upload_animation(b"show\n0,0,0,0,0,0,0,0\n1,0,0,1,0,0,0,0\n")
        runner = self.node.runner
        self.addCleanup(runner.stop, wait=True)
        runner._execute = Mock()
        for action in ("start", "takeoff_z"):
            entered, release = threading.Event(), threading.Event()

            def wait_for_pose(_frame):
                entered.set()
                release.wait(2)
                return SimpleNamespace(connected=True, x=0, y=0, z=0)

            self.node.control.get_telemetry = Mock(side_effect=wait_for_pose)
            packet = create_action_message(action, kwargs={"time": time.time(), "z": 1.0})
            worker = threading.Thread(target=self.node.network._process_message,
                                      args=StreamDecoder().feed(packet)[0])
            worker.start()
            try:
                self.assertTrue(entered.wait(1))
                worker.join(0.5)
                self.assertFalse(worker.is_alive())
                self.node.network._process_message(*StreamDecoder().feed(create_action_message("stop"))[0])
                self.assertTrue(runner.cancelled)
            finally:
                release.set()
                worker.join(2)
                runner._thread.join(2)
            runner._execute.assert_not_called()

    def test_delayed_response_aborts_instead_of_bursting_waypoints(self):
        runner = self.node.runner
        frames = [Frame(i, i, 0, 1, math.nan, 0, 0, 0, 0.05, "fly") for i in range(6)]
        with patch.object(time, "time", return_value=100.0) as clock:
            runner._execute = Mock(side_effect=lambda frame: setattr(clock, "return_value", 100.215))
            with self.assertLogs("clover_show.client", level="ERROR"):
                runner.start(frames, 100.0)
                runner._thread.join(2)
        runner._execute.assert_called_once_with(frames[0])
        self.assertTrue(runner.cancelled)
        self.assertIn("Missed CSV motion deadline", runner.last_task)

    def test_scheduled_start_rejects_recovered_height_in_different_session(self):
        self.connect_fcu()
        self.upload_animation(b"show\n0,0,0,0,0,0,0,0\n1,0,0,1,0,0,0,0\n")
        self.node.config.set("LED", "use", False)
        runner = self.node.runner
        self.addCleanup(runner.stop, wait=True)
        control = self.node.control
        control.get_telemetry = Mock(return_value=SimpleNamespace(connected=True, x=0, y=0, z=0))
        control.height_ready = Mock(side_effect=[
            SimpleNamespace(success=True, message="before"),
            SimpleNamespace(success=True, message="recovered")])
        with self.assertLogs("clover_show.client", level="ERROR"):
            self.node.network._action("start", {"time": time.time() + 0.1})
            runner._thread.join(2)
        self.assertTrue(runner.cancelled)
        self.assertIn("Height reference changed", runner.last_task)
        self.assertEqual(control.height_ready.call_count, 2)
        for key in ("navigate", "set_position", "arming", "land"):
            control.clients[key].call_async.assert_not_called()

    def test_stop_during_final_height_check_prevents_submission(self):
        self.connect_fcu()
        runner = self.node.runner
        self.addCleanup(runner.stop, wait=True)
        control = self.node.control
        control.get_telemetry = Mock(return_value=SimpleNamespace(connected=True, x=0, y=0, z=0))

        def check():
            if control.height_ready.call_count == 2:
                self.node.network._action("stop", {})
            return SimpleNamespace(success=True, message="session-1")

        control.height_ready = Mock(side_effect=check)
        self.node.network._action("takeoff_z", {"z": "1.5"})
        runner._thread.join(2)
        self.assertTrue(runner.cancelled)
        self.assertEqual(control.height_ready.call_count, 2)
        self.assertEqual(runner.last_task, "No task")
        control.clients["navigate"].call_async.assert_not_called()

    def test_same_height_session_checks_only_first_motion(self):
        self.connect_fcu(armed=True)
        self.node.config.set("LED", "use", False)
        runner = self.node.runner
        self.addCleanup(runner.stop, wait=True)
        clients = self.node.control.clients
        clients["set_position"].call_async.return_value.result.return_value = SimpleNamespace(success=True)
        frames = [Frame(i, 1, 2, 1, math.nan, 0, 0, 0, 0, act)
                  for i, act in enumerate(("stand", "arm", "fly", "fly"))]
        self.node.network._queue_flight(frames, time.time(), runner.stop_count)
        runner._thread.join(2)
        self.assertEqual(clients["height_ready"].call_async.call_count, 2)
        self.assertEqual(clients["set_position"].call_async.call_count, 3)
        self.assertEqual(runner.last_task, "No task")

    def test_led_only_animation_needs_no_height_or_motion_request(self):
        self.connect_fcu()
        self.upload_animation(b"show\n0,0,0,0,0,255,0,0\n1,0,0,0,0,0,255,0\n")
        runner = self.node.runner
        self.addCleanup(runner.stop, wait=True)
        control = self.node.control
        control.get_telemetry = Mock(return_value=SimpleNamespace(connected=True, x=0, y=0, z=0))
        control.height_ready = Mock(return_value=None)
        control.set_led = Mock()
        self.node.network._action("start", {"time": time.time()})
        runner._thread.join(2)
        self.assertFalse(runner._thread.is_alive())
        self.assertEqual([call.args for call in control.set_led.call_args_list],
                         [("fill", 255, 0, 0), ("fill", 0, 255, 0), ("fill", 0, 0, 0)])
        control.height_ready.assert_not_called()
        for key in ("navigate", "set_position", "arming", "land"):
            control.clients[key].call_async.assert_not_called()

    def test_rejected_landing_aborts_following_motion(self):
        self.connect_fcu(armed=True)
        self.node.config.set("LED", "use", False)
        runner = self.node.runner
        self.addCleanup(runner.stop, wait=True)
        control = self.node.control = Mock()
        control.trigger.return_value = SimpleNamespace(success=False, message="land refused")
        frames = [Frame(i, 1, 2, 1, math.nan, 0, 0, 0, 0, act) for i, act in enumerate(("land", "arm"))]
        with self.assertLogs("clover_show.client", level="ERROR"):
            runner.start(frames, time.time())
            runner._thread.join(2)
        self.assertIn("land refused", runner.last_task)
        self.assertTrue(runner.cancelled)
        control.trigger.assert_called_once_with("land")
        control.set_position.assert_not_called()

    def test_direct_arm_cannot_bypass_offboard_and_disarm_is_unchanged(self):
        control = self.node.control
        with self.assertRaisesRegex(RuntimeError, "auto_arm"):
            control.set_armed(True)
        with self.assertRaisesRegex(RuntimeError, "auto_arm"):
            control.command_long(400, (1.0,))
        control.clients["arming"].call_async.assert_not_called()
        control.clients["command_long"].call_async.assert_not_called()
        control.set_armed(False)
        self.assertIs(control.clients["arming"].call_async.call_args.args[0].value, False)

    def test_reset_after_start_drops_arm_and_remaining_frames(self):
        self.connect_fcu()
        self.node.config.set("LED", "use", False)
        runner = self.node.runner
        self.addCleanup(runner.stop, wait=True)
        control = self.node.control
        control.get_telemetry = Mock(return_value=SimpleNamespace(connected=True, x=0, y=0, z=0))
        for action, service in (("arm", "set_position"), ("reach_arm", "navigate"), ("takeoff", "navigate")):
            with self.subTest(action=action):
                refused = SimpleNamespace(success=False, message="height reset")
                with patch.object(control, "call", return_value=refused) as call:
                    frames = [Frame(i, 1, 2, 1, math.nan, 0, 0, 0, 0, act)
                              for i, act in enumerate((action, "fly", "land"))]
                    with self.assertLogs("clover_show.client", level="ERROR"):
                        runner.start(frames, time.time())
                        runner._thread.join(2)
                    runner.resume()
                    self.assertTrue(runner.cancelled)
                    self.assertFalse(runner._frames)
                    self.assertIn("height reset", runner.last_task)
                    call.assert_called_once()
                    self.assertEqual(call.call_args.args[0], service)
                    self.assertTrue(call.call_args.args[1].auto_arm)

    def test_position_after_reset_does_not_confirm_old_target_or_resume_queue(self):
        self.connect_fcu(armed=True)
        self.node.config.set("LED", "use", False)
        runner = self.node.runner
        self.addCleanup(runner.stop, wait=True)
        control = self.node.control = Mock()
        control.navigate.return_value = SimpleNamespace(success=True)
        self.node.land = Mock()

        def pose(z):
            return SimpleNamespace(connected=True, armed=True, mode="OFFBOARD", x=1, y=2, z=z)

        for action in ("takeoff", "reach"):
            with self.subTest(action=action):
                # The frame pose alone would appear to confirm arrival after a reset.
                samples = ([pose(0)] if action == "takeoff" else []) + [pose(1), pose(math.nan), pose(1)]
                control.get_telemetry.reset_mock()
                control.get_telemetry.side_effect = samples
                frames = [Frame(i, 1, 2, 1, math.nan, 0, 0, 0, 0, act)
                          for i, act in enumerate((action, "fly", "land"))]
                with self.assertLogs("clover_show.client", level="ERROR"):
                    runner.start(frames, time.time())
                    runner._thread.join(2)
                self.assertFalse(runner._thread.is_alive())
                self.assertTrue(runner.cancelled)
                self.assertIn("target", runner.last_task)
                self.assertEqual(control.get_telemetry.call_args.args[0], "navigate_target")
                control.set_position.assert_not_called()
                self.node.land.assert_not_called()

    def test_takeoff_confirms_relative_climb_against_current_target(self):
        self.connect_fcu(armed=True)
        control = self.node.control = Mock()
        control.navigate.return_value = SimpleNamespace(success=True)
        control.get_telemetry.side_effect = [
            SimpleNamespace(connected=True, armed=True, mode="OFFBOARD", x=1, y=0, z=z)
            for z in (12.0, 13.0, -0.5, 13.0, -0.1)]
        self.node.takeoff(1.0, "aruco_map")
        self.assertEqual([c.args[0] for c in control.get_telemetry.call_args_list],
                         ["aruco_map", "aruco_map", "navigate_target", "aruco_map", "navigate_target"])

    def test_telemetry_uses_calibration_ids_battery_fallback_and_configured_frame(self):
        self.connect_fcu()
        self.node.config.set("FLIGHT", "frame_id", "aruco_map")
        control = self.node.control = Mock()
        control.height_ready.return_value = SimpleNamespace(success=True, message="session-1")
        body = SimpleNamespace(connected=True, vx=-0.2, vy=0.0, vz=0.0, roll=0.0, pitch=0.0, yaw=0.0,
                               roll_rate=0.0, pitch_rate=0.0, yaw_rate=0.0)
        pose = SimpleNamespace(connected=True, x=1.0, y=2.0, z=3.0, yaw=0.0, voltage=12.0)
        control.get_telemetry.side_effect = lambda frame: body if frame == "body" else pose
        control.clients = {
            name: Mock() for name in ("navigate", "set_position", "set_rates", "set_mode",
                                      "get_telemetry", "arming", "land", "param_get")
        }
        control.get_params.side_effect = ([1, 0, None], [3.5, 4.5, 3])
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

    def test_busy_stops_queue_and_remains_visible_until_new_run(self):
        self.connect_fcu(armed=True)
        runner = self.node.runner
        self.addCleanup(runner.stop, wait=True)
        self.node.config.set("LED", "use", False)
        self.node.config.set("FLIGHT", "frame_id", "aruco_map")
        fly = Frame(17, 1.0, 2.0, 3.0, math.nan, 0, 0, 0, 0.0)
        land = Frame(18, 0, 0, 0, math.nan, 0, 0, 0, 0.0, "land")
        with patch.object(self.node.control, "call", return_value=SimpleNamespace(success=False, message="Busy")) as call:
            with self.assertLogs("clover_show.client", level="ERROR"):
                runner.start([fly, land], time.time())
                runner._thread.join(2)
            self.assertFalse(runner._thread.is_alive())
            call.assert_called_once()
            self.assertEqual(call.call_args.args[0], "set_position")
            self.assertEqual(call.call_args.args[1].frame_id, "aruco_map")
            self.assertFalse(call.call_args.args[1].auto_arm)
            self.node.network._action("resume", {"time": time.time()})
            self.node.control.get_telemetry = Mock(return_value=None)
            self.node.control.get_params = Mock(return_value=[None] * 3)
            status = self.request("telemetry", "0042")["last_task"]
            self.assertTrue(status.startswith("Error fly #17: Busy"), status)
            self.assertIn("set_position", status)
            self.assertTrue(runner.cancelled)
            self.assertFalse(runner._frames)
            self.assertEqual(self.request("telemetry", 42)["last_task"], status)
            call.assert_called_once()
            call.return_value = SimpleNamespace(success=True)
            runner.start([fly], time.time())
            runner._thread.join(2)
            self.assertFalse(runner._thread.is_alive())
            self.assertFalse(runner.cancelled)
            self.assertEqual(runner.last_task, "No task")
            self.assertEqual([entry.args[0] for entry in call.call_args_list], ["set_position", "set_position"])

    def test_interruption_during_service_discovery_prevents_dispatch(self):
        runner = self.node.runner
        self.addCleanup(runner.stop, wait=True)
        self.node.config.set("LED", "use", False)
        for action, service, interruption in (("fly", "set_position", "stop"),
                                              ("reach_arm", "navigate", "emergency"),
                                              ("land", "land", "POSCTL"),
                                              ("land", "land", "disarm"),
                                              ("fly", "set_position", "disconnect")):
            with self.subTest(action=action, interruption=interruption):
                self.connect_fcu(armed=True)
                client = self.node.control.clients[service]
                client.reset_mock()

                def ready():
                    if interruption == "stop":
                        self.node.network._action("stop", {})
                    elif interruption == "emergency":
                        self.node._emergency_callback(SimpleNamespace(data=True))
                        self.node._emergency_callback(SimpleNamespace(data=False))
                    elif interruption == "POSCTL":
                        self.connect_fcu(armed=True, mode="POSCTL")
                    elif interruption == "disarm":
                        self.connect_fcu(armed=False)
                    else:
                        self.node._state_callback(SimpleNamespace(connected=False, armed=False, mode=""))
                    self.connect_fcu(armed=True)
                    return True

                client.service_is_ready.side_effect = ready
                frame = Frame(17, 1, 2, 3, math.nan, 0, 0, 0, 0.0, action)
                runner.start([frame], time.time())
                runner._thread.join(2)
                self.assertFalse(runner._thread.is_alive())
                client.service_is_ready.assert_called()
                client.call_async.assert_not_called()
                self.assertTrue(runner.cancelled)
                self.assertFalse(runner._frames)
        self.node.network._action("emergency_land", {})
        self.node.control.clients["emergency_land"].call_async.assert_called_once()

    def test_recovered_state_gap_during_discovery_cancels_pending_motion(self):
        runner = self.node.runner
        self.addCleanup(runner.stop, wait=True)
        self.node.config.set("LED", "use", False)
        for action, service in (("fly", "set_position"), ("land", "land")):
            with self.subTest(action=action), patch.object(time, "monotonic", return_value=100.0) as clock:
                self.connect_fcu(armed=True)
                clock.return_value += self.client_module.FCU_STATE_TIMEOUT - 0.1
                client = self.node.control.clients[service]

                def ready():
                    clock.return_value += 0.3
                    self.connect_fcu(armed=True)
                    return True

                def reply():
                    if action == "land":
                        self.connect_fcu(armed=False, mode="AUTO.LAND")
                    return SimpleNamespace(success=True)

                client.service_is_ready.side_effect = ready
                client.call_async.return_value.result.side_effect = reply
                runner.start([Frame(17, 1, 2, 3, math.nan, 0, 0, 0, 0.0, action)], time.time())
                runner._thread.join(2)
                self.assertFalse(runner._thread.is_alive())
                client.service_is_ready.assert_called()
                client.call_async.assert_not_called()
                self.assertTrue(runner.cancelled)
                self.assertIsNotNone(self.node.connected_state())

    def test_recovered_state_gap_invalidates_waiting_queue_and_prepared_start(self):
        runner = self.node.runner
        self.addCleanup(runner.stop, wait=True)
        self.node.control = Mock()
        self.node.control.height_ready.return_value = SimpleNamespace(success=True, message="session-1")
        self.node.control.get_telemetry.return_value = SimpleNamespace(connected=True, x=0, y=0, z=0)
        self.upload_animation(b"show\n0,0,0,0,0,0,0,0\n1,0,0,1,0,0,0,0\n")
        start = {"time": str(time.time() + 60)}
        with patch.object(time, "monotonic", return_value=100.0) as clock:
            self.connect_fcu(armed=True)
            self.assertEqual(runner.stop_count, 0)
            self.node.network._action("start", start)
            self.wait_for_queue()
            self.assertTrue(runner._frames)
            token = runner.stop_count
            clock.return_value += self.client_module.FCU_STATE_TIMEOUT
            self.connect_fcu(armed=True)
            self.assertEqual(runner.stop_count, token)
            clock.return_value += self.client_module.FCU_STATE_TIMEOUT + 0.1
            self.connect_fcu(armed=True)
            self.assertTrue(runner.cancelled)
            runner._thread.join(2)
            self.assertFalse(runner._thread.is_alive())
            runner.start([Frame(17, 1, 2, 3, math.nan, 0, 0, 0, 0.0)], time.time() + 60, stop_count=token)
            self.node.network._action("resume", start)
            self.assertTrue(runner.cancelled)
            self.assertFalse(runner._frames)
            self.node.network._action("start", start)
            self.wait_for_queue()
            self.assertFalse(runner.cancelled)
            self.assertTrue(runner._frames)
            self.node.control.set_position.assert_not_called()

    def test_state_expiring_during_service_discovery_prevents_dispatch(self):
        self.connect_fcu(armed=True)
        runner = self.node.runner
        self.addCleanup(runner.stop, wait=True)
        client = self.node.control.clients["set_position"]

        def ready():
            self.node._state_received -= 5
            return True

        client.service_is_ready.side_effect = ready
        with self.assertLogs("clover_show.client", level="ERROR"):
            runner.start([Frame(17, 1, 2, 3, math.nan, 0, 0, 0, 0.0)], time.time())
            runner._thread.join(2)
        self.assertFalse(runner._thread.is_alive())
        client.call_async.assert_not_called()
        self.assertIn("FCU", runner.last_task)

        with patch.object(time, "monotonic", return_value=100.0) as clock:
            self.connect_fcu(armed=True)
            client.service_is_ready.side_effect = None
            client.reset_mock()
            checked = self.node.connected_state

            def at_deadline():
                state = checked()
                if client.service_is_ready.called:
                    clock.return_value = 105.0
                return state

            # Time can expire inside the final state check after discovery.
            with patch.object(self.node, "connected_state", side_effect=at_deadline):
                with self.assertLogs("clover_show.client", level="ERROR"):
                    runner.start([Frame(17, 1, 2, 3, math.nan, 0, 0, 0, 0.0)], time.time())
                    runner._thread.join(2)
                self.assertFalse(runner._thread.is_alive())
                self.assertIn("before submission", runner.last_task)
            client.call_async.assert_not_called()

    def test_stop_before_dispatch_does_not_turn_into_a_service_failure(self):
        runner = self.node.runner
        self.addCleanup(runner.stop, wait=True)
        client = self.node.control.clients["set_position"]
        with patch.object(time, "monotonic", return_value=100.0) as clock:
            self.connect_fcu(armed=True)

            def unavailable():
                runner.stop()
                clock.return_value = 101.0
                return False

            with patch.object(client, "service_is_ready", side_effect=unavailable):
                runner.start([Frame(17, 1, 2, 3, math.nan, 0, 0, 0, 0.0)], time.time())
                runner._thread.join(2)
            self.assertFalse(runner._thread.is_alive())
            self.assertTrue(runner.cancelled)
            client.call_async.assert_not_called()
            self.assertEqual(runner.last_task, "No task")

    def test_shutdown_during_discovery_does_not_report_an_unknown_outcome(self):
        runner = self.node.runner
        self.addCleanup(runner.stop, wait=True)
        self.connect_fcu(armed=True)
        client = self.node.control.clients["set_position"]

        def shutdown():
            runner.stop(close=True)
            self.node.control.stopping.set()
            return False

        with patch.object(client, "service_is_ready", side_effect=shutdown):
            runner.start([Frame(17, 1, 2, 3, math.nan, 0, 0, 0, 0.0)], time.time())
            runner._thread.join(2)
        self.assertFalse(runner._thread.is_alive())
        client.call_async.assert_not_called()
        self.assertEqual(runner.last_task, "No task")

    def test_late_or_missing_reply_cannot_advance_queue(self):
        runner = self.node.runner
        self.addCleanup(runner.stop, wait=True)
        self.node.config.set("LED", "use", False)
        fly = Frame(17, 1, 2, 3, math.nan, 0, 0, 0, 0.0)
        land = Frame(18, 0, 0, 0, math.nan, 0, 0, 0, 0.0, "land")
        client = self.node.control.clients["set_position"]
        with patch.object(time, "monotonic", return_value=100.0) as clock:
            self.connect_fcu(armed=True)

            def unavailable():
                clock.return_value = 101.0
                return False

            with patch.object(client, "service_is_ready", side_effect=unavailable):
                with self.assertLogs("clover_show.client", level="ERROR"):
                    runner.start([fly, land], time.time())
                    runner._thread.join(2)
                self.assertFalse(runner._thread.is_alive())
                client.call_async.assert_not_called()
                self.assertIn("not sent", runner.last_task)
        for late_success in (True, False):
            with self.subTest(late_success=late_success), patch.object(time, "monotonic", return_value=100.0) as clock:
                self.connect_fcu(armed=True)
                client.reset_mock()
                future = client.call_async.return_value
                future.result.return_value = SimpleNamespace(success=True)

                def done():
                    clock.return_value = 106.0
                    self.connect_fcu(armed=True)
                    return late_success

                future.done.side_effect = done
                self.node.land = Mock()
                with self.assertLogs("clover_show.client", level="ERROR"):
                    runner.start([fly, land], time.time())
                    runner._thread.join(2)
                self.assertFalse(runner._thread.is_alive())
                self.node.land.assert_not_called()
                self.assertTrue(runner.cancelled)
                self.assertIn("set_position", runner.last_task)
                self.assertIn("unknown", runner.last_task.lower())
                if not late_success:
                    client.remove_pending_request.assert_called_once_with(future)
                    future.cancel.assert_called_once()
                    future.add_done_callback.call_args.args[0](future)
                    self.node.network._action("resume", {"time": time.time()})
                    self.assertTrue(runner.cancelled)
                    self.node.land.assert_not_called()
                client.call_async.assert_called_once()

    def test_stale_start_cannot_cancel_newer_queue(self):
        runner = self.node.runner
        self.addCleanup(runner.stop, wait=True)
        token = runner.stop_count
        newer = Frame(2, 0, 0, 1, math.nan, 0, 0, 0, 0.0)
        runner.start([newer], time.time() + 60)
        runner.start([], time.time(), stop_count=token)
        self.assertFalse(runner.cancelled)
        self.assertEqual(runner._frames, [newer])

    def test_frame_failure_before_replacement_telemetry_invalidates_start(self):
        self.connect_fcu(armed=True)
        runner = self.node.runner
        self.addCleanup(runner.stop, wait=True)
        self.upload_animation(b"show\n0,0,0,0,0,0,0,0\n1,0,0,1,0,0,0,0\n")
        requested = threading.Event()
        entered = threading.Event()
        self.addCleanup(requested.set)

        def reject(**_kwargs):
            entered.set()
            requested.wait(2)
            return SimpleNamespace(success=False, message="Busy")

        self.node.control.set_position = Mock(side_effect=reject)
        self.node.control.get_telemetry = Mock()
        with self.assertLogs("clover_show.client", level="ERROR"):
            runner.start([Frame(17, 1, 2, 3, math.nan, 0, 0, 0, 0.0)], time.time())
            self.assertTrue(entered.wait(1))
            self.node.network._action("start", {"time": str(time.time() + 60)})
            requested.set()
            runner._thread.join(2)
        self.node.control.get_telemetry.assert_not_called()
        self.assertTrue(runner.cancelled)
        self.assertFalse(runner._frames)
        self.assertIn("Busy", runner.last_task)

    def test_frame_failure_during_restart_requires_fresh_start_but_allows_operator_land(self):
        runner = self.node.runner
        self.addCleanup(runner.stop, wait=True)
        fly = Frame(17, 1, 2, 3, math.nan, 0, 0, 0, 0.0)
        next_frame = Frame(18, 1, 2, 4, math.nan, 0, 0, 0, 0.0)
        for operator_land in (False, True):
            with self.subTest(operator_land=operator_land):
                entered = threading.Event()
                executed = []

                def execute(frame):
                    if frame is fly:
                        entered.set()
                        with runner._condition:
                            runner._condition.wait_for(lambda: runner.cancelled, timeout=2)
                        raise RuntimeError("Busy")
                    executed.append(frame.action)

                with patch.object(runner, "_execute", side_effect=execute):
                    with self.assertLogs("clover_show.client", level="ERROR"):
                        runner.start([fly], time.time())
                        self.assertTrue(entered.wait(2))
                        if operator_land:
                            self.node.network._action("land", {})
                        else:
                            runner.start([next_frame], time.time(), stop_count=runner.stop_count)
                        runner._thread.join(2)
                    self.assertFalse(runner._thread.is_alive())
                    if operator_land:
                        self.assertEqual(executed, ["land"])
                    else:
                        self.assertEqual(executed, [])
                        self.assertTrue(runner.cancelled)
                        self.assertIn("Busy", runner.last_task)
                        runner.start([next_frame], time.time(), stop_count=runner.stop_count)
                        runner._thread.join(2)
                        self.assertEqual(executed, ["fly"])

    def test_failed_landing_does_not_mask_pilot_takeover_on_next_run(self):
        self.connect_fcu(armed=True)
        self.node.control = Mock()
        self.node.control.trigger.return_value = SimpleNamespace(success=False, message="Busy")
        with self.assertRaisesRegex(RuntimeError, "Busy"):
            self.node.land(use_leds=False)
        runner = self.node.runner
        self.addCleanup(runner.stop, wait=True)
        runner.start([Frame(0, 0, 0, 1, math.nan, 0, 0, 0, 0.1)], time.time() + 60)
        self.connect_fcu(armed=True, mode="POSCTL")
        self.assertTrue(runner.cancelled)
        self.node.control.trigger.assert_called_once_with("land")
        self.node.control.set_position.assert_not_called()

    def test_interruption_during_start_check_requires_a_new_command(self):
        self.connect_fcu(armed=True)
        runner = self.node.runner
        self.addCleanup(runner.stop, wait=True)
        self.node.control = Mock()
        self.node.control.height_ready.return_value = SimpleNamespace(success=True, message="session-1")
        self.upload_animation(b"show\n0,0,0,0,0,0,0,0\n1,0,0,1,0,0,0,0\n")
        pose = SimpleNamespace(connected=True, x=0, y=0, z=0)
        start = {"time": str(time.time() + 60)}

        def interrupted(_frame):
            self.connect_fcu(armed=True, mode="POSCTL")
            self.connect_fcu(armed=True)
            return pose

        self.node.control.get_telemetry.side_effect = interrupted
        self.node.network._action("start", start)
        runner._thread.join(2)
        self.node.network._action("resume", start)
        self.assertTrue(runner.cancelled)
        self.assertFalse(runner._frames)
        self.node.control.get_telemetry.side_effect = None
        self.node.control.get_telemetry.return_value = pose
        self.node.network._action("start", start)
        self.wait_for_queue()
        self.assertFalse(runner.cancelled)
        self.assertTrue(runner._frames)
        self.node.network._action("stop", {})
        runner._thread.join(2)
        self.assertFalse(runner._thread.is_alive())
        self.assertFalse(runner._frames)
        self.node.control.set_position.assert_not_called()

    def test_interrupted_takeoff_z_is_not_requeued_after_recovery(self):
        self.connect_fcu()
        runner = self.node.runner
        self.addCleanup(runner.stop, wait=True)
        pose = SimpleNamespace(connected=True, x=1, y=2, z=0)

        def interrupted(_frame):
            self.node._emergency_callback(SimpleNamespace(data=True))
            self.node._emergency_callback(SimpleNamespace(data=False))
            return pose

        with patch.object(runner, "_execute") as execute:
            self.node.control.get_telemetry = Mock(side_effect=interrupted)
            self.node.network._action("takeoff_z", {"z": "1.5"})
            if runner._thread:
                runner._thread.join(2)
            execute.assert_not_called()
            self.assertTrue(runner.cancelled)
            self.node.control.get_telemetry = Mock(return_value=pose)
            self.node.network._action("takeoff_z", {"z": "1.5"})
            runner._thread.join(2)
            execute.assert_called_once()
            self.assertEqual(execute.call_args.args[0].z, 1.5)

    def test_landing_interrupted_during_led_does_not_send_land(self):
        runner = self.node.runner
        self.addCleanup(runner.stop, wait=True)
        frame = Frame(18, 0, 0, 0, math.nan, 0, 0, 0, 0.0, "land")
        for modes in (("POSCTL",), ("ALTCTL",), (None, "OFFBOARD"), ("AUTO.LAND", "OFFBOARD")):
            with self.subTest(modes=modes):
                self.connect_fcu(armed=True)
                self.node.control = Mock()

                def interrupt(effect, *_rgb):
                    if effect == "blink_fast":
                        for mode in modes:
                            if mode is None:
                                self.node._state_callback(SimpleNamespace(connected=False, armed=False, mode=""))
                            else:
                                self.connect_fcu(armed=True, mode=mode)

                def land(_key):
                    self.connect_fcu(armed=False, mode="AUTO.LAND")
                    return SimpleNamespace(success=True)

                self.node.control.set_led.side_effect = interrupt
                self.node.control.trigger.side_effect = land
                runner.start([frame], time.time())
                runner._thread.join(2)
                self.assertFalse(runner._thread.is_alive())
                self.node.control.trigger.assert_not_called()
                self.node.control.set_led.assert_called_once_with("blink_fast", 255, 0, 0)
                self.assertTrue(runner.cancelled)

    def test_land_in_posctl_rejected_without_another_heartbeat(self):
        self.connect_fcu(armed=True, mode="POSCTL")
        runner = self.node.runner
        self.addCleanup(runner.stop, wait=True)
        self.node.control.set_led = Mock()
        self.node.control.trigger = Mock()
        with self.assertLogs("clover_show.client", level="ERROR"):
            self.node.network._action("land", {})
            runner._thread.join(2)
        self.assertFalse(runner._thread.is_alive())
        self.node.control.trigger.assert_not_called()
        self.assertTrue(runner.cancelled)
        self.node.control.get_telemetry = Mock(return_value=None)
        self.node.control.get_params = Mock(return_value=[None] * 3)
        status = self.request("telemetry", "0042")["last_task"]
        self.assertIn("Error land", status)
        self.assertIn("POSCTL", status)

    def test_normal_landing_allows_final_led_and_subsequent_cancellation(self):
        self.connect_fcu(armed=True)
        self.node.control = Mock()

        def land(_key):
            self.connect_fcu(armed=True, mode="AUTO.LAND")
            self.connect_fcu(armed=False, mode="AUTO.LAND")
            return SimpleNamespace(success=True)

        self.node.control.trigger.side_effect = land
        self.addCleanup(self.node.runner.stop, wait=True)
        self.node.network._action("land", {})
        self.node.runner._thread.join(2)
        self.assertFalse(self.node.runner._thread.is_alive())
        self.node.control.trigger.assert_called_once_with("land")
        self.node.control.set_led.assert_called_with("fill", 0, 0, 0)
        self.assertFalse(self.node.runner.cancelled)
        self.connect_fcu(armed=True)
        self.node.control.reset_mock()
        self.node.runner.start([Frame(18, 0, 0, 0, math.nan, 0, 0, 0, 0.0, "land"),
                                Frame(19, 0, 0, 0, math.nan, 0, 0, 0, 0.0, "led_off")], time.time())
        self.node.runner._thread.join(2)
        self.assertFalse(self.node.runner._thread.is_alive())
        self.node.control.trigger.assert_called_once_with("land")
        self.assertEqual([call.args for call in self.node.control.set_led.call_args_list],
                         [("blink_fast", 255, 0, 0), ("fill", 0, 0, 0), ("fill", 0, 0, 0)])
        self.assertFalse(self.node.runner.cancelled)
        self.node._state_callback(SimpleNamespace(connected=False, armed=False, mode=""))
        self.assertTrue(self.node.runner.cancelled)

    def test_waypoint_reports_rejection_and_requires_armed_offboard_telemetry(self):
        self.connect_fcu(armed=True)
        self.node.config.set("FLIGHT", "reach_first_point_time", 0.03)
        control = self.node.control = Mock()
        frame = Frame(0, 1.0, 2.0, 3.0, math.nan, 0, 0, 0, 0.1)
        control.navigate.return_value = SimpleNamespace(success=False, message="Can't transform waypoint")
        with self.assertRaisesRegex(RuntimeError, "Can't transform waypoint"):
            self.node.reach_point(frame, "aruco_36")
        control.get_telemetry.assert_not_called()

        control.navigate.return_value = SimpleNamespace(success=True)
        telemetry = SimpleNamespace(connected=True, armed=True, mode="POSCTL", x=1.0, y=2.0, z=3.0)
        control.get_telemetry.return_value = telemetry
        self.assertFalse(self.node.reach_point(frame, "aruco_36"))
        telemetry.mode = "OFFBOARD"
        control.get_telemetry.side_effect = [telemetry, SimpleNamespace(
            connected=True, armed=True, mode="OFFBOARD", x=0, y=0, z=0)]
        self.assertTrue(self.node.reach_point(frame, "aruco_36"))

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
        prepare, scheduled = self.node.runner.start.call_args.args
        frames = prepare()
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
