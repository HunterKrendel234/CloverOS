"""Legacy rospy scripts through the real ServiceProxy and a simulated service transport."""

from concurrent.futures import Future
import math
from pathlib import Path
import runpy
import threading
import unittest
from unittest.mock import Mock, patch

import rospy
from clover import srv
from clover.flight import navigate_wait
from clover_compat_runtime._runtime import _CompatRuntime
from std_srvs.srv import Trigger


def pose(**changes):
    fields = dict(connected=True, armed=True, mode="OFFBOARD", x=0.0, y=0.0, z=0.0)
    return srv.GetTelemetry.Response(**(fields | changes))


class RuntimeShutdownTests(unittest.TestCase):
    def test_explicit_restart_keeps_executors_on_separate_threads(self):
        runtime = _CompatRuntime()
        modules = {name: Mock() for name in (
            "rclpy", "rclpy.callback_groups", "rclpy.executors", "rclpy.node",
        )}
        old, new = Mock(), Mock()
        modules["rclpy.executors"].MultiThreadedExecutor.side_effect = [old, new]
        modules["rclpy.node"].Node.side_effect = [Mock(), Mock()]
        entered, resume, started, stop = (threading.Event() for _ in range(4))
        spinning = set()

        def before(timeout_sec):
            entered.set()
            resume.wait(2.0)

        def after(timeout_sec):
            spinning.add(threading.current_thread())
            started.set()
            stop.wait(2.0)

        old.spin_once.side_effect = before
        new.spin_once.side_effect = after
        with patch.dict("sys.modules", modules), patch("atexit.register"):
            previous = runtime.init_node("before", disable_signals=True)
            first = runtime._spin_thread
            try:
                self.assertTrue(entered.wait(1.0))
                runtime.signal_shutdown()
                runtime.init_node("after", disable_signals=True)
                self.assertTrue(started.wait(1.0))
                resume.set()
                first.join(timeout=1.0)
                self.assertEqual(spinning, {runtime._spin_thread})
                self.assertFalse(first.is_alive())
                old.shutdown.assert_called_once()
                previous.destroy_node.assert_called_once()
            finally:
                resume.set()
                runtime.signal_shutdown()
                stop.set()
                first.join(timeout=1.0)
                runtime.shutdown()

    def test_reading_time_after_shutdown_requires_explicit_restart_for_commands(self):
        runtime = _CompatRuntime()
        modules = {name: Mock() for name in (
            "rclpy", "rclpy.callback_groups", "rclpy.executors", "rclpy.node",
        )}
        with (
            patch.object(rospy, "RUNTIME", runtime),
            patch.dict("sys.modules", modules),
            patch.object(runtime, "_install_signal_handlers"),
            patch("atexit.register"),
            patch("threading.Thread") as thread,
        ):
            rospy.init_node("before")
            rospy.signal_shutdown("interrupt")
            self.assertTrue(rospy.is_shutdown())
            self.assertIsInstance(rospy.get_rostime(), rospy.Time)
            self.assertTrue(rospy.is_shutdown())
            with self.assertRaises(rospy.ROSInterruptException):
                rospy.ServiceProxy("navigate", srv.Navigate)
            thread.assert_called_once()

            rospy.init_node("after")
            self.assertFalse(rospy.is_shutdown())
            self.assertEqual(thread.call_count, 2)
            rospy.ServiceProxy("navigate", srv.Navigate).close()


class LegacyFlightTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.replies = []
        self.node = Mock()
        self.node.create_client.side_effect = self.create_client
        runtime = self.runtime = _CompatRuntime()
        self.enterContext(patch.object(rospy, "RUNTIME", runtime))
        self.enterContext(patch.object(runtime, "ensure_node", return_value=self.node))
        self.enterContext(patch.object(runtime, "init_node", return_value=self.node))
        self.sleep = self.enterContext(patch.object(rospy, "sleep"))

    def create_client(self, service_type, name, **kwargs):
        def respond(request):
            self.assertIsInstance(request, service_type.Request)
            self.calls.append((name, request))
            result = self.replies.pop(0)
            self.assertIsInstance(result, service_type.Response)
            future = Future()
            future.set_result(result)
            return future

        return Mock(call_async=respond)

    def run_example(self):
        example = Path(__file__).resolve().parents[2] / "clover_bringup/examples/legacy_flight.py"
        runpy.run_path(str(example))["main"]()

    def test_legacy_script_waits_for_arrival_and_disarm(self):
        self.replies = [
            srv.Navigate.Response(success=True), pose(z=-1.0), pose(z=-0.1),
            Trigger.Response(success=True), pose(mode="AUTO.LAND"), pose(mode="AUTO.LAND", armed=False),
        ]
        self.run_example()
        self.assertEqual([name for name, _ in self.calls], [
            "/navigate", "/get_telemetry", "/get_telemetry", "/land", "/get_telemetry", "/get_telemetry",
        ])
        request = self.calls[0][1]
        self.assertEqual((request.frame_id, request.auto_arm, request.z), ("body", True, 1.0))
        self.assertTrue(math.isnan(request.yaw))
        self.assertEqual([r.frame_id for name, r in self.calls if name == "/get_telemetry"],
                         ["navigate_target", "navigate_target", "map", "map"])
        self.assertEqual(self.node.destroy_client.call_count, self.node.create_client.call_count)

    def test_positional_service_request_and_raw_rejection(self):
        self.replies = [srv.Navigate.Response(message="Busy")]
        navigate = rospy.ServiceProxy("navigate", srv.Navigate)
        self.addCleanup(navigate.close)
        response = navigate(1, 2, 3, math.nan, 0.5, "aruco_7", False)
        self.assertFalse(response.success)
        self.assertEqual(response.message, "Busy")
        request = self.calls[0][1]
        self.assertEqual((request.x, request.y, request.z, request.frame_id), (1.0, 2.0, 3.0, "aruco_7"))
        self.assertTrue(math.isnan(request.yaw))
        self.assertFalse(request.auto_arm)

    def test_rejection_does_not_confirm_arrival_at_old_target(self):
        self.replies = [srv.Navigate.Response(message="Busy"), pose()]
        with self.assertRaisesRegex(RuntimeError, "Busy"):
            self.run_example()
        self.assertEqual([name for name, _ in self.calls], ["/navigate"])

    def test_height_failure_aborts_marker_queue_even_if_telemetry_recovers(self):
        for replies, error, expected in (
            ([srv.Navigate.Response(message="height not ready"), pose()], "height not ready",
             ["/navigate"]),
            ([srv.Navigate.Response(success=True), pose(z=-0.7), pose(z=math.nan), pose()], "unavailable",
             ["/navigate", "/get_telemetry", "/get_telemetry"]),
        ):
            with self.subTest(error=error):
                self.calls.clear()
                self.replies = replies
                with self.assertRaisesRegex(RuntimeError, error):
                    navigate_wait(z=1, frame_id="body", auto_arm=True)
                    navigate_wait(z=1, frame_id="aruco_36")
                self.assertEqual([name for name, _ in self.calls], expected)
                self.assertTrue(all(r.frame_id == "navigate_target" for _, r in self.calls[1:]))
                self.assertEqual(len(self.replies), 1)

    def test_land_rejection_does_not_poll_or_retry_after_arrival(self):
        self.replies = [srv.Navigate.Response(success=True), pose(),
                        Trigger.Response(message="land refused"), pose(armed=False)]
        with self.assertRaisesRegex(RuntimeError, "land refused"):
            self.run_example()
        self.assertEqual([name for name, _ in self.calls], ["/navigate", "/get_telemetry", "/land"])
        self.assertEqual(len(self.replies), 1)

    def test_service_success_alone_does_not_confirm_arrival(self):
        for sample, error in (
            (pose(connected=False), "disconnected"),
            (pose(armed=False), "disarmed"),
            (pose(mode="POSCTL"), "POSCTL"),
            (pose(x=math.nan), "unavailable"),
        ):
            with self.subTest(error=error):
                self.calls.clear()
                self.replies = [srv.Navigate.Response(success=True), sample]
                with self.assertRaisesRegex(RuntimeError, error):
                    self.run_example()
                self.assertEqual([name for name, _ in self.calls], ["/navigate", "/get_telemetry"])

    def test_shutdown_interrupts_wait_without_extra_commands(self):
        self.replies = [srv.Navigate.Response(success=True), pose(z=-1.0)]
        self.sleep.side_effect = rospy.ROSInterruptException("shutdown")
        self.run_example()
        self.assertEqual([name for name, _ in self.calls], ["/navigate", "/get_telemetry"])
        self.assertEqual(self.node.destroy_client.call_count, 2)

    def test_invalid_tolerance_is_rejected_before_auto_arm(self):
        for value in (math.inf, math.nan, 0, -0.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                navigate_wait(z=1, auto_arm=True, tolerance=value)
        self.node.create_client.assert_not_called()

    def test_wait_for_message_wakes_on_shutdown_and_unregisters(self):
        started = threading.Event()
        result = Future()

        def subscribe(topic, kind, callback):
            started.set()
            return subscriber.return_value

        def wait():
            try:
                result.set_result(rospy.wait_for_message("mavros/state", object))
            except Exception as error:
                result.set_exception(error)

        with patch.object(rospy, "Subscriber") as subscriber:
            subscriber.side_effect = subscribe
            waiter = threading.Thread(target=wait)
            waiter.start()
            try:
                self.assertTrue(started.wait(1.0))
                self.runtime.signal_shutdown()
                with self.assertRaises(rospy.ROSInterruptException):
                    result.result(timeout=1.0)
            finally:
                # Unblock an implementation which still waits for the next sample.
                if subscriber.called:
                    subscriber.call_args.args[2](object())
                waiter.join(timeout=1.0)
            self.assertFalse(waiter.is_alive())
            subscriber.return_value.unregister.assert_called_once()

    def test_wait_for_message_returns_sample_and_honours_timeout(self):
        sample = object()

        def subscribe(topic, kind, callback):
            callback(sample)
            return subscriber.return_value

        with patch.object(rospy, "Subscriber") as subscriber:
            subscriber.side_effect = subscribe
            self.assertIs(rospy.wait_for_message("mavros/state", object), sample)
            subscriber.side_effect = None
            with self.assertRaisesRegex(rospy.ROSException, "timeout"):
                rospy.wait_for_message("mavros/state", object, timeout=rospy.Duration(0.01))
            self.assertEqual(subscriber.return_value.unregister.call_count, 2)

    def test_shutdown_before_command_does_not_restart_the_runtime(self):
        self.runtime.signal_shutdown()
        with self.assertRaises(rospy.ROSInterruptException):
            navigate_wait(z=1, auto_arm=True)
        self.runtime.ensure_node.assert_not_called()
        self.node.create_client.assert_not_called()

    def test_service_discovery_interrupts_on_shutdown(self):
        proxy = rospy.ServiceProxy("navigate", srv.Navigate)
        self.addCleanup(proxy.close)
        proxy.wait_for_service(timeout=0.1)
        self.node.get_service_names_and_types.return_value = [("/mavros/param/get_parameters", [])]
        rospy.wait_for_service("mavros/param/get", timeout=rospy.Duration(0.1))
        proxy._client.service_is_ready.return_value = False
        with self.assertRaisesRegex(rospy.ROSException, "timeout"):
            proxy.wait_for_service(timeout=0.0)
        self.runtime.signal_shutdown()
        with self.assertRaises(rospy.ROSInterruptException):
            proxy.wait_for_service(timeout=5.0)
        with self.assertRaises(rospy.ROSInterruptException):
            rospy.wait_for_service("navigate")

    def test_late_offboard_subscriber_requests_retained_state_before_discovery(self):
        from rclpy.qos import DurabilityPolicy, ReliabilityPolicy

        self.node.get_publishers_info_by_topic.return_value = []
        for topic in ("/simple_offboard/state", "/simple_offboard/target", "/led/state"):
            with self.subTest(topic=topic):
                qos = rospy._qos_for_subscriber(self.node, topic, None)
                self.assertEqual(qos.durability, DurabilityPolicy.TRANSIENT_LOCAL)
                self.assertEqual(qos.reliability, ReliabilityPolicy.RELIABLE)

    def test_nonfinite_timeout_rejected_before_waiting(self):
        with patch.object(rospy, "Subscriber") as subscriber:
            subscriber.side_effect = AssertionError("Unexpected subscription")
            for value in (math.inf, math.nan):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    rospy.wait_for_message("mavros/state", object, timeout=value)

    def test_tf_lookup_preserves_native_and_legacy_time_arguments(self):
        from tf2_ros import Buffer

        buffer = Buffer()
        stamp = rospy.Time(12, 340)
        timeout = rospy.Duration(0.0)
        for kwargs in ({"time": stamp}, {"time_arg": stamp}):
            with self.subTest(kwargs=kwargs):
                transform = buffer.lookup_transform("map", "map", timeout=timeout, **kwargs)
                self.assertEqual(transform.header.stamp.sec, 12)
                self.assertEqual(transform.header.stamp.nanosec, 340)
                self.assertTrue(buffer.can_transform("map", "map", return_debug_tuple=True, **kwargs)[0])
        self.assertTrue(buffer.can_transform("map", "map", stamp, timeout, True)[0])
