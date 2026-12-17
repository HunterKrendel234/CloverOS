"""ServiceProxy with synthetic time and transport. No ROS graph or FCU."""

from concurrent.futures import Future
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import rospy
from clover_compat_runtime._runtime import _CompatRuntime


class ServiceDeadlineTests(unittest.TestCase):
    def setUp(self):
        self.runtime = _CompatRuntime()
        self.enterContext(patch.object(rospy, "RUNTIME", self.runtime))
        self.now = 0.0
        self.enterContext(patch.object(rospy, "_pytime", SimpleNamespace(monotonic=lambda: self.now)))
        self.proxy = rospy.ServiceProxy.__new__(rospy.ServiceProxy)
        self.proxy._mode = "standard"
        self.proxy.resolved_name = "/deadline_test"
        self.proxy.service_class = SimpleNamespace(Request=SimpleNamespace)
        self.client = self.proxy._client = Mock()
        self.client.service_is_ready.return_value = True
        self.future = Future()
        self.client.call_async.return_value = self.future

    def test_request_construction_consumes_budget_before_submission(self):
        def delayed_request():
            self.now = 1.0
            return SimpleNamespace()

        self.proxy.service_class.Request = delayed_request
        self.future.set_result("too late")
        with self.assertRaisesRegex(rospy.ServiceException, "timed out"):
            self.proxy.call_with_timeout(1.0)
        self.client.call_async.assert_not_called()

    def test_discovery_cannot_dispatch_after_budget(self):
        def delayed_discovery():
            self.now = 1.1
            return True

        self.client.service_is_ready.side_effect = delayed_discovery
        self.future.set_result("too late")
        with self.assertRaisesRegex(rospy.ServiceException, "timed out"):
            self.proxy.call_with_timeout(1.0)
        self.client.call_async.assert_not_called()

    def test_late_ready_future_does_not_authorize_next_command(self):
        def delayed_reply(request):
            self.now = 2.0
            self.future.set_result("too late")
            return self.future

        self.client.call_async.side_effect = delayed_reply
        with self.assertRaisesRegex(rospy.ServiceException, "timed out"):
            self.proxy.call_with_timeout(1.0)
        self.client.call_async.assert_called_once()
        self.assertFalse(self.future.cancelled())

    def test_reply_at_wait_deadline_is_not_a_success(self):
        event = Mock()

        def reply_at_deadline(_timeout):
            self.now = 1.0
            self.future.set_result("too late")

        event.wait.side_effect = reply_at_deadline
        with patch.object(rospy, "threading", SimpleNamespace(Event=lambda: event)):
            with self.assertRaisesRegex(rospy.ServiceException, "timed out"):
                self.proxy.call_with_timeout(1.0)
        self.client.call_async.assert_called_once()

    def test_shutdown_wins_over_ready_reply(self):
        def reply_and_stop(request):
            self.future.set_result("interrupted")
            self.runtime.signal_shutdown()
            return self.future

        self.client.call_async.side_effect = reply_and_stop
        with self.assertRaises(rospy.ROSInterruptException):
            self.proxy.call_with_timeout(1.0)
        self.client.call_async.assert_called_once()

    def test_timely_reply_is_unchanged(self):
        response = SimpleNamespace(success=False, message="test rejection")

        def timely_reply(request):
            self.now = 0.9
            self.future.set_result(response)
            return self.future

        self.client.call_async.side_effect = timely_reply
        self.assertIs(self.proxy.call_with_timeout(1.0), response)
        self.client.call_async.assert_called_once()
