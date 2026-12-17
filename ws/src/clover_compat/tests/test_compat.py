"""Unit tests for the ROS 1 Clover compatibility layer."""

from __future__ import annotations

import builtins
import importlib
import math
import sys
import threading
import time
import unittest
from concurrent.futures import Future
from types import ModuleType
from unittest.mock import Mock, patch

import numpy as np

import clover
import rospy
import tf.transformations as tft
from clover_compat_runtime._coerce import coerce_value, populate_ros_message
from clover_compat_runtime._runtime import _CompatRuntime
from clover_compat_runtime._tf_patch import _quat_rotate_vec


class CompatCoreTests(unittest.TestCase):
    def test_clever_imports_all_clover_services(self) -> None:
        from clever.srv import Navigate
        from clever import srv as legacy
        from clover import srv

        self.assertIs(Navigate, srv.Navigate)
        self.assertEqual(legacy.__all__, srv.__all__)
        for name in srv.__all__:
            self.assertIs(getattr(legacy, name), getattr(srv, name))

    def test_time_and_duration_arithmetic(self) -> None:
        t0 = rospy.Time(10, 500_000_000)
        t1 = rospy.Time.from_sec(12.25)
        dt = t1 - t0
        self.assertIsInstance(dt, rospy.Duration)
        self.assertAlmostEqual(dt.to_sec(), 1.75, places=6)
        self.assertEqual((t0 + dt).to_nsec(), t1.to_nsec())
        self.assertTrue(t1 > t0)
        self.assertAlmostEqual((rospy.Duration(0.2) * 3).to_sec(), 0.6, places=6)

    def test_field_coercion_handles_int_and_numpy_for_float_fields(self) -> None:
        class FakeReq:
            def __init__(self) -> None:
                self.x = 0.0
                self.y = 0.0
                self.z = 0.0
                self.frame_id = ""
                self.auto_arm = False

            @staticmethod
            def get_fields_and_field_types() -> dict[str, str]:
                return {
                    "x": "float",
                    "y": "float",
                    "z": "float",
                    "frame_id": "string",
                    "auto_arm": "boolean",
                }

        req = populate_ros_message(FakeReq(), z=1, x=np.float32(2.5), frame_id="body", auto_arm=1)
        self.assertIsInstance(req.z, float)
        self.assertIsInstance(req.x, float)
        self.assertEqual(req.z, 1.0)
        self.assertAlmostEqual(req.x, 2.5)
        self.assertEqual(req.frame_id, "body")
        self.assertIs(req.auto_arm, True)
        self.assertIsInstance(coerce_value(np.int64(400), "uint16"), int)

    def test_tf_transformations_roundtrip(self) -> None:
        q = tft.quaternion_from_euler(0.2, -0.35, 1.1)
        r, p, y = tft.euler_from_quaternion(q)
        self.assertAlmostEqual(r, 0.2, places=6)
        self.assertAlmostEqual(p, -0.35, places=6)
        self.assertAlmostEqual(y, 1.1, places=6)
        inv = tft.quaternion_inverse(q)
        ident = tft.quaternion_multiply(q, inv)
        self.assertAlmostEqual(ident[3], 1.0, places=6)

    def test_long_callback_drops_stale_frames(self) -> None:
        seen: list[int] = []

        @clover.long_callback
        def slow_cb(val: int) -> None:
            time.sleep(0.05)
            seen.append(val)

        for i in range(10):
            slow_cb(i)
            time.sleep(0.005)
        time.sleep(0.18)
        self.assertIn(9, seen)
        self.assertLess(len(seen), 10)

    def test_topic_remapping(self) -> None:
        self.assertEqual(rospy._normalize_topic("mavlink/to"), "/uas1/mavlink_sink")
        self.assertEqual(rospy._normalize_topic("/mavlink/from"), "/uas1/mavlink_source")
        self.assertEqual(rospy._normalize_topic("main_camera/image_raw"), "/main_camera/image_raw")

    def test_import_hook_does_not_patch_its_own_geometry_import(self) -> None:
        from clover_compat_runtime import _autoload, _coerce

        geometry = ModuleType("geometry_msgs")
        geometry.msg = ModuleType("geometry_msgs.msg")
        geometry.__path__ = []
        calls = []

        def patch_geometry():
            calls.append(1)
            builtins.__import__("geometry_msgs.msg", fromlist=["Point"])

        with (
            patch.object(builtins, "__import__", importlib.__import__),
            patch.object(_autoload, "_INSTALLED", False),
            patch.dict("os.environ", {"CLOVER_DISABLE_COMPAT": "0"}),
            patch.dict(sys.modules, {"geometry_msgs": geometry, "geometry_msgs.msg": geometry.msg}),
            patch.object(_coerce, "patch_common_geometry_msgs", patch_geometry),
        ):
            _autoload.install_compat_hooks()
            builtins.__import__("geometry_msgs.msg", fromlist=["Point"])
        self.assertEqual(calls, [1])

    def test_proxy_removes_timed_out_and_interrupted_requests(self) -> None:
        runtime = _CompatRuntime()
        proxy = rospy.ServiceProxy.__new__(rospy.ServiceProxy)
        proxy.resolved_name = "/pending_test"
        proxy._client = Mock()
        with patch.object(rospy, "RUNTIME", runtime):
            timeout_future = Future()
            proxy._client.call_async.return_value = timeout_future
            with self.assertRaisesRegex(rospy.ServiceException, "timed out"):
                proxy._call_future(object(), timeout=0.01)
            proxy._client.remove_pending_request.assert_called_once_with(timeout_future)
            self.assertTrue(timeout_future.cancelled())

            pending = Future()
            proxy._client.call_async.return_value = pending
            errors = []

            def wait_for_response():
                try:
                    proxy._call_future(object(), timeout=5.0)
                except rospy.ROSInterruptException as error:
                    errors.append(error)

            waiter = threading.Thread(target=wait_for_response)
            with patch.object(runtime, "wake_on_shutdown", wraps=runtime.wake_on_shutdown) as wake:
                waiter.start()
                try:
                    deadline = time.monotonic() + 1.0
                    while not wake.called and time.monotonic() < deadline:
                        time.sleep(0.001)
                    self.assertTrue(wake.called)
                finally:
                    runtime.signal_shutdown()
                    waiter.join(timeout=1.0)
            self.assertFalse(waiter.is_alive())
            self.assertEqual(len(errors), 1)
            proxy._client.remove_pending_request.assert_called_with(pending)
            self.assertTrue(pending.cancelled())

    def test_quaternion_rotation(self) -> None:
        q = (0.0, 0.0, math.sin(math.pi / 4.0), math.cos(math.pi / 4.0))
        rx, ry, rz = _quat_rotate_vec(q, (1.0, 0.0, 0.0))
        self.assertAlmostEqual(rx, 0.0, places=6)
        self.assertAlmostEqual(ry, 1.0, places=6)
        self.assertAlmostEqual(rz, 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
