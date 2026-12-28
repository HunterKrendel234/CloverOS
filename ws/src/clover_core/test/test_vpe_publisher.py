"""Exercise the VPE component, its retained offset TF and its MAVROS-facing output."""

import math
from pathlib import Path
import subprocess
import time
import unittest

from ament_index_python.packages import get_package_prefix
from composition_interfaces.srv import LoadNode
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, TransformStamped
import rclpy
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from rosgraph_msgs.msg import Clock
from std_srvs.srv import Trigger
from tf2_msgs.msg import TFMessage


class VpePublisherTest(unittest.TestCase):
    def setUp(self):
        rclpy.init()
        self.addCleanup(rclpy.shutdown)
        self.node = rclpy.create_node("test_vpe_publisher")
        self.addCleanup(self.node.destroy_node)
        prefix = Path(get_package_prefix("rclcpp_components"))
        self.process = subprocess.Popen([
            prefix / "lib/rclcpp_components/component_container",
            "--ros-args", "-r", "__node:=vpe_test_container",
        ])
        self.addCleanup(self.stop_container)
        self.loader = self.node.create_client(LoadNode, "/vpe_test_container/_container/load_node")
        self.reset = self.node.create_client(Trigger, "/vpe_publisher/reset")
        self.vision = self.node.create_publisher(PoseWithCovarianceStamped, "/vpe_publisher/pose_cov", 10)
        self.estimates = []
        self.output = self.node.create_subscription(PoseStamped, "/vpe_publisher/vpe", self.estimates.append, 100)
        self.offsets = []
        latched = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.node.create_subscription(TFMessage, "/tf_static", self.on_static_tf, latched)
        self.static = self.node.create_publisher(TFMessage, "/tf_static", latched)
        local = TransformStamped()
        local.header.frame_id = "map"
        local.child_frame_id = "base_link"
        local.transform.rotation.w = 1.0
        self.static.publish(TFMessage(transforms=[local]))

    def stop_container(self):
        self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()

    def on_static_tf(self, msg):
        self.offsets.extend(tf for tf in msg.transforms if tf.child_frame_id == "aruco_map")

    def wait_until(self, predicate):
        deadline = time.monotonic() + 10
        while not predicate():
            self.assertIsNone(self.process.poll(), "VPE container exited")
            self.assertLess(time.monotonic(), deadline, "Missing VPE endpoint, estimate or offset")
            rclpy.spin_once(self.node, timeout_sec=0.05)

    def call(self, client, request):
        self.assertTrue(client.wait_for_service(timeout_sec=15), client.srv_name)
        future = client.call_async(request)
        self.wait_until(future.done)
        result = future.result()
        self.assertTrue(result.success, str(result))

    def start(self, **params):
        params["offset_frame_id"] = "aruco_map"
        self.call(self.loader, LoadNode.Request(
            package_name="clover_core", plugin_name="clover_core::VpePublisherNode",
            parameters=[Parameter(k, value=v).to_parameter_msg() for k, v in params.items()]))
        self.wait_until(lambda: self.vision.get_subscription_count() and
                        self.output.get_publisher_count() and self.static.get_subscription_count() >= 2)

    def frame(self, t, x=0.0, y=0.0, yaw=0.0, *, expected=None, lock=False):
        msg = PoseWithCovarianceStamped()
        msg.header.stamp = Time(seconds=100, nanoseconds=round(t * 1e9)).to_msg()
        msg.header.frame_id = "aruco_map_detected"
        msg.pose.pose.position.x = x
        msg.pose.pose.position.y = y
        msg.pose.pose.orientation.z = math.sin(yaw / 2)
        msg.pose.pose.orientation.w = math.cos(yaw / 2)
        before, locks = len(self.estimates), len(self.offsets)
        self.vision.publish(msg)
        if expected is None:
            deadline = time.monotonic() + 0.1
            while time.monotonic() < deadline:
                rclpy.spin_once(self.node, timeout_sec=0.01)
                self.assertEqual(len(self.estimates), before, f"Unexpected VPE at t={t}")
                self.assertEqual(len(self.offsets), locks, f"Unexpected offset at t={t}")
            return
        self.wait_until(lambda: len(self.estimates) > before and (not lock or len(self.offsets) > locks))
        self.assertEqual(len(self.offsets), locks + int(lock))
        if lock:
            self.assertEqual(self.offsets[-1].header.stamp, msg.header.stamp)
        self.assertEqual(len(self.estimates), before + 1)
        output = self.estimates[-1]
        self.assertEqual(output.header.stamp, msg.header.stamp)
        self.assertEqual(output.header.frame_id, "map")
        self.assertAlmostEqual(output.pose.position.x, expected[0])
        self.assertAlmostEqual(output.pose.position.y, expected[1])

    def test_max_latency_uses_last_accepted_pose_and_time(self):
        clock = self.node.create_publisher(Clock, "/clock", 1)
        self.start(use_sim_time=True, max_latency=0.105, offset_init_samples=1)
        self.wait_until(clock.get_subscription_count)

        def set_time(ms):
            clock.publish(Clock(clock=Time(seconds=100, nanoseconds=ms * 1_000_000).to_msg()))
            rclpy.spin_once(self.node, timeout_sec=0.1)

        set_time(200)
        self.frame(0.094, x=2.0)  # 106 ms old, must not establish the offset.
        self.frame(0.095, expected=(0, 0), lock=True)  # Exactly 105 ms is valid.
        set_time(400)
        self.frame(0.275, x=-0.2)  # Newer timestamp, but already 125 ms old.
        # 1.1 m fits the 255 ms allowance only if neither the pose nor its stamp changed.
        self.frame(0.350, x=1.1, expected=(1.1, 0))

    def test_false_marker_then_fast_flight(self):
        self.start()
        # A first-frame lock would rotate (-4, 2) into (-2, 4) in the local frame.
        yaw = math.atan2(3, 4)
        self.frame(0, 4.0, -2.0, yaw)
        self.frame(1 / 30, yaw=yaw)
        self.frame(2 / 30, yaw=yaw)
        self.frame(3 / 30, yaw=yaw, expected=(0, 0), lock=True)
        self.frame(4 / 30, 3.0, 0.0, yaw)
        self.frame(5 / 30, yaw=yaw, expected=(0, 0))
        for i in range(1, 31):
            d = 2.5 * i / 30
            self.frame((5 + i) / 30, 0.8 * d, 0.6 * d, yaw, expected=(d, 0))
        self.assertEqual(len(self.estimates), 32)
        self.assertEqual(len(self.offsets), 1)

    def test_reset_gap_and_yaw_wrap(self):
        self.start(max_pose_jump=0.5, max_jump_speed=5.0)
        self.frame(0)
        self.frame(0.1)
        self.call(self.reset, Trigger.Request())
        self.frame(0.2)
        self.frame(0.3)
        self.frame(0.9)  # Excessive gap starts a new sequence.
        self.frame(1.0)
        self.frame(0.95)  # Out-of-order candidate starts another.
        self.frame(1.1)
        self.frame(1.2, yaw=3.1)  # Large yaw change, then two small wrapped changes.
        self.frame(1.3, yaw=-3.1)
        self.frame(1.4, yaw=3.1, expected=(0, 0), lock=True)
        self.call(self.reset, Trigger.Request())
        self.frame(1.5, 6.0)
        self.frame(1.6, 6.0)
        self.frame(1.7, 6.0, expected=(0, 0), lock=True)
        self.frame(1.8, 9.0)
        # 1.25 m requires the full 0.2 s since the accepted pose, including the dropped frame.
        self.frame(1.9, 7.25, expected=(1.25, 0))

    def test_yaw_jump_uses_last_accepted_pose_and_time(self):
        self.start(offset_init_samples=1, max_pose_jump=0.0)
        self.frame(0, yaw=3.1, expected=(0, 0), lock=True)
        self.frame(0.03, yaw=-3.1, expected=(0, 0))  # Cross the wrap boundary.
        self.frame(0.06, yaw=-2.55)  # 0.55 rad exceeds the 0.47 rad allowance.
        # A 0.55 rad turn the other way fits only with the full 60 ms allowance.
        self.frame(0.09, yaw=math.tau - 3.65, expected=(0, 0))

    def test_position_filter_with_yaw_filter_disabled(self):
        self.start(offset_init_samples=1, max_yaw_jump=0.0)
        self.frame(0, expected=(0, 0), lock=True)
        self.frame(0.03, x=0.45)  # Limit is 0.405 m.
        self.frame(0.06, x=0.49, yaw=2.0, expected=(0.49, 0))

    def test_single_sample_compatibility(self):
        self.start(offset_init_samples=1, max_pose_jump=0.0)
        self.frame(0, 1.0, expected=(0, 0), lock=True)
        self.frame(0.1, 4.0, expected=(3, 0))
