"""Exercise simple_offboard against a simulated FCU with delayed pose TF."""

import math
import os
import subprocess
import time
import unittest

from builtin_interfaces.msg import Time
from clover_msgs.srv import GetTelemetry, Navigate, SetPosition, SetVelocity
from geometry_msgs.msg import PoseStamped, TransformStamped
from mavros_msgs.msg import PositionTarget, State
from mavros_msgs.srv import CommandBool, SetMode
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from std_srvs.srv import Trigger
from tf2_msgs.msg import TFMessage


def transform(parent, child, x, y, z, stamp):
    tf = TransformStamped()
    tf.header.frame_id = parent
    tf.header.stamp = stamp
    tf.child_frame_id = child
    tf.transform.translation.x = x
    tf.transform.translation.y = y
    tf.transform.translation.z = z
    tf.transform.rotation.w = 1.0
    return tf


class NavigateTargetTest(unittest.TestCase):
    def setUp(self):
        rclpy.init()
        self.addCleanup(rclpy.shutdown)
        self.node = rclpy.create_node("test_navigate_target", namespace="/test_offboard")
        self.addCleanup(self.node.destroy_node)
        self.state = State(connected=True, mode="POSCTL")
        self.second = 100
        self.arms = 0
        self.clock = self.node.create_publisher(Clock, "clock", qos_profile_sensor_data)
        self.states = self.node.create_publisher(State, "/test_mavros/state", qos_profile_sensor_data)
        self.poses = self.node.create_publisher(
            PoseStamped, "/test_mavros/local_position/pose", qos_profile_sensor_data)
        self.tf = self.node.create_publisher(TFMessage, "tf", 10)
        latched = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        static = self.node.create_publisher(TFMessage, "tf_static", latched)
        static.publish(TFMessage(transforms=[
            transform("aruco_map", "aruco_36", 0.0, 0.0, 0.0, Time()),
            transform("aruco_map", "aruco_31", 1.5, -0.75, 0.0, Time()),
        ]))
        self.dynamic_targets = []
        self.static_targets = []
        self.body = None
        self.node.create_subscription(TFMessage, "tf", self.on_tf, 100)
        self.node.create_subscription(TFMessage, "tf_static", self.on_static_tf, latched)
        self.node.create_service(SetMode, "/test_mavros/set_mode", self.set_mode)
        self.node.create_service(CommandBool, "/test_mavros/cmd/arming", self.arm)
        self.navigate = self.node.create_client(Navigate, "navigate")
        self.telemetry = self.node.create_client(GetTelemetry, "get_telemetry")
        self.position = self.node.create_client(SetPosition, "set_position")
        self.land = self.node.create_client(Trigger, "land")
        self.process = subprocess.Popen([
            os.environ["SIMPLE_OFFBOARD_EXECUTABLE"], "--ros-args",
            "-r", "__ns:=/test_offboard", "-r", "/clock:=clock",
            "-r", "/tf:=tf", "-r", "/tf_static:=tf_static",
            "-p", "mavros:=test_mavros", "-p", "use_sim_time:=true",
            "-p", "telemetry_transform_timeout:=0.0",
        ])
        self.addCleanup(self.stop_offboard)
        for client in (self.navigate, self.telemetry, self.position, self.land):
            self.assertTrue(client.wait_for_service(timeout_sec=15.0), client.srv_name)
        self.wait_until(lambda: self.clock.get_subscription_count() and
                        self.poses.get_subscription_count() and self.states.get_subscription_count())

    def stop_offboard(self):
        self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()

    def on_tf(self, msg):
        for tf in msg.transforms:
            if tf.child_frame_id == "navigate_target":
                self.dynamic_targets.append(tf)
            if tf.child_frame_id == "body":
                self.body = tf

    def on_static_tf(self, msg):
        self.static_targets.extend(tf for tf in msg.transforms if tf.child_frame_id == "navigate_target")

    def publish_inputs(self, map_x=2.0):
        # Freeze ROS time 200 ms ahead of both dynamic transforms. An exact-time
        # wait cannot succeed, and wall-clock service deadlines still bound the test.
        stamp = Time(sec=self.second)
        self.clock.publish(Clock(clock=Time(sec=self.second, nanosec=200_000_000)))
        height = 1.0 if self.state.armed else 0.0
        base = transform("map", "base_link", 2.0, 3.0, height, stamp)
        self.tf.publish(TFMessage(transforms=[
            base, transform("map", "aruco_map", map_x, 3.0, 0.0, stamp),
            transform("map", "stale", 9.0, 0.0, 0.0, Time(sec=self.second - 5)),
        ]))
        pose = PoseStamped(header=base.header)
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = 2.0, 3.0, height
        pose.pose.orientation.w = 1.0
        self.poses.publish(pose)
        self.state.header.stamp = stamp
        self.states.publish(self.state)

    def set_mode(self, request, response):
        self.state.mode = request.custom_mode
        if self.state.mode == "AUTO.LAND":
            self.state.armed = False
            self.second += 1
        self.publish_inputs()
        response.mode_sent = True
        return response

    def arm(self, request, response):
        self.assertTrue(request.value)
        self.arms += 1
        self.state.armed = True
        self.second += 1
        self.publish_inputs()
        response.success = True
        return response

    def wait_until(self, predicate):
        deadline = time.monotonic() + 10
        while not predicate():
            self.assertLess(time.monotonic(), deadline, "Timed out waiting for simulated FCU or TF")
            rclpy.spin_once(self.node, timeout_sec=0.05)

    def call(self, client, request):
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self.node, future, timeout_sec=8.0)
        self.assertTrue(future.done(), client.srv_name)
        return future.result()

    def go(self, frame, auto_arm=False):
        result = self.call(self.navigate, Navigate.Request(
            frame_id=frame, z=1.0, yaw=math.nan, auto_arm=auto_arm))
        self.assertTrue(result.success, result.message)

    def ready(self):
        self.publish_inputs()
        if self.body is None or self.body.header.stamp.sec != self.second:
            return False
        body = self.call(self.telemetry, GetTelemetry.Request(frame_id="body"))
        marker = self.call(self.telemetry, GetTelemetry.Request(frame_id="aruco_36"))
        return (body.connected and body.armed == self.state.armed and body.z == 0.0
                and marker.z == float(self.state.armed))

    def wait_for_static_target(self, x):
        self.wait_until(lambda: any(
            tf.header.stamp.sec == self.second and tf.transform.translation.x == x
            for tf in self.static_targets))

    def test_first_read_after_marker_change(self):
        for flight in (1, 2):
            self.wait_until(self.ready)
            self.go("body", auto_arm=True)
            self.assertEqual(self.arms, flight)
            self.wait_until(lambda: self.body is not None and self.body.header.stamp.sec == self.second
                            and self.body.transform.translation.z == 1.0)

            # The FCU is exactly above 36. No sleep, spin or retry between these calls.
            self.go("aruco_36")
            self.go("aruco_31")
            target = self.call(self.telemetry, GetTelemetry.Request(frame_id="navigate_target"))
            self.assertEqual((target.x, target.y, target.z), (-1.5, 0.75, 0.0))
            self.wait_for_static_target(3.5)

            # Only the timer can follow a map correction without a new command.
            self.second += 1
            self.publish_inputs(map_x=2.5)
            self.wait_for_static_target(4.0)
            target = self.call(self.telemetry, GetTelemetry.Request(frame_id="navigate_target"))
            self.assertEqual((target.x, target.y, target.z), (-2.0, 0.75, 0.0))

            result = self.call(self.land, Trigger.Request())
            self.assertTrue(result.success, result.message)
            self.assertFalse(self.dynamic_targets)

    def test_lagged_setpoints(self):
        self.state.armed = True
        self.state.mode = "OFFBOARD"
        received = []
        self.node.create_subscription(PositionTarget, "/test_mavros/setpoint_raw/local", received.append, 10)
        velocity = self.node.create_client(SetVelocity, "set_velocity")
        self.assertTrue(velocity.wait_for_service(timeout_sec=5.0))
        self.wait_until(self.ready)
        rejected = self.call(self.position, SetPosition.Request(frame_id="stale", z=1.0))
        self.assertFalse(rejected.success)
        result = self.call(self.position, SetPosition.Request(frame_id="body", x=-1.0, yaw=0.0))
        self.assertTrue(result.success, result.message)
        target = self.call(self.telemetry, GetTelemetry.Request(frame_id="navigate_target"))
        self.assertEqual((target.x, target.y, target.z), (1.0, 0.0, 0.0))
        self.wait_for_static_target(1.0)

        # body resolves in serve(), while the marker resolves on each publish().
        for frame, vx, yaw in (("body", 0.5, 0.25), ("aruco_31", -0.5, -0.25)):
            result = self.call(velocity, SetVelocity.Request(frame_id=frame, vx=vx, yaw=yaw))
            self.assertTrue(result.success, result.message)
            self.wait_until(lambda: received and received[-1].velocity.x == vx)
            self.assertAlmostEqual(received[-1].yaw, yaw)
        self.assertFalse(self.dynamic_targets)
