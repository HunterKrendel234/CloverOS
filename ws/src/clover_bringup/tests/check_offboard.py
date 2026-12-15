"""Check navigation against delayed MAVROS TF. Run only on an isolated loopback ROS graph."""

import math
from pathlib import Path
import subprocess

from ament_index_python.packages import get_package_prefix
from clover_msgs.msg import NavTarget
from clover_msgs.srv import GetTelemetry, Navigate, SetPosition
from geometry_msgs.msg import PoseStamped, TransformStamped, TwistStamped
from mavros_msgs.msg import State
from mavros_msgs.srv import SetMode
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from std_srvs.srv import Trigger
from tf2_ros import TransformBroadcaster

from check_graph import spin_until, stop_component


def check_goals(node):
    state = node.create_publisher(State, "/mock_fcu/state", qos_profile_sensor_data)
    position = node.create_publisher(PoseStamped, "/mock_fcu/local_position/pose", qos_profile_sensor_data)
    velocity = node.create_publisher(TwistStamped, "/mock_fcu/local_position/velocity_body", qos_profile_sensor_data)
    tf = TransformBroadcaster(node)
    set_position = node.create_client(SetPosition, "/mock_fcu/set_position")
    navigate = node.create_client(Navigate, "/mock_fcu/navigate")
    get_telemetry = node.create_client(GetTelemetry, "/mock_fcu/get_telemetry")
    for service in (set_position, navigate, get_telemetry):
        assert service.wait_for_service(timeout_sec=5.0), service.srv_name
    for source in (state, position, velocity):
        spin_until(node, source.get_subscription_count, "Offboard subscriber did not match")
    spin_until(node, lambda: node.count_subscribers("/tf"), "Missing offboard TF listener")

    def call(service, request):
        future = service.call_async(request)
        spin_until(node, future.done, f"No response from {service.srv_name}")
        return future.result()

    def sample(x):
        pose = PoseStamped()
        pose.header.stamp = node.get_clock().now().to_msg()
        pose.header.frame_id = "map"
        pose.pose.position.x = x
        pose.pose.position.z = 1.0
        pose.pose.orientation.w = 1.0
        position.publish(pose)
        transform = TransformStamped()
        transform.header = pose.header
        transform.child_frame_id = "base_link"
        transform.transform.translation.x = x
        transform.transform.translation.z = 1.0
        transform.transform.rotation.w = 1.0
        tf.sendTransform(transform)
        speed = TwistStamped()
        speed.header.stamp = pose.header.stamp
        speed.header.frame_id = "base_link"
        speed.twist.linear.x = 0.25
        speed.twist.linear.z = 0.5
        velocity.publish(speed)

    def target():
        return call(get_telemetry, GetTelemetry.Request(frame_id="navigate_target"))

    heartbeat = State(connected=True, armed=True, mode="OFFBOARD")

    def publish_state():
        heartbeat.header.stamp = node.get_clock().now().to_msg()
        state.publish(heartbeat)

    state_timer = node.create_timer(0.1, publish_state)
    publish_state()
    sample(0.0)
    spin_until(node, lambda: call(get_telemetry, GetTelemetry.Request(frame_id="map")).connected,
               "No FCU heartbeat")
    response = call(set_position, SetPosition.Request(z=1.0, frame_id="map"))
    assert response.success, response.message

    # Late joiner and a pose strictly after the first goal. Keep this TF stamp
    # fixed until the first query for the next goal, as with a delayed pose.
    targets = []
    node.create_subscription(NavTarget, "/simple_offboard/target", targets.append,
                             QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    spin_until(node, lambda: targets and targets[-1].active, "No active target")
    sample(0.0)
    spin_until(node, lambda: (t := target()).x == 0.0 and t.vx == 0.25, "Previous goal was not reached")
    response = call(navigate, Navigate.Request(x=2.0, z=1.0, yaw=math.pi / 2, frame_id="map"))
    assert response.success, response.message
    telemetry = target()
    assert abs(telemetry.x) < 1e-5 and abs(telemetry.y - 2.0) < 1e-5, (
        "Expected the new goal in its yaw frame, got", telemetry)
    assert abs(telemetry.yaw + math.pi / 2) < 1e-5, telemetry
    assert abs(telemetry.vx) < 1e-5 and abs(telemetry.vy + 0.25) < 1e-5 and telemetry.vz == 0.5, telemetry

    sample(2.0)
    spin_until(node, lambda: abs(target().y) < 1e-5, "New goal was not reached")
    response = call(navigate, Navigate.Request(x=math.nan, y=1.0, frame_id="map"))
    assert not response.success and "only together" in response.message, response
    assert targets[-1].active and abs(target().y) < 1e-5, "Rejected command changed the target"

    heartbeat.mode = "POSCTL"
    publish_state()
    spin_until(node, lambda: not targets[-1].active, "Target stayed active after pilot takeover")
    telemetry = target()
    assert telemetry.mode == "POSCTL" and math.isnan(telemetry.x) and math.isnan(telemetry.vx), telemetry

    # A mode_sent acknowledgement does not mean that PX4 changed mode.
    requested_modes = []
    change_mode = False

    def set_mode(request, response):
        requested_modes.append(request.custom_mode)
        if change_mode:
            heartbeat.mode = request.custom_mode
            publish_state()
        response.mode_sent = True
        return response

    node.create_service(SetMode, "/mock_fcu/set_mode", set_mode)
    land = node.create_client(Trigger, "/mock_fcu/land")
    assert land.wait_for_service(timeout_sec=5.0)
    heartbeat.mode = "OFFBOARD"
    publish_state()
    spin_until(node, lambda: call(get_telemetry, GetTelemetry.Request()).mode == "OFFBOARD",
               "FCU did not return to OFFBOARD")
    response = call(land, Trigger.Request())
    assert not response.success and "timed out" in response.message, response
    change_mode = True
    response = call(land, Trigger.Request())
    assert response.success, response.message
    assert requested_modes == ["AUTO.LAND", "AUTO.LAND"], requested_modes
    state_timer.cancel()
    spin_until(node, lambda: not call(get_telemetry, GetTelemetry.Request()).connected,
               "Expired heartbeat still reports a connected FCU")


def main():
    executable = Path(get_package_prefix("clover_core")) / "lib/clover_core/simple_offboard"
    rclpy.init()
    node = rclpy.create_node("clover_offboard_test")
    try:
        child = subprocess.Popen([
            str(executable), "--ros-args",
            "-r", "__ns:=/mock_fcu", "-p", "mavros:=mock_fcu",
        ], start_new_session=True)
        try:
            check_goals(node)
        finally:
            stop_component(child)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
