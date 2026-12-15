"""Verify optical flow and VPE across ROS clock resets, in a loopback-only test graph."""

from contextlib import ExitStack
import subprocess

from geometry_msgs.msg import PoseStamped
from mavros_msgs.msg import OpticalFlowRad, State
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image

from check_graph import spin_for, spin_until, stop_component


def stamp(ms):
    return Time(nanoseconds=ms * 1_000_000).to_msg()


def check_clock(node):
    estimates, flow = [], []
    clock = node.create_publisher(Clock, "/clock", qos_profile_sensor_data)
    state = node.create_publisher(State, "/mavros/state", 1)
    local = node.create_publisher(PoseStamped, "/mavros/local_position/pose", qos_profile_sensor_data)
    vision = node.create_publisher(PoseStamped, "/vpe_publisher/pose", 1)
    suppression = node.create_publisher(PoseStamped, "/mavros/vision_pose/pose", 1)
    images = node.create_publisher(Image, "/main_camera/image_raw", qos_profile_sensor_data)
    calibration = node.create_publisher(CameraInfo, "/main_camera/camera_info", qos_profile_sensor_data)
    estimate_sub = node.create_subscription(PoseStamped, "/vpe_publisher/vpe", estimates.append, 10)
    flow_sub = node.create_subscription(OpticalFlowRad, "/mavros/px4flow/raw/send", flow.append, 10)
    inputs = (state, local, vision, suppression, images, calibration)
    spin_until(node, lambda: clock.get_subscription_count() >= 2 and
               all(pub.get_subscription_count() for pub in inputs) and
               estimate_sub.get_publisher_count() and flow_sub.get_publisher_count(),
               "Vision clock test endpoints did not match", timeout=30.0)

    def tick(ms):
        clock.publish(Clock(clock=stamp(ms)))
        spin_for(node, 0.08)

    def heartbeat(ms, armed, *, connected=True):
        message = State(connected=connected, armed=armed)
        message.header.stamp = stamp(ms)
        state.publish(message)
        spin_for(node, 0.15)

    def pose(ms, x):
        message = PoseStamped()
        message.header.stamp = stamp(ms)
        message.header.frame_id = "map"
        message.pose.position.x = x
        message.pose.orientation.w = 1.0
        return message

    def anchor(ms, x):
        for offset in (0, 30):
            tick(ms + offset)
            local.publish(pose(ms + offset, x))
            spin_for(node, 0.08)
            vision.publish(pose(ms + offset, 0.5))
            spin_for(node, 0.08)
        spin_until(node, lambda: bool(estimates), "VPE failed to confirm a new anchor")
        assert len(estimates) == 1
        assert estimates[0].header.stamp == stamp(ms + 30)
        assert estimates[0].pose.position.x == x
        estimates.clear()

    # Keep the camera frame coincident with the FCU to test timing independently of TF.
    info = CameraInfo(width=160, height=160)
    info.header.frame_id = "base_link"
    info.k = [150., 0., 80., 0., 150., 80., 0., 0., 1.]
    pixels = np.random.default_rng(42).integers(0, 256, (160, 160), dtype=np.uint8)
    image = Image(width=160, height=160, encoding="mono8", step=160, data=pixels.tobytes())
    image.header.frame_id = "base_link"

    def frame_pair(ms, expected=True):
        for offset in (0, 30):
            tick(ms + offset)
            image.header.stamp = stamp(ms + offset)
            images.publish(image)
            spin_for(node, 0.08)
        if expected:
            spin_until(node, lambda: bool(flow), "Flow did not restart from a fresh pair")
            assert len(flow) == 1 and flow[0].integration_time_us == 30000
            assert flow[0].header.stamp == stamp(ms + 30)
            flow.clear()
        else:
            assert not flow, "Flow was not suppressed by a recent VPE pose"

    tick(100000)
    calibration.publish(info)
    heartbeat(100000, False)
    spin_until(node, lambda: bool(estimates), "No bootstrap with a fresh disarmed heartbeat")
    tick(100010)
    heartbeat(100010, True)
    assert all(msg.pose.position.x == 0.0 for msg in estimates)
    estimates.clear()
    anchor(100020, 4.0)
    frame_pair(100060)
    suppression.publish(pose(100090, 1.0))
    spin_for(node, 0.08)
    frame_pair(100100, expected=False)
    frame_pair(100200)
    suppression.publish(pose(100230, 1.0))
    spin_for(node, 0.08)

    heartbeat(200000, True)
    tick(100240)
    vision.publish(pose(100240, 0.5))
    spin_for(node, 0.12)
    assert not estimates, "Invalid heartbeat left the previous session active"
    tick(100250)
    heartbeat(100250, True)
    anchor(100260, 5.0)

    tick(10000)
    heartbeat(10000, False)
    tick(10010)
    vision.publish(pose(10010, 0.5))
    spin_for(node, 0.2)
    assert not estimates, "Replayed bootstrap or reused a pre-reset VPE offset"
    anchor(10020, 7.0)
    frame_pair(10060)

    # A disconnect can arrive while /clock is paused or with an unset stamp.
    for ms, disconnect_stamp, x in ((10100, 10100, 8.0), (10200, 0, 9.0)):
        tick(ms)
        heartbeat(ms, True)
        heartbeat(disconnect_stamp, True, connected=False)
        tick(ms + 10)
        vision.publish(pose(ms + 10, 0.5))
        spin_for(node, 0.12)
        assert not estimates, f"VPE continued after disconnect with stamp {disconnect_stamp} ms"
        tick(ms + 20)
        heartbeat(ms + 20, True)
        anchor(ms + 30, x)


def main():
    rclpy.init()
    with ExitStack() as cleanup:
        cleanup.callback(rclpy.try_shutdown)
        node = rclpy.create_node("clover_vision_clock_test")
        cleanup.callback(node.destroy_node)
        for component, params in (
            ("VpePublisherNode", ["force_init:=true", "offset_frame_id:=clock_test_map"]),
            ("OpticalFlowNode", ["disable_on_vpe:=true", "calc_flow_gyro:=false"]),
        ):
            command = ["ros2", "component", "standalone", "clover_core", f"clover_core::{component}",
                       "-p", "use_sim_time:=true"]
            for param in params:
                command.extend(["-p", param])
            child = subprocess.Popen(command, start_new_session=True)
            cleanup.callback(stop_component, child)
        check_clock(node)


if __name__ == "__main__":
    main()
