"""Exercise the actual Jazzy component publishers without camera or FCU hardware."""

import argparse
from contextlib import ExitStack
import os
import signal
import socket
import struct
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time
from urllib.request import urlopen

import yaml

from ament_index_python.packages import get_package_share_directory
import cv2
from clover_msgs.srv import SetPosition, SetVelocity
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, TransformStamped
from mavros_msgs.msg import OpticalFlowRad, PositionTarget, State, TimesyncStatus
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.time import Time
from rclpy.parameter import parameter_value_to_python
from rclpy.qos import (DurabilityPolicy, LivelinessPolicy, QoSCompatibility, QoSProfile, ReliabilityPolicy,
                       qos_check_compatible, qos_profile_sensor_data)
from rcl_interfaces.srv import GetParameters
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image, Imu, Range
from tf2_msgs.msg import TFMessage
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster


def stop_component(child):
    if child.poll() is not None:
        return
    try:
        os.killpg(child.pid, signal.SIGINT)
    except ProcessLookupError:
        pass
    try:
        child.wait(timeout=3)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait()


def check_mavros_parameters(node):
    expected = {
        "/mavros_node": {"gcs_url": "tcp-l://0.0.0.0:5760"},
        "time": {"timesync_mode": "MAVLINK", "timesync_rate": 10.0, "system_time_rate": 1.0,
                 "convergence_window": 100, "max_rtt_sample": 10},
        "imu": {"frame_id": "base_link", "angular_velocity_stdev": 0.00034906585039886593},
        "local_position": {"frame_id": "map", "tf.send": True, "tf.child_frame_id": "base_link"},
        "px4flow": {"frame_id": "px4flow", "ranger_min_range": 0.3, "ranger_max_range": 5.0},
        "setpoint_raw": {"thrust_scaling": 1.0},
    }
    for plugin, params in expected.items():
        node_path = plugin if plugin.startswith("/") else f"/mavros/{plugin}"
        client = node.create_client(GetParameters, f"{node_path}/get_parameters")
        try:
            assert client.wait_for_service(timeout_sec=5.0), plugin
            future = client.call_async(GetParameters.Request(names=list(params)))
            rclpy.spin_until_future_complete(node, future, timeout_sec=5.0)
            assert future.done(), plugin
            actual = {name: parameter_value_to_python(value)
                      for name, value in zip(params, future.result().values)}
            assert actual == params, (plugin, actual, params)
        finally:
            node.destroy_client(client)


def read_mavlink(peer, message_id, layout, deadline):
    while time.monotonic() < deadline:
        peer.settimeout(max(0.001, deadline - time.monotonic()))
        try:
            packet = peer.recv(4096)
        except TimeoutError:
            break
        if len(packet) >= 12 and packet[0] == 0xFD:
            received_id, start = int.from_bytes(packet[7:10], "little"), 10
        elif len(packet) >= 8 and packet[0] == 0xFE:
            received_id, start = packet[5], 6
        else:
            continue
        if received_id == message_id:
            # MAVLink 2 can truncate trailing zero bytes and append extension fields.
            size = struct.calcsize(layout)
            payload = packet[start:start + min(packet[1], size)]
            return struct.unpack(layout, payload.ljust(size, b"\0"))
    raise AssertionError(f"MAVLink message {message_id} did not arrive on loopback")


def check_mavros_flow(node, peer, reliable):
    publisher = node.create_publisher(OpticalFlowRad, "/mavros/px4flow/raw/send", reliable)
    try:
        deadline = time.monotonic() + 5.0
        while not publisher.get_subscription_count():
            assert time.monotonic() < deadline, "MAVROS flow subscriber did not match"
            rclpy.spin_once(node, timeout_sec=0.1)
        sample = OpticalFlowRad(
            integration_time_us=33333, integrated_x=0.125, integrated_y=0.25,
            integrated_xgyro=0.03125, integrated_ygyro=0.0625, integrated_zgyro=0.5,
            time_delta_distance_us=0, distance=-1.0, quality=123,
        )
        sample.header.stamp = node.get_clock().now().to_msg()
        sample.header.frame_id = "base_link"
        publisher.publish(sample)
        _, duration, x, y, gx, gy, gz, range_age, distance, temperature, _, quality = read_mavlink(
            peer, 106, "<QI5fIfhBB", time.monotonic() + 5.0)
        assert (duration, range_age, distance, temperature, quality) == (33333, 0, -1.0, 0, 123)
        np.testing.assert_allclose((x, y, gx, gy, gz), (0.125, -0.25, 0.03125, -0.0625, -0.5),
                                   atol=1e-6, rtol=0)
    finally:
        node.destroy_publisher(publisher)


def spin_until(node, condition, description, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, description
        rclpy.spin_once(node, timeout_sec=0.02)


def spin_for(node, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=max(0.0, deadline - time.monotonic()))


def assert_qos_compatible(offered, requested, description):
    compatibility, reason = qos_check_compatible(offered, requested)
    assert compatibility != QoSCompatibility.ERROR, f"{description}: {reason}"


def check_publisher_qos(node, publisher):
    topic = publisher.topic_name
    # Compare resolved endpoint profiles on both sides. CycloneDDS exposes
    # infinite deadlines and leases in discovery, while presets leave them unset.
    offers = [
        endpoint for endpoint in node.get_publishers_info_by_topic(topic)
        if (endpoint.node_name, endpoint.node_namespace) == (node.get_name(), node.get_namespace())
    ]
    assert len(offers) == 1, f"{topic}: expected one publisher from the test node"
    subscriptions = node.get_subscriptions_info_by_topic(topic)
    assert subscriptions, f"{topic}: no discovered subscriptions"
    for endpoint in subscriptions:
        assert_qos_compatible(offers[0].qos_profile, endpoint.qos_profile,
                              f"{topic} -> {endpoint.node_namespace.rstrip('/')}/{endpoint.node_name}")


def check_force_init(node, estimates, pose_input, state_pub, pose):
    spin_for(node, 0.2)
    assert not estimates, "VPE sent zero before a fresh FCU state"

    stale = State(connected=True)
    stale.header.stamp = (node.get_clock().now() - Duration(seconds=10)).to_msg()
    state_pub.publish(stale)
    spin_for(node, 0.2)
    assert not estimates, "VPE sent zero using a stale heartbeat"

    fresh = State(connected=True)
    fresh.header.stamp = node.get_clock().now().to_msg()
    state_pub.publish(fresh)
    spin_until(node, lambda: bool(estimates), "No disarmed bootstrap pose")
    last_zero = estimates[-1]
    zero_pose = last_zero.pose.pose if hasattr(last_zero.pose, "pose") else last_zero.pose
    assert zero_pose.position.x == 0.0

    pose.header.stamp = (Time.from_msg(last_zero.header.stamp) - Duration(seconds=0.04)).to_msg()
    count = len(estimates)
    pose_input.publish(pose)
    spin_until(node, lambda: len(estimates) > count, "VPE lost the first real frame after bootstrap")
    real = estimates[-1]
    assert real.header.stamp == pose.header.stamp
    count = len(estimates)
    spin_for(node, 0.25)
    assert len(estimates) == count, "Bootstrap continued after a real pose"
    estimates[:] = [real]


def check_force_init_stops(node, state_pub, reliable):
    state_subscribers = state_pub.get_subscription_count()
    for armed in (True, False):
        topic = "/flight_test/bootstrap_armed" if armed else "/flight_test/bootstrap_deadline"
        seen = []
        sub = node.create_subscription(PoseStamped, topic, seen.append, reliable)
        command = [
            "ros2", "component", "standalone", "clover_core", "clover_core::VpePublisherNode",
            "-p", "force_init:=true", "-p", "force_init_timeout:=0.5", "-p", f"output_topic:={topic}",
        ]
        with ExitStack() as cleanup:
            child = subprocess.Popen(command, start_new_session=True)
            cleanup.callback(stop_component, child)
            cleanup.callback(node.destroy_subscription, sub)
            spin_until(node, lambda: state_pub.get_subscription_count() > state_subscribers
                       and sub.get_publisher_count(), "Bootstrap test endpoints did not match")

            def heartbeat(is_armed):
                state = State(connected=True, armed=is_armed)
                state.header.stamp = node.get_clock().now().to_msg()
                state_pub.publish(state)

            heartbeat(False)
            spin_until(node, lambda: bool(seen), "Bootstrap did not start")
            heartbeat(armed)
            spin_for(node, 0.2 if armed else 0.6)
            count = len(seen)
            # Disarming or receiving a new heartbeat must not restart a spent bootstrap.
            heartbeat(False)
            spin_for(node, 0.25)
            assert len(seen) == count, "Bootstrap restarted after arming or its deadline"
        spin_until(node, lambda: state_pub.get_subscription_count() == state_subscribers,
                   "Bootstrap test node did not leave the graph")


def check_vpe_anchor(node, state_pub, reliable):
    estimates = []
    topic = "/flight_test/anchored_vision_pose"
    state_subscribers = state_pub.get_subscription_count()
    with ExitStack() as cleanup:
        child = subprocess.Popen([
            "ros2", "component", "standalone", "clover_core", "clover_core::VpePublisherNode",
            "-p", "offset_frame_id:=flight_test_aruco_map", "-p", "offset_timeout:=0.45",
            "-p", f"output_topic:={topic}",
        ], start_new_session=True)
        cleanup.callback(stop_component, child)
        sub = node.create_subscription(PoseStamped, topic, estimates.append, reliable)
        cleanup.callback(node.destroy_subscription, sub)
        vision = node.create_publisher(PoseStamped, "/vpe_publisher/pose", reliable)
        local = node.create_publisher(PoseStamped, "/mavros/local_position/pose", qos_profile_sensor_data)
        clock = node.create_publisher(TimesyncStatus, "/mavros/timesync_status", qos_profile_sensor_data)
        for publisher in (vision, local, clock):
            cleanup.callback(node.destroy_publisher, publisher)
        spin_until(node, lambda: sub.get_publisher_count() and local.get_subscription_count()
                   and clock.get_subscription_count() and state_pub.get_subscription_count() > state_subscribers,
                   "VPE anchor test endpoints did not match")

        def heartbeat(connected):
            state = State(connected=connected, armed=True)
            state.header.stamp = node.get_clock().now().to_msg()
            state_pub.publish(state)
            spin_for(node, 0.06)

        def observe(anchor_x=None, stale=False):
            stamp = node.get_clock().now() - Duration(seconds=0.04)
            if anchor_x is not None:
                for delta in ((-0.08,) if stale else (-0.015, 0.015)):
                    anchor = PoseStamped()
                    anchor.header.frame_id = "map"
                    anchor.header.stamp = (stamp + Duration(seconds=delta)).to_msg()
                    anchor.pose.position.x = anchor_x + delta
                    anchor.pose.position.y = 2.0
                    anchor.pose.position.z = 1.0
                    anchor.pose.orientation.z = np.sin((0.4 + delta) / 2)
                    anchor.pose.orientation.w = np.cos((0.4 + delta) / 2)
                    local.publish(anchor)
                    spin_for(node, 0.02)
            board = PoseStamped()
            board.header.stamp = stamp.to_msg()
            board.pose.position.x = 0.5
            board.pose.orientation.w = 1.0
            vision.publish(board)
            spin_for(node, 0.06)

        def reacquire(anchor_x):
            count = len(estimates)
            for _ in range(2):
                observe(anchor_x)
            spin_until(node, lambda: len(estimates) > count, "VPE did not align to a fresh anchor")
            assert len(estimates) == count + 1
            pose = estimates[-1].pose
            np.testing.assert_allclose(
                (pose.position.x, pose.position.y, pose.position.z, pose.orientation.z, pose.orientation.w),
                (anchor_x, 2.0, 1.0, np.sin(0.2), np.cos(0.2)), atol=1e-6, rtol=0)

        heartbeat(True)
        spin_for(node, 0.13)
        for _ in range(2):
            observe(4.0, stale=True)
        assert not estimates, "VPE aligned to an 80 ms old anchor"
        reacquire(4.0)

        spin_for(node, 0.5)
        for _ in range(2):
            observe()
        assert len(estimates) == 1, "VPE reused an expired offset"
        reacquire(4.0)

        for uptime in (90_000_000_000, 1_000_000_000):
            status = TimesyncStatus(remote_timestamp_ns=uptime)
            status.header.stamp = node.get_clock().now().to_msg()
            clock.publish(status)
            spin_for(node, 0.05)
        for _ in range(2):
            observe()
        assert len(estimates) == 2, "VPE reused a pre-reboot offset"
        reacquire(7.0)

        heartbeat(False)
        observe(7.0)
        assert len(estimates) == 3, "VPE published while disconnected"
        heartbeat(True)
        for _ in range(2):
            observe()
        assert len(estimates) == 3, "VPE reused a pre-disconnect offset"
        reacquire(9.0)


def check_flow_frames(node, reliable):
    flow = []
    sub = node.create_subscription(OpticalFlowRad, "/mavros/px4flow/raw/send", flow.append, reliable)
    images = node.create_publisher(Image, "/main_camera/image_raw", qos_profile_sensor_data)
    calibration = node.create_publisher(CameraInfo, "/main_camera/camera_info", qos_profile_sensor_data)
    imu = node.create_publisher(Imu, "/mavros/imu/data", qos_profile_sensor_data)
    vision = node.create_publisher(PoseStamped, "/mavros/vision_pose/pose", reliable)
    static_tf = StaticTransformBroadcaster(node)
    dynamic_tf = TransformBroadcaster(node)
    transform = TransformStamped()
    transform.header.frame_id = "base_link"
    transform.child_frame_id = "main_camera_optical"
    transform.transform.rotation.x = np.sqrt(0.5)
    transform.transform.rotation.y = -np.sqrt(0.5)
    static_tf.sendTransform(transform)

    inputs = (images, calibration, imu)
    def inputs_matched():
        return all(
            pub.get_subscription_count() and any(
                endpoint.node_name == "optical_flow"
                for endpoint in node.get_subscriptions_info_by_topic(pub.topic_name)
            )
            for pub in inputs
        )

    spin_until(node, inputs_matched, "Optical Flow sensor endpoints did not match")
    for pub in inputs:
        check_publisher_qos(node, pub)
    info = CameraInfo(width=160, height=160)
    info.header.frame_id = transform.child_frame_id
    info.k = [150., 0., 80., 0., 150., 80., 0., 0., 1.]
    calibration.publish(info)
    spin_for(node, 0.1)

    textured = np.random.default_rng(17).integers(0, 256, (160, 160), dtype=np.uint8)

    def frame_pair(first, second, offsets, body_delta=None):
        start = node.get_clock().now() - Duration(seconds=0.075)
        if body_delta is not None:
            initial = TransformStamped()
            initial.header.frame_id = "map"
            initial.header.stamp = start.to_msg()
            initial.child_frame_id = "base_link"
            initial.transform.rotation.w = 1.0
            final = TransformStamped()
            final.header.frame_id = "map"
            final.header.stamp = (start + Duration(seconds=0.07)).to_msg()
            final.child_frame_id = "base_link"
            rotation = final.transform.rotation
            rotation.x, rotation.y, rotation.z = body_delta
            rotation.w = np.sqrt(1.0 - np.dot(body_delta, body_delta))
            dynamic_tf.sendTransform([initial, final])
            estimate = PoseStamped()
            estimate.header.stamp = start.to_msg()
            estimate.pose.position.x = 1.0
            estimate.pose.orientation.w = 1.0
            vision.publish(estimate)
            spin_for(node, 0.05)
        for offset in offsets:
            sample = Imu()
            sample.header.frame_id = "base_link"
            sample.header.stamp = (start + Duration(seconds=offset)).to_msg()
            sample.angular_velocity.x = 0.2
            imu.publish(sample)
            spin_for(node, 0.01)
        for offset, pixels in ((0.0, first), (0.07, second)):
            image = Image(width=160, height=160, encoding="mono8", step=160, data=pixels.tobytes())
            image.header.frame_id = transform.child_frame_id
            image.header.stamp = (start + Duration(seconds=offset)).to_msg()
            images.publish(image)
            spin_for(node, 0.08)
        spin_for(node, 0.12)

    blank = np.full_like(textured, 128)
    frame_pair(blank, blank, (0.0, 0.035, 0.07))
    assert not flow, "Uniform images generated a flight flow estimate"
    frame_pair(textured, textured, (0.0, 0.07))
    assert not flow, "An interior IMU gap generated a flight flow estimate"
    frame_pair(textured, np.roll(textured, 2, axis=0), (0.0, 0.035, 0.07))
    assert flow, "Textured frames with fresh IMU generated no flow"
    assert flow[-1].integration_time_us == 70000
    np.testing.assert_allclose(flow[-1].integrated_xgyro, 0.014, atol=1e-5, rtol=0)
    flow.clear()
    delta = np.array((0.006, -0.008, 0.0045))
    frame_pair(textured, textured, (), delta)
    assert flow, "Stamped TF fallback sent no flow with IMU gaps and a recent vision pose"
    assert flow[-1].integration_time_us == 70000
    np.testing.assert_allclose(
        (flow[-1].integrated_xgyro, flow[-1].integrated_ygyro, flow[-1].integrated_zgyro),
        2.0 * delta, atol=1e-5, rtol=0)
    for pub in (images, calibration, imu, vision):
        node.destroy_publisher(pub)
    node.destroy_subscription(sub)


def check_offboard_stop(node, state_pub, reliable):
    received = []
    sub = node.create_subscription(PositionTarget, "/mavros/setpoint_raw/local", received.append, reliable)
    clock = node.create_publisher(Clock, "/clock", qos_profile_sensor_data)
    client = node.create_client(SetVelocity, "/set_velocity")
    assert client.wait_for_service(timeout_sec=5.0)
    spin_until(node, clock.get_subscription_count, "Offboard ROS clock endpoint did not match")

    def publish_clock(seconds):
        message = Clock()
        message.clock.sec = seconds
        clock.publish(message)

    publish_clock(1000)
    spin_for(node, 0.1)
    for terminal_mode in ("POSCTL", None):
        state = State(connected=True, armed=True, mode="OFFBOARD")
        state.header.stamp = node.get_clock().now().to_msg()
        state_pub.publish(state)
        spin_for(node, 0.1)
        request = SetVelocity.Request(vx=0.25, vy=0.0, vz=0.0, yaw=0.0, frame_id="map")
        future = client.call_async(request)
        spin_until(node, future.done, "set_velocity did not respond")
        assert future.result().success, future.result().message
        spin_until(node, lambda: bool(received), "No OFFBOARD setpoint")
        if terminal_mode:
            publish_clock(1010)
            spin_until(node, lambda: received[-1].header.stamp.sec == 1010,
                       "A ROS clock jump stopped setpoints despite a fresh FCU heartbeat")
            state.mode = terminal_mode
            state.header.stamp = node.get_clock().now().to_msg()
            state_pub.publish(state)
        spin_for(node, 0.7)
        count = len(received)
        spin_for(node, 0.2)
        assert len(received) == count, "Setpoints continued after pilot takeover or heartbeat loss"
        received.clear()
    node.destroy_client(client)

    targets = []

    def receive_tf(message):
        targets.extend(t for t in message.transforms if t.child_frame_id == "navigate_target")

    target_sub = node.create_subscription(TFMessage, "/tf", receive_tf, reliable)
    position_client = node.create_client(SetPosition, "/set_position")
    assert position_client.wait_for_service(timeout_sec=5.0)
    for stamp, x in ((1020, 1.0), (1020, 2.0), (1015, 3.0)):
        publish_clock(stamp)
        spin_for(node, 0.1)
        state_pub.publish(State(connected=True, armed=True, mode="OFFBOARD"))
        spin_for(node, 0.1)
        request = SetPosition.Request(x=x, y=0.0, z=1.0, yaw=0.0, frame_id="map")
        future = position_client.call_async(request)
        spin_until(node, future.done, "set_position did not respond")
        assert future.result().success, future.result().message
        spin_until(node, lambda: any(
            target.header.stamp.sec == stamp and target.transform.translation.x == x
            for target in targets), f"Goal x={x} was lost at ROS time {stamp}")

    node.destroy_client(position_client)
    node.destroy_subscription(target_sub)
    node.destroy_publisher(clock)
    node.destroy_subscription(sub)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mavros", action="store_true", help="Check MAVROS with the image's GeographicLib datasets")
    parser.add_argument("--pose-cov", action="store_true", help="Exercise optional covariance output")
    args = parser.parse_args()
    share = Path(get_package_share_directory("clover_bringup"))
    map_path = share / "maps/map.txt"
    rclpy.init()
    node = rclpy.create_node("clover_graph_test")
    image = []
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         reliability=ReliabilityPolicy.RELIABLE, liveliness=LivelinessPolicy.AUTOMATIC)
    reliable = QoSProfile(depth=1, durability=DurabilityPolicy.VOLATILE,
                          reliability=ReliabilityPolicy.RELIABLE, liveliness=LivelinessPolicy.AUTOMATIC)
    vision_pose = "/mavros/vision_pose/pose"
    vision_cov = "/mavros/vision_pose/pose_cov"
    components = [
        ["aruco_pose", "aruco_pose::ArucoMapNode", "-p", f"map:={map_path}",
         "-e", "use_intra_process_comms:=true"],
        ["clover_core", "clover_core::OpticalFlowNode", "-p", "calc_flow_gyro:=true",
         "-p", "allow_tf_gyro_fallback:=true", "-p", "disable_on_vpe:=false"],
        ["clover_core", "clover_core::VpePublisherNode",
         "-p", f"output_topic:={vision_pose}", "-p", f"output_cov_topic:={vision_cov}"],
    ]
    if not args.mavros:
        components[-1].extend(["-p", "force_init:=true"])
    if args.pose_cov:
        components[-1].extend(["-p", "publish_pose_cov:=true"])
    range_topic = "/flight_test/range"
    active, inactive = (vision_cov, vision_pose) if args.pose_cov else (vision_pose, vision_cov)
    try:
        with ExitStack() as cleanup:
            commands = [["ros2", "component", "standalone", *component] for component in components]
            if args.mavros:
                peer = cleanup.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
                peer.bind(("127.0.0.1", 0))
                peer_port = peer.getsockname()[1]
                config = Path(cleanup.enter_context(TemporaryDirectory())) / "graph.yaml"
                mavros = yaml.safe_load((share / "config/clover.yaml").read_text(encoding="utf-8"))["mavros"]
                mavros["fcu_url"] = f"udp://127.0.0.1:14550@127.0.0.1:{peer_port}"
                config.write_text(yaml.safe_dump({
                    "features": {"camera": False, "mavros": True, "web": True, "aruco_vpe": False},
                    "mavros": mavros,
                    "rangefinder": {"topic": range_topic},
                }), encoding="utf-8")
                commands.append(["ros2", "launch", "clover_bringup", "clover.launch.py",
                                 f"config_file:={config}"])
            else:
                commands.append(["ros2", "run", "clover_core", "simple_offboard", "--ros-args",
                                 "-p", "state_timeout:=0.5", "-p", "use_sim_time:=true"])
            children = []
            for command in commands:
                child = subprocess.Popen(command, start_new_session=True)
                children.append(child)
                cleanup.callback(stop_component, child)
            # Subscribe after discovery to test delivery to a late joiner.
            deadline = time.monotonic() + 30
            topics = ("/aruco_map/image", active, "/mavros/px4flow/raw/send")
            while not all(node.count_publishers(topic) for topic in topics):
                assert time.monotonic() < deadline, node.get_topic_names_and_types()
                rclpy.spin_once(node, timeout_sec=0.1)
            assert node.count_publishers(active) == 1
            assert node.count_publishers(inactive) == 0
            for topic, requested in zip(topics, (latched, reliable, reliable)):
                for offer in node.get_publishers_info_by_topic(topic):
                    assert_qos_compatible(offer.qos_profile, requested, topic)
                    assert offer.qos_profile.reliability == ReliabilityPolicy.RELIABLE
                    if topic == topics[0]:
                        assert offer.qos_profile.durability == DurabilityPolicy.TRANSIENT_LOCAL
            if args.mavros:
                mavros_inputs = (*topics[1:], inactive, range_topic,
                                 "/mavros/setpoint_attitude/attitude")
                while not all(node.count_subscribers(topic) for topic in mavros_inputs):
                    assert time.monotonic() < deadline, node.get_topic_names_and_types()
                    assert all(child.poll() is None for child in children), "ROS graph process exited"
                    rclpy.spin_once(node, timeout_sec=0.1)
                check_mavros_parameters(node)
                check_mavros_flow(node, peer, reliable)
                range_pub = node.create_publisher(Range, range_topic, qos_profile_sensor_data)
                try:
                    spin_until(node, range_pub.get_subscription_count, "Rangefinder endpoint did not match MAVROS")
                    check_publisher_qos(node, range_pub)
                    sample = Range()
                    sample.header.stamp = node.get_clock().now().to_msg()
                    sample.radiation_type = Range.INFRARED
                    sample.field_of_view = 0.471239
                    sample.min_range = 0.0
                    sample.max_range = 4.0
                    sample.range = 0.05
                    range_pub.publish(sample)
                    _, *fields = read_mavlink(peer, 132, "<IHHHBBBB", time.monotonic() + 5.0)
                    # Metres to cm, LASER, Pi sensor ID, PITCH_270, covariance in cm².
                    assert fields == [0, 400, 5, 0, 1, 25, 1], fields
                finally:
                    node.destroy_publisher(range_pub)
                with urlopen("http://127.0.0.1:8080/", timeout=5) as response:
                    assert response.status == 200
                for topic in topics[1:]:
                    publisher = node.get_publishers_info_by_topic(topic)[0]
                    for sub_info in node.get_subscriptions_info_by_topic(topic):
                        assert_qos_compatible(publisher.qos_profile, sub_info.qos_profile, topic)
            sub = node.create_subscription(Image, topics[0], image.append, latched)
            while not image:
                assert time.monotonic() < deadline, "No retained ArUco map image"
                rclpy.spin_once(node, timeout_sec=0.1)
            sample = image[0]
            assert sample.encoding == "bgr8", sample.encoding
            rows = np.frombuffer(sample.data, np.uint8).reshape(sample.height, sample.step)
            pixels = rows[:, : sample.width * 3].reshape(sample.height, sample.width, 3)
            assert pixels[0, 0].tolist() == [255, 255, 255] and pixels.min() == 0
            assert np.any(pixels[:, :, 0] != pixels[:, :, 2])
            dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)
            _, ids, _ = cv2.aruco.detectMarkers(pixels, dictionary)
            assert ids is not None and {1, 2, 3, 4}.issubset(set(ids.flatten()))
            node.destroy_subscription(sub)

            estimates = []
            estimate_sub = node.create_subscription(
                PoseWithCovarianceStamped if args.pose_cov else PoseStamped, active, estimates.append, reliable)
            estimate_input = node.create_publisher(PoseStamped, "/vpe_publisher/pose", reliable)
            deadline = time.monotonic() + 10
            while not estimate_input.get_subscription_count() or not estimate_sub.get_publisher_count():
                assert time.monotonic() < deadline, "Vision pose endpoints did not match"
                rclpy.spin_once(node, timeout_sec=0.1)
            sample = PoseStamped()
            sample.pose.position.x = 0.5
            sample.pose.orientation.w = 2.0
            for offset in (-1.0, 5.0):
                sample.header.stamp = (node.get_clock().now() + Duration(seconds=offset)).to_msg()
                estimate_input.publish(sample)
                quiet_until = time.monotonic() + 0.2
                while time.monotonic() < quiet_until:
                    rclpy.spin_once(node, timeout_sec=0.05)
                    assert not estimates, f"VPE accepted a stamp offset by {offset} s"
            if args.mavros:
                sample.header.stamp = node.get_clock().now().to_msg()
                estimate_input.publish(sample)
                spin_until(node, lambda: bool(estimates), "No vision pose received")
            else:
                state_pub = node.create_publisher(State, "/mavros/state", reliable)
                spin_until(node, lambda: state_pub.get_subscription_count() >= 2,
                           "VPE and offboard state endpoints did not match")
                check_force_init(node, estimates, estimate_input, state_pub, sample)
            output = estimates[0]
            assert output.header.stamp == sample.header.stamp
            pose = output.pose.pose if args.pose_cov else output.pose
            assert pose.position.x == 0.5 and pose.orientation.w == 1.0
            if args.pose_cov:
                covariance = np.asarray(output.pose.covariance).reshape(6, 6)
                np.testing.assert_array_equal(covariance, np.diag([0.005, 0.005, 0.01, 0.01, 0.01, 0.01]))
            if args.mavros:
                _, x, y, z, roll, pitch, yaw = read_mavlink(
                    peer, 102, "<Q6f", time.monotonic() + 5.0)
                np.testing.assert_allclose((x, y, z, roll, pitch, yaw),
                                           (0.0, 0.5, 0.0, 0.0, 0.0, np.pi / 2), atol=1e-6, rtol=0)

            # A repeated short position jump and a pure 180-degree yaw outlier must
            # leave the last accepted pose unchanged.
            for x, z, w in [(5.0, 0.0, 1.0)] * 4 + [(0.5, 1.0, 0.0)] * 4:
                sample.pose.position.x = x
                sample.pose.orientation.z = z
                sample.pose.orientation.w = w
                sample.header.stamp = node.get_clock().now().to_msg()
                estimate_input.publish(sample)
                quiet_until = time.monotonic() + 0.04
                while time.monotonic() < quiet_until:
                    rclpy.spin_once(node, timeout_sec=0.01)
                    assert len(estimates) == 1, "VPE accepted a jump without local confirmation"
            sample.pose.orientation.z = 0.0
            sample.pose.orientation.w = 1.0
            sample.header.stamp = node.get_clock().now().to_msg()
            estimate_input.publish(sample)
            deadline = time.monotonic() + 2.0
            while len(estimates) < 2:
                assert time.monotonic() < deadline, "VPE did not recover after the outliers"
                rclpy.spin_once(node, timeout_sec=0.1)
            assert estimates[-1].header.stamp == sample.header.stamp
            if not args.mavros:
                check_flow_frames(node, reliable)
                check_offboard_stop(node, state_pub, reliable)
                check_force_init_stops(node, state_pub, reliable)
                check_vpe_anchor(node, state_pub, reliable)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
