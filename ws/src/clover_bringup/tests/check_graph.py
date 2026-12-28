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
from clover_msgs.msg import MarkerArray
from clover_msgs.srv import GetTelemetry, Navigate, SetPosition
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, TransformStamped
from mavros_msgs.msg import OpticalFlowRad, State
from mavros_msgs.srv import CommandBool, SetMode
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.task import Future
from rclpy.time import Time
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.parameter import parameter_value_to_python
from rclpy.qos import (DurabilityPolicy, LivelinessPolicy, QoSCompatibility, QoSProfile, ReliabilityPolicy,
                       qos_check_compatible, qos_profile_sensor_data)
from rcl_interfaces.srv import GetParameters
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, Range
from std_srvs.srv import Trigger
from tf2_msgs.msg import TFMessage
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster


def stop_component(child):
    if child.poll() is not None:
        return
    try:
        if child.args[1] == "launch":  # launch forwards SIGINT to its own children.
            child.send_signal(signal.SIGINT)
        else:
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


def check_mavros_services(node):
    services = {
        "/mavros/set_mode": "mavros_msgs/srv/SetMode",
        "/mavros/cmd/arming": "mavros_msgs/srv/CommandBool",
        "/mavros/param/get_parameters": "rcl_interfaces/srv/GetParameters",
    }
    spin_until(node, lambda: services.keys() <= dict(node.get_service_names_and_types()).keys(),
               "Missing MAVROS mode, arming or parameter service")
    discovered = dict(node.get_service_names_and_types())
    for name, service_type in services.items():
        assert discovered[name] == [service_type], (name, discovered[name])
        for alias in (name.removeprefix("/mavros"), "/mavros" + name):
            assert alias not in discovered, f"Unexpected MAVROS service at {alias}"


def check_mavros_parameters(node):
    expected = {
        "mavros_node": {"gcs_url": "tcp-l://0.0.0.0:5760"},
        "time": {"timesync_mode": "MAVLINK", "timesync_rate": 10.0, "system_time_rate": 1.0,
                 "convergence_window": 100, "max_rtt_sample": 10},
        "imu": {"frame_id": "base_link", "angular_velocity_stdev": 0.00034906585039886593},
        "local_position": {"frame_id": "map", "tf.send": True, "tf.child_frame_id": "base_link"},
        "px4flow": {"frame_id": "px4flow", "ranger_min_range": 0.3, "ranger_max_range": 5.0},
        "setpoint_raw": {"thrust_scaling": 1.0},
    }
    for plugin, params in expected.items():
        client = node.create_client(GetParameters, f"/mavros/{plugin}/get_parameters")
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


def check_force_init(node, estimates, reliable):
    local = node.create_publisher(PoseStamped, "/mavros/local_position/pose", reliable)
    spin_until(node, lambda: len(estimates) >= 2, "No force-init poses before FCU connection")
    spin_for(node, 1.0)
    estimates.clear()
    spin_until(node, lambda: estimates, "Initialization expired before acquiring local position")
    assert all((m.pose.pose if hasattr(m.pose, "pose") else m.pose).orientation.w == 1 for m in estimates)
    pose = PoseStamped()
    pose.header.frame_id = "map"
    pose.pose.orientation.w = 1.0
    for _ in range(7):
        pose.header.stamp = node.get_clock().now().to_msg()
        local.publish(pose)
        spin_for(node, 0.1)
    estimates.clear()
    spin_for(node, 0.25)
    assert not estimates, "Force-init kept publishing after local pose acquisition"
    spin_until(node, lambda: bool(estimates), "Force-init did not restart after local pose was lost")
    node.destroy_publisher(local)


def check_vpe_anchor(node, reliable):
    estimates = []
    topic = "/flight_test/anchored_vision_pose"
    with ExitStack() as cleanup:
        child = subprocess.Popen([
            "ros2", "component", "standalone", "clover_core", "clover_core::VpePublisherNode",
            "-p", "offset_frame_id:=flight_test_aruco_map", "-p", "offset_timeout:=0.45",
            "-p", "frame_id:=test_board", "-p", "child_frame:=test_body",
            "-p", f"output_topic:={topic}",
        ], start_new_session=True)
        cleanup.callback(stop_component, child)
        sub = node.create_subscription(PoseStamped, topic, estimates.append, reliable)
        cleanup.callback(node.destroy_subscription, sub)
        vision = node.create_publisher(PoseStamped, "/vpe_publisher/pose", reliable)
        cleanup.callback(node.destroy_publisher, vision)
        tf = TransformBroadcaster(node)
        spin_until(node, lambda: sub.get_publisher_count() and vision.get_subscription_count() >= 2,
                   "VPE anchor endpoints did not match")
        spin_for(node, 0.4)
        start = node.get_clock().now()
        # Confirm both anchors. The intervening 1 m step in 0.2 s is exactly at the jump limit.
        observations = (
            (0.0, 1.0, None), (0.05, 1.0, None), (0.1, 1.0, 3.0),
            (0.3, 2.0, 4.0),
            (0.8, 3.0, None), (0.85, 3.0, None), (0.9, 3.0, 3.0),
        )
        for t, raw_x, expected in observations:
            stamp = (start + Duration(seconds=t)).to_msg()
            transforms = []
            for parent, child_id, x in (("map", "test_body", 3.0), ("test_body", "test_board", -raw_x)):
                transform = TransformStamped()
                transform.header.stamp = stamp
                transform.header.frame_id = parent
                transform.child_frame_id = child_id
                transform.transform.rotation.w = 1.0
                transform.transform.translation.x = x
                transforms.append(transform)
            tf.sendTransform(transforms)
            spin_for(node, 0.08)
            sample = PoseStamped()
            sample.header.stamp = stamp
            sample.pose.orientation.w = 1.0
            before = len(estimates)
            vision.publish(sample)
            if expected is None:
                spin_for(node, 0.08)
                assert len(estimates) == before, "Published before confirming the VPE anchor"
                continue
            spin_until(node, lambda: len(estimates) > before, "Missing stamped board observation")
            assert estimates[-1].header.stamp == stamp
            assert np.isclose(estimates[-1].pose.position.x, expected)


def check_camera(node, timestamp_offset):
    qos = qos_profile_sensor_data
    images = node.create_publisher(Image, "/main_camera/image_raw_original", qos)
    calibration = node.create_publisher(CameraInfo, "/main_camera/camera_info_original", qos)
    fast, infos, raw, jpeg = [], [], [], []
    hd = "/main_camera/image_raw_throttled"
    outputs = [node.create_subscription(Image, "/main_camera/image_raw", fast.append, qos),
               node.create_subscription(CameraInfo, "/main_camera/camera_info", infos.append, qos)]
    spin_until(node, lambda: all(p.get_subscription_count() for p in (images, calibration))
               and all(s.get_publisher_count() for s in outputs), "Splitter not connected")
    info = CameraInfo(width=960, height=720)
    info.header.frame_id = "main_camera_optical"
    info.k = [498., 0., 480., 0., 501., 360., 0., 0., 1.]
    info.p = [498., 0., 486., 0., 0., 501., 330., 0., 0., 0., 1., 0.]
    info.d = [0.1, 0., 0., 0., 0.]
    stamp = node.get_clock().now()

    def send(encoding="yuv422_yuy2", hd_frames=None):
        yuyv = encoding == "yuv422_yuy2"
        step = 960 * (2 if yuyv else 3) + 64
        rows = np.zeros((720, step), np.uint8)
        pattern = [82, 90, 82, 240] if yuyv else [255, 0, 0] if encoding == "rgb8" else [0, 0, 255]
        rows[:, :-64].reshape(720, -1, len(pattern))[:] = pattern
        msg = Image(width=960, height=720, encoding=encoding, step=step, data=rows.tobytes())
        # Best-effort transport can lose a frame even after discovery. A fresh
        # stamp on each pair also keeps retries outside the splitter's HD throttle.
        def publish():
            nonlocal stamp
            stamp += Duration(seconds=0.25)
            info.header.stamp = stamp.to_msg()
            msg.header = info.header
            images.publish(msg)
            calibration.publish(info)

        def matched():
            fast_stamp = (stamp + Duration(seconds=timestamp_offset)).to_msg()
            return (fast and infos and fast[-1].header.stamp == infos[-1].header.stamp == fast_stamp
                    and (hd_frames is None or hd_frames and hd_frames[-1].header.stamp == msg.header.stamp))

        publish()
        timer = node.create_timer(0.25, publish)
        try:
            spin_until(node, matched, f"No matched camera outputs for {encoding}")
        finally:
            node.destroy_timer(timer)
        assert (fast[-1].width, fast[-1].height, fast[-1].encoding) == (320, 240, "bgr8")
        assert min(fast[-1].data[2::3]) >= 250 and max(fast[-1].data[0::3]) < 5
        np.testing.assert_allclose(infos[-1].k, [166, 0, 160, 0, 167, 120, 0, 0, 1])
        np.testing.assert_allclose(infos[-1].p, [166, 0, 162, 0, 0, 167, 110, 0, 0, 0, 1, 0])
        assert infos[-1].d == info.d

    send()
    outputs.append(node.create_subscription(Image, hd, raw.append, qos))
    spin_until(node, outputs[-1].get_publisher_count, "No raw HD endpoint")
    spin_for(node, 0.1)
    assert not raw
    send(hd_frames=raw)
    assert (raw[-1].width, raw[-1].height, raw[-1].encoding) == (960, 720, "bgr8")
    assert min(raw[-1].data[2::3]) >= 250 and max(raw[-1].data[0::3]) < 5
    node.destroy_subscription(outputs.pop())
    outputs.append(node.create_subscription(CompressedImage, hd + "/compressed", jpeg.append, qos))
    spin_until(node, outputs[-1].get_publisher_count, "No compressed HD endpoint")
    spin_for(node, 0.1)
    send(hd_frames=jpeg)
    assert cv2.imdecode(np.frombuffer(jpeg[-1].data, np.uint8), 1).shape == (720, 960, 3)
    send("rgb8")
    send("bgr8")
    boards, detections = [], []
    outputs.append(node.create_subscription(PoseWithCovarianceStamped, "/aruco_map/pose", boards.append, qos))
    outputs.append(node.create_subscription(MarkerArray, "/aruco_detect/markers", detections.append, qos))
    spin_until(node, outputs[-2].get_publisher_count, "Map pose endpoint missing")
    spin_until(node, outputs[-1].get_publisher_count, "Detector endpoint missing")
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)
    marker = cv2.aruco.drawMarker(dictionary, 1, 288)
    scene = np.full((720, 960), 255, np.uint8)
    scene[216:504, 336:624] = marker
    scene[288:432, 72:216] = cv2.aruco.drawMarker(dictionary, 7, 144)
    msg = Image(width=960, height=720, encoding="bgr8", step=2880,
                data=cv2.cvtColor(scene, cv2.COLOR_GRAY2BGR).tobytes())
    for i in range(10):
        info.header.stamp = (stamp + Duration(seconds=2 + i * 0.1)).to_msg()
        msg.header = info.header
        images.publish(msg)
        calibration.publish(info)
        spin_for(node, 0.1)
        if boards and detections and detections[-1].markers:
            break
    assert boards and 0.5 < boards[-1].pose.pose.position.z < 0.65, boards
    markers = {m.id: m for m in detections[-1].markers}
    assert markers[1].pose.position.z == 0.0, "A marker subscriber enabled map-marker PnP"
    assert markers[7].pose.position.z > 0.0, "Missing pose for a marker outside the map"
    for sub in outputs:
        node.destroy_subscription(sub)
    node.destroy_publisher(images)
    node.destroy_publisher(calibration)


def check_flow_frames(node, reliable, estimate_input):
    flow = []
    frame_stamps = set()

    def on_flow(sample):
        # The preceding camera check can still have frames in flight.
        if Time.from_msg(sample.header.stamp).nanoseconds in frame_stamps:
            flow.append(sample)

    sub = node.create_subscription(OpticalFlowRad, "/mavros/px4flow/raw/send", on_flow, reliable)
    images = node.create_publisher(Image, "/main_camera/image_raw", qos_profile_sensor_data)
    calibration = node.create_publisher(CameraInfo, "/main_camera/camera_info", qos_profile_sensor_data)
    static_tf = StaticTransformBroadcaster(node)
    dynamic_tf = TransformBroadcaster(node)
    transform = TransformStamped()
    transform.header.frame_id = "base_link"
    transform.child_frame_id = "main_camera_optical"
    transform.transform.rotation.x = np.sqrt(0.5)
    transform.transform.rotation.y = -np.sqrt(0.5)
    transform.transform.rotation.w = 0.0
    static_tf.sendTransform(transform)

    inputs = (images, calibration)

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
    spin_for(node, 0.1)

    textured = np.random.default_rng(17).integers(0, 256, (160, 160), dtype=np.uint8)

    def frame(stamp, pixels):
        frame_stamps.add(stamp.nanoseconds)
        image = Image(width=160, height=160, encoding="mono8", step=160, data=pixels.tobytes())
        image.header.frame_id = transform.child_frame_id
        image.header.stamp = stamp.to_msg()
        info.header = image.header
        calibration.publish(info)
        images.publish(image)
        spin_for(node, 0.08)

    def frame_pair(first, second, interval, body_delta=None):
        start = node.get_clock().now() - Duration(seconds=0.075)
        if body_delta is not None:
            initial = TransformStamped()
            initial.header.frame_id = "map"
            initial.header.stamp = start.to_msg()
            initial.child_frame_id = "base_link"
            initial.transform.rotation.w = 1.0
            final = TransformStamped()
            final.header.frame_id = "map"
            final.header.stamp = (start + Duration(nanoseconds=interval)).to_msg()
            final.child_frame_id = "base_link"
            rotation = final.transform.rotation
            rotation.x, rotation.y, rotation.z = body_delta
            rotation.w = np.sqrt(1.0 - np.dot(body_delta, body_delta))
            dynamic_tf.sendTransform([initial, final])
            spin_for(node, 0.05)
        frame(start, first)
        frame(start + Duration(nanoseconds=interval), second)
        spin_for(node, 0.12)

    frame_pair(textured, textured, 115000000)
    assert not flow, "Compared frames more than 100 ms apart"
    frame_pair(textured, np.roll(textured, 2, axis=0), 66667890)
    assert flow and flow[-1].integration_time_us == 66667
    assert (flow[-1].integrated_xgyro, flow[-1].integrated_ygyro, flow[-1].integrated_zgyro) == (0., 0., 0.)
    np.testing.assert_allclose((flow[-1].integrated_x, flow[-1].integrated_y),
                               (0.0, -np.arctan2(2.0, 150.0)), atol=0.002, rtol=0)
    flow.clear()
    delta = np.array((0.006, -0.008, 0.0045))
    frame_pair(textured, textured, 70000000, delta)
    assert flow, "No flow with stamped TF"
    assert flow[-1].integration_time_us == 70000
    np.testing.assert_allclose(
        (flow[-1].integrated_xgyro, flow[-1].integrated_ygyro, flow[-1].integrated_zgyro),
        2.0 * delta, atol=1e-5, rtol=0)

    # A stale VPE observation must not suppress the next flow measurement.
    last = Time.from_msg(flow[-1].header.stamp)
    flow.clear()
    vision = PoseStamped()
    vision.header.stamp = (last - Duration(nanoseconds=440_000_000)).to_msg()
    vision.pose.position.x = 0.5
    estimate_input.publish(vision)
    spin_for(node, 0.1)
    frame(last + Duration(nanoseconds=30_000_000), textured)
    spin_until(node, lambda: flow, "Stale VPE suppressed optical flow")
    flow.clear()

    # Advance the camera timeline so a fresh pose tests the 500 ms suppression
    # boundary without a camera gap over 100 ms across the suppressed frame.
    vision_time = node.get_clock().now() + Duration(seconds=0.1)
    last = vision_time + Duration(nanoseconds=440_000_000)
    frame(last, textured)
    vision.header.stamp = vision_time.to_msg()
    estimate_input.publish(vision)
    spin_for(node, 0.1)
    frame(last + Duration(nanoseconds=30_000_000), textured)  # 470 ms, suppressed.
    frame(last + Duration(nanoseconds=60_000_000), textured)  # 500 ms, new baseline.
    frame(last + Duration(nanoseconds=90_000_000), textured)
    spin_until(node, lambda: flow, "Flow did not resume after VPE timed out")
    assert len(flow) == 1 and flow[0].integration_time_us == 30000
    assert flow[0].header.stamp == (last + Duration(nanoseconds=90_000_000)).to_msg()
    for pub in inputs:
        node.destroy_publisher(pub)
    node.destroy_subscription(sub)


def check_offboard(node, state_pub, reliable, latched):
    received, modes, arms = [], [], []
    sub = node.create_subscription(PoseStamped, "/mavros/setpoint_position/local", received.append, reliable)
    clock = node.create_publisher(Clock, "/clock", qos_profile_sensor_data)
    local = node.create_publisher(PoseStamped, "/mavros/local_position/pose", qos_profile_sensor_data)
    state = State(connected=True, armed=False, mode="POSCTL")
    pose = PoseStamped()
    pose.header.frame_id = "map"
    pose.pose.orientation.w = 1.0
    pose.pose.position.x = 2.0
    ack = Future()

    def heartbeat():
        state_pub.publish(state)
        local.publish(pose)

    def set_mode(request, response):
        modes.append(request.custom_mode)
        # MAVROS can send the request before PX4 accepts OFFBOARD.
        if len(modes) > 1:
            state.mode = request.custom_mode
        heartbeat()
        response.mode_sent = True
        return response

    async def arm(request, response):
        arms.append(request.value)
        await ack
        state.armed = True
        heartbeat()
        response.success = True
        return response

    node.create_service(SetMode, "/mavros/set_mode", set_mode)
    node.create_service(CommandBool, "/mavros/cmd/arming", arm, callback_group=ReentrantCallbackGroup())
    navigate = node.create_client(Navigate, "/navigate")
    telemetry = node.create_client(GetTelemetry, "/get_telemetry")
    release = node.create_client(Trigger, "/simple_offboard/release")
    for client in (navigate, telemetry, release):
        assert client.wait_for_service(timeout_sec=5.0)
    spin_until(node, lambda: clock.get_subscription_count() and sub.get_publisher_count(),
               "No clock or setpoint endpoint")

    epoch = node.get_clock().now().seconds_nanoseconds()[0] + 1

    def publish_clock(seconds):
        message = Clock()
        message.clock.sec = epoch + seconds
        clock.publish(message)
        state.header.stamp = pose.header.stamp = message.clock

    for _ in range(5):
        publish_clock(1000)
        heartbeat()
        spin_for(node, 0.1)
    future = navigate.call_async(Navigate.Request(frame_id="body", x=np.nan, y=np.nan, z=1.0,
                                                 yaw=np.nan, speed=0.5, auto_arm=True))
    spin_until(node, lambda: arms or future.done(), "No arming request")
    assert arms == [True] and modes == ["OFFBOARD"] * 2, (arms, modes, future.result() if future.done() else None)
    query = telemetry.call_async(GetTelemetry.Request(frame_id="base_link"))
    spin_until(node, query.done, "Telemetry stalled during arming", timeout=1.0)
    assert query.result().mode == "OFFBOARD" and not query.result().armed
    spin_for(node, 2.1)
    assert not future.done() and len(received) > 30, "Setpoint stream stopped during delayed ACK"
    assert all(msg.pose.position.x == 2.0 and msg.pose.position.z == 0.0 for msg in received)
    ack.set_result(True)
    spin_until(node, future.done, "No navigate response")
    assert future.result().success, future.result().message
    publish_clock(1001)
    heartbeat()
    spin_until(node, lambda: abs(received[-1].pose.position.z - 0.5) < 0.001, "Wrong navigation speed")

    state.mode = "POSCTL"
    heartbeat()
    spin_for(node, 0.1)
    count = len(received)
    spin_for(node, 0.2)
    assert len(received) == count, "auto_release did not stop setpoints on OFFBOARD exit"
    state.mode = "OFFBOARD"

    targets = []

    def receive_tf(message):
        targets.extend(t for t in message.transforms if t.child_frame_id == "navigate_target")

    target_sub = node.create_subscription(TFMessage, "/tf_static", receive_tf, latched)
    position_client = node.create_client(SetPosition, "/set_position")
    assert position_client.wait_for_service(timeout_sec=5.0)
    for stamp, x in ((1020, 1.0), (1020, 2.0), (1015, 3.0)):
        publish_clock(stamp)
        spin_for(node, 0.1)
        heartbeat()
        spin_for(node, 0.1)
        request = SetPosition.Request(x=x, y=0.0, z=1.0, yaw=0.0, frame_id="map")
        future = position_client.call_async(request)
        spin_until(node, future.done, "set_position did not respond")
        assert future.result().success, future.result().message
        spin_until(node, lambda: any(
            target.header.stamp.sec == epoch + stamp and target.transform.translation.x == x
            for target in targets), f"Goal x={x} was lost at ROS time {stamp}")
    future = release.call_async(Trigger.Request())
    spin_until(node, future.done, "No release response")
    assert future.result().success
    spin_for(node, 0.1)
    count = len(received)
    spin_for(node, 0.2)
    assert len(received) == count
    node.destroy_publisher(local)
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
    defaults = yaml.safe_load((share / "config/clover.yaml").read_text(encoding="utf-8"))
    assert defaults["vpe_publisher"]["force_init"] is False
    assert defaults["vpe_publisher"]["max_latency"] == 0.105
    assert defaults["camera_splitter"]["timestamp_offset"] == 0.016
    assert defaults["aruco_map"]["max_reprojection_error"] == 5.0
    assert defaults["aruco_detect"]["estimate_map_marker_poses"] is False
    assert defaults["aruco_detect"]["cv_threads"] == 2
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
         "-p", "disable_on_vpe:=true"],
        ["clover_core", "clover_core::VpePublisherNode",
         "-p", f"output_topic:={vision_pose}", "-p", f"output_cov_topic:={vision_cov}"],
    ]
    if not args.mavros:
        components[-1].extend(["-p", "force_init:=true", "-p", "force_init_duration:=0.3",
                               "-p", "force_init_timeout:=0.8",
                               "-p", f"max_latency:={defaults['vpe_publisher']['max_latency']}"])
        components.insert(0, ["aruco_pose", "aruco_pose::ArucoDetectNode", "-p", "use_map_markers:=true",
                              "-p", f"cornerRefinementWinSize:={defaults['aruco_detect']['cornerRefinementWinSize']}",
                              "-p", f"cornerRefinementMaxIterations:={defaults['aruco_detect']['cornerRefinementMaxIterations']}",
                              "-e", "use_intra_process_comms:=true"])
        components.insert(0, ["clover_core", "clover_core::CameraSplitterNode",
                              "-p", f"timestamp_offset:={defaults['camera_splitter']['timestamp_offset']}",
                              "-e", "use_intra_process_comms:=true"])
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
                mavros = defaults["mavros"]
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
                mavros_outputs = ("/mavros/state", "/mavros/local_position/pose")
                while not (all(node.count_subscribers(topic) for topic in mavros_inputs)
                           and all(node.count_publishers(topic) for topic in mavros_outputs)):
                    assert time.monotonic() < deadline, node.get_topic_names_and_types()
                    assert all(child.poll() is None for child in children), "ROS graph process exited"
                    rclpy.spin_once(node, timeout_sec=0.1)
                check_mavros_services(node)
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
            assert sample.encoding == "rgb8", sample.encoding
            rows = np.frombuffer(sample.data, np.uint8).reshape(sample.height, sample.step)
            pixels = rows[:, : sample.width * 3].reshape(sample.height, sample.width, 3)
            assert pixels[0, 0].tolist() == [255, 255, 255] and pixels.min() == 0
            assert np.any(pixels[:, :, 0] != pixels[:, :, 2])
            dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)
            _, ids, _ = cv2.aruco.detectMarkers(pixels, dictionary)
            assert ids is not None and {2, 3, 4}.issubset(set(ids.flatten()))  # Axes cross marker 1.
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
            sample.pose.orientation.w = 1.0
            if not args.mavros:
                state_pub = node.create_publisher(State, "/mavros/state", reliable)
                spin_until(node, state_pub.get_subscription_count, "Offboard state endpoint missing")
                check_force_init(node, estimates, reliable)
            sample.header.stamp = node.get_clock().now().to_msg()
            estimate_input.publish(sample)
            spin_until(node, lambda: estimates and estimates[-1].header.stamp == sample.header.stamp,
                       "No vision pose received")
            output = estimates[-1]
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

            if not args.mavros:
                check_camera(node, defaults["camera_splitter"]["timestamp_offset"])
                check_flow_frames(node, reliable, estimate_input)
                check_offboard(node, state_pub, reliable, latched)
                check_vpe_anchor(node, reliable)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
