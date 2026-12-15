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
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, TransformStamped, TwistStamped, Vector3Stamped
from mavros_msgs.msg import AttitudeTarget, OpticalFlowRad, PositionTarget, State
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.time import Time
from rclpy.parameter import parameter_value_to_python
from rclpy.qos import (DurabilityPolicy, LivelinessPolicy, QoSCompatibility, QoSProfile, ReliabilityPolicy,
                       qos_check_compatible, qos_profile_sensor_data)
from rcl_interfaces.srv import GetParameters
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image, Range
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


def check_mavros_parameters(node, fcu_url, gcs_url):
    expected = {
        "/mavros_node": {"fcu_url": fcu_url, "gcs_url": gcs_url},
        "time": {"timesync_mode": "MAVLINK", "timesync_rate": 10.0, "system_time_rate": 1.0,
                 "convergence_window": 500, "max_rtt_sample": 10},
        "imu": {"frame_id": "base_link", "angular_velocity_stdev": 0.00034906585039886593},
        "local_position": {"frame_id": "map", "tf.send": True, "tf.child_frame_id": "base_link"},
        "px4flow": {"frame_id": "px4flow", "ranger_min_range": 0.3, "ranger_max_range": 5.0},
        "setpoint_raw": {"thrust_scaling": 1.0},
        "setpoint_position": {"mav_frame": "LOCAL_NED"},
        "setpoint_velocity": {"mav_frame": "LOCAL_NED"},
        "setpoint_attitude": {"use_quaternion": True, "reverse_thrust": False},
        "vision_pose": {"tf/listen": False},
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


def check_mavros_setpoints(node, peer, reliable):
    """Capture MAVROS output on the test process's private loopback UDP socket."""
    with ExitStack() as cleanup:
        def publisher(message_type, suffix):
            topic = "/mavros/setpoint_raw/" + suffix
            pub = node.create_publisher(message_type, topic, reliable)
            cleanup.callback(node.destroy_publisher, pub)
            spin_until(node, lambda: pub.get_subscription_count() and
                       node.get_subscriptions_info_by_topic(topic), f"No MAVROS input on {topic}")
            endpoints = node.get_subscriptions_info_by_topic(topic)
            assert [(e.node_namespace, e.node_name) for e in endpoints] == [("/mavros", "setpoint_raw")]
            return pub

        local = publisher(PositionTarget, "local")
        attitude = publisher(AttitudeTarget, "attitude")
        # The MAVLink frame enum is NED. The ROS values remain ENU until MAVROS.
        mask = PositionTarget.IGNORE_AFX | PositionTarget.IGNORE_AFY | PositionTarget.IGNORE_AFZ
        target = PositionTarget(coordinate_frame=PositionTarget.FRAME_LOCAL_NED, type_mask=mask,
                                yaw=0.25, yaw_rate=0.125)
        target.header.frame_id = "map"
        target.header.stamp = node.get_clock().now().to_msg()
        target.position.x, target.position.y, target.position.z = 1.0, 2.0, 3.0
        target.velocity.x, target.velocity.y, target.velocity.z = 0.25, 0.5, 0.75
        local.publish(target)
        packet = read_mavlink(peer, 84, "<I11fHBBB", time.monotonic() + 5.0)
        np.testing.assert_allclose(packet[1:12], (2, 1, -3, 0.5, 0.25, -0.75, 0, 0, 0,
                                                  np.pi / 2 - 0.25, -0.125), atol=1e-6, rtol=0)
        assert packet[12] == mask and packet[-1] == PositionTarget.FRAME_LOCAL_NED

        # Clover supplies FLU body rates. The plugin maps them to FRD once.
        rates = AttitudeTarget(type_mask=AttitudeTarget.IGNORE_ATTITUDE, thrust=0.375)
        rates.header.frame_id = "base_link"
        rates.header.stamp = node.get_clock().now().to_msg()
        rates.orientation.w = 1.0
        rates.body_rate.x, rates.body_rate.y, rates.body_rate.z = 0.125, 0.25, 0.5
        attitude.publish(rates)
        packet = read_mavlink(peer, 82, "<I8fBBB", time.monotonic() + 5.0)
        np.testing.assert_allclose(packet[5:9], (0.125, -0.25, -0.5, 0.375), atol=1e-6, rtol=0)
        assert packet[-1] == AttitudeTarget.IGNORE_ATTITUDE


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
    pose_input.publish(pose)
    spin_until(node, lambda: estimates[-1].header.stamp == pose.header.stamp,
               "VPE lost the first real frame after bootstrap")
    real = estimates[-1]
    assert real.header.stamp == pose.header.stamp
    count = len(estimates)
    spin_for(node, 0.25)
    assert len(estimates) == count, "Bootstrap continued after a real pose"
    estimates[:] = [real]


def check_force_init_stops(node, state_pub, reliable):
    topic = "/flight_test/bootstrap"
    seen = []
    state_subscribers = state_pub.get_subscription_count()
    with ExitStack() as cleanup:
        child = subprocess.Popen([
            "ros2", "component", "standalone", "clover_core", "clover_core::VpePublisherNode",
            "-p", "publish_zero:=true", "-p", "force_init_timeout:=1.0",
            "-p", "force_init_duration:=0.2", "-p", f"output_topic:={topic}",
        ], start_new_session=True)
        cleanup.callback(stop_component, child)
        sub = node.create_subscription(PoseStamped, topic, seen.append, reliable)
        cleanup.callback(node.destroy_subscription, sub)
        local = node.create_publisher(PoseStamped, "/mavros/local_position/pose", qos_profile_sensor_data)
        cleanup.callback(node.destroy_publisher, local)
        spin_until(node, lambda: state_pub.get_subscription_count() > state_subscribers
                   and sub.get_publisher_count() and local.get_subscription_count(),
                   "Bootstrap test endpoints did not match")

        def heartbeat(armed):
            state = State(connected=True, armed=armed)
            state.header.stamp = node.get_clock().now().to_msg()
            state_pub.publish(state)

        heartbeat(False)
        spin_until(node, lambda: bool(seen), "Bootstrap did not start")
        pose = PoseStamped()
        pose.header.frame_id = "map"
        pose.header.stamp = node.get_clock().now().to_msg()
        pose.pose.orientation.w = 1.0
        local.publish(pose)
        spin_for(node, 0.45)
        count = len(seen)
        spin_for(node, 0.25)
        assert len(seen) == count, "Bootstrap ignored the local-position duration"
        spin_until(node, lambda: len(seen) > count, "Bootstrap did not resume after local pose loss")
        heartbeat(True)
        spin_for(node, 0.15)
        count = len(seen)
        spin_for(node, 0.25)
        assert len(seen) == count, "Synthetic VPE poses were published while armed"


def check_vpe_anchor(node, state_pub, reliable):
    estimates = []
    topic = "/flight_test/anchored_vision_pose"
    with ExitStack() as cleanup:
        child = subprocess.Popen([
            "ros2", "component", "standalone", "clover_core", "clover_core::VpePublisherNode",
            "-p", "local_frame:=test_local", "-p", "child_frame:=test_base",
            "-p", "frame_id:=test_detected", "-p", "offset_frame_id:=test_aruco_map",
            "-p", f"output_topic:={topic}",
        ], start_new_session=True)
        cleanup.callback(stop_component, child)
        sub = node.create_subscription(PoseStamped, topic, estimates.append, reliable)
        cleanup.callback(node.destroy_subscription, sub)
        vision = node.create_publisher(PoseWithCovarianceStamped, "/vpe_publisher/pose_cov", reliable)
        cleanup.callback(node.destroy_publisher, vision)
        tf = TransformBroadcaster(node)
        spin_until(node, lambda: sub.get_publisher_count() and vision.get_subscription_count() >= 2,
                   "VPE anchor test endpoints did not match")
        spin_for(node, 0.2)
        start = node.get_clock().now()

        def observe(seconds, local_x, raw_x, expected_x):
            stamp = (start + Duration(seconds=seconds)).to_msg()
            transforms = []
            if local_x is not None:
                anchor = TransformStamped()
                anchor.header.frame_id = "test_local"
                anchor.child_frame_id = "test_base"
                anchor.header.stamp = stamp
                anchor.transform.translation.x = local_x
                anchor.transform.rotation.w = 1.0
                transforms.append(anchor)
            board = TransformStamped()
            board.header.frame_id = "test_base"
            board.child_frame_id = "test_detected"
            board.header.stamp = stamp
            board.transform.translation.x = -raw_x
            board.transform.rotation.w = 1.0
            tf.sendTransform([*transforms, board])
            spin_for(node, 0.06)
            trigger = PoseWithCovarianceStamped()
            trigger.header.frame_id = "test_camera"
            trigger.header.stamp = stamp
            trigger.pose.pose.position.x = 100.0  # Payload must be ignored in TF mode.
            trigger.pose.pose.orientation.w = 1.0
            count = len(estimates)
            vision.publish(trigger)
            if expected_x is None:
                spin_for(node, 0.15)
                assert len(estimates) == count, "VPE used an expired offset or a stale anchor"
                return
            spin_until(node, lambda: len(estimates) > count, "No VPE for a stamped transform")
            result = estimates[-1]
            assert result.header.stamp == stamp and result.header.frame_id == "test_local"
            np.testing.assert_allclose(result.pose.position.x, expected_x, atol=1e-6, rtol=0)

        observe(0.0, None, 1.0, None)
        observe(0.1, 4.0, 1.0, 4.0)
        # A heartbeat change must not re-anchor measured vision.
        state_pub.publish(State(connected=False))
        observe(0.2, 8.0, 1.5, 4.5)
        observe(3.2, 9.0, 2.0, 5.0)  # Timeout is strictly greater than 3 s.
        observe(6.3, None, 2.5, None)
        observe(6.4, 10.0, 2.5, 10.0)


def check_flow_frames(node, reliable):
    flow, shifts, velocities, aliases, overlays = [], [], [], [], []
    with ExitStack() as cleanup:
        subscriptions = []
        for message_type, topic, received, qos in (
            (OpticalFlowRad, "/mavros/px4flow/raw/send", flow, reliable),
            (Vector3Stamped, "/optical_flow/shift", shifts, qos_profile_sensor_data),
            (TwistStamped, "/optical_flow/angular_velocity", velocities, qos_profile_sensor_data),
            (TwistStamped, "/optical_flow/velocity", aliases, qos_profile_sensor_data),
            (Image, "/optical_flow/debug", overlays, qos_profile_sensor_data),
        ):
            sub = node.create_subscription(message_type, topic, received.append, qos)
            subscriptions.append(sub)
            cleanup.callback(node.destroy_subscription, sub)
        images = node.create_publisher(Image, "/main_camera/image_raw", qos_profile_sensor_data)
        calibration = node.create_publisher(CameraInfo, "/main_camera/camera_info", qos_profile_sensor_data)
        vision = node.create_publisher(PoseStamped, "/mavros/vision_pose/pose", reliable)
        static_tf = StaticTransformBroadcaster(node)
        dynamic_tf = TransformBroadcaster(node)
        transform = TransformStamped()
        transform.header.frame_id = "base_link"
        transform.child_frame_id = "main_camera_optical"
        transform.transform.rotation.x = np.sqrt(0.5)
        transform.transform.rotation.y = -np.sqrt(0.5)
        transform.transform.rotation.w = 0.0  # Jazzy defaults to the identity quaternion.
        static_tf.sendTransform(transform)

        for pub in (images, calibration, vision):
            cleanup.callback(node.destroy_publisher, pub)
            spin_until(node, lambda: pub.get_subscription_count() and any(
                endpoint.node_name == "optical_flow"
                for endpoint in node.get_subscriptions_info_by_topic(pub.topic_name)
            ), f"Optical flow did not match {pub.topic_name}")
            check_publisher_qos(node, pub)
        spin_until(node, lambda: all(sub.get_publisher_count() for sub in subscriptions),
                   "Optical Flow publishers did not match")

        info = CameraInfo(width=160, height=160)
        info.k = [150., 0., 80., 0., 155., 80., 0., 0., 1.]
        textured = np.random.default_rng(17).integers(0, 256, (160, 160), dtype=np.uint8)
        shifted = np.roll(textured, shift=(3, 5), axis=(0, 1))
        start = node.get_clock().now() + Duration(seconds=1.0)

        def frame(offset_us, pixels):
            image = Image(width=160, height=160, encoding="mono8", step=160, data=pixels.tobytes())
            image.header.frame_id = transform.child_frame_id
            image.header.stamp = (start + Duration(nanoseconds=offset_us * 1000)).to_msg()
            info.header = image.header
            calibration.publish(info)
            images.publish(image)
            spin_for(node, 0.06)
            return image.header.stamp

        def wait_for_pair(count):
            spin_until(node, lambda: min(map(len, (flow, shifts, velocities, aliases, overlays))) >= count,
                       "Incomplete optical flow output for a valid pair")
            assert len(flow) == count

        # The reference suppresses flow for 100 ms after every VPE, including force-init.
        zero = PoseStamped()
        zero.header.stamp = start.to_msg()
        zero.pose.orientation.w = 1.0
        vision.publish(zero)
        spin_for(node, 0.08)
        frame(10_000, textured)
        frame(60_000, shifted)
        frame(100_000, textured)
        assert not flow, "Flow was not suppressed for a recent VPE"
        stamp = frame(133_307, shifted)
        wait_for_pair(1)
        sample = flow[-1]
        assert sample.header.stamp == stamp and sample.integration_time_us == 33307
        assert (sample.distance, sample.time_delta_distance_us, sample.temperature) == (-1.0, 0, 0)
        assert np.isnan([sample.integrated_xgyro, sample.integrated_ygyro, sample.integrated_zgyro]).all()
        before = textured[16:-16, 16:-16].astype(np.float32)
        after = shifted[16:-16, 16:-16].astype(np.float32)
        shift, response = cv2.phaseCorrelate(before, after, cv2.createHanningWindow((128, 128), cv2.CV_32F))
        np.testing.assert_allclose((shifts[-1].vector.x, shifts[-1].vector.y), shift, atol=1e-4)
        assert sample.quality == int(response * 255) % 256
        expected = np.array([np.arctan2(shift[0], 150.), -np.arctan2(shift[1], 155.)])
        np.testing.assert_allclose((sample.integrated_x, sample.integrated_y), expected, atol=1e-6)
        velocity = velocities[-1].twist.angular
        np.testing.assert_allclose((velocity.x, velocity.y), expected / 0.033307, atol=1e-5)
        assert aliases[-1] == velocities[-1]
        assert overlays[-1].header.stamp == stamp and overlays[-1].encoding == "mono8"
        assert (overlays[-1].width, overlays[-1].height) == (128, 128)

        delta = np.array((0.006, -0.008, 0.0045))
        initial = TransformStamped()
        initial.header.frame_id = "map"
        initial.child_frame_id = "base_link"
        initial.header.stamp = (start + Duration(nanoseconds=400_000_000)).to_msg()
        initial.transform.rotation.w = 1.0
        final = TransformStamped()
        final.header.frame_id = "map"
        final.child_frame_id = "base_link"
        final.header.stamp = (start + Duration(nanoseconds=470_000_000)).to_msg()
        rotation = final.transform.rotation
        rotation.x, rotation.y, rotation.z = delta
        rotation.w = np.sqrt(1.0 - np.dot(delta, delta))
        dynamic_tf.sendTransform([initial, final])
        spin_for(node, 0.08)
        frame(400_000, textured)
        assert len(flow) == 1, "Flow crossed an image gap exceeding 100 ms"
        frame(470_000, textured)
        wait_for_pair(2)
        assert flow[-1].integration_time_us == 70000
        np.testing.assert_allclose(
            (flow[-1].integrated_xgyro, flow[-1].integrated_ygyro, flow[-1].integrated_zgyro),
            2.0 * delta, atol=1e-5, rtol=0)


def check_camera_splitter(node):
    fast, infos, hd = [], [], []
    base = "/flight_test/splitter"
    with ExitStack() as cleanup:
        child = subprocess.Popen([
            "ros2", "component", "standalone", "clover_core", "clover_core::CameraSplitterNode",
            "-p", f"input_image_topic:={base}/input", "-p", f"input_camera_info_topic:={base}/info",
            "-p", f"output_image_topic:={base}/fast", "-p", f"output_camera_info_topic:={base}/scaled",
            "-p", f"throttled_image_topic:={base}/hd", "-p", "output_fps:=40.0",
        ], start_new_session=True)
        cleanup.callback(stop_component, child)
        images = node.create_publisher(Image, f"{base}/input", qos_profile_sensor_data)
        calibration = node.create_publisher(CameraInfo, f"{base}/info", qos_profile_sensor_data)
        for pub in (images, calibration):
            cleanup.callback(node.destroy_publisher, pub)
            spin_until(node, pub.get_subscription_count, "Camera splitter subscriber not found")
        for kind, suffix, target in ((Image, "fast", fast), (CameraInfo, "scaled", infos), (Image, "hd", hd)):
            sub = node.create_subscription(kind, f"{base}/{suffix}", target.append, qos_profile_sensor_data)
            cleanup.callback(node.destroy_subscription, sub)
            spin_until(node, sub.get_publisher_count, "Camera splitter publisher not found")
        info = CameraInfo(width=640, height=480, distortion_model="plumb_bob")
        info.k = [330., 0., 320., 0., 334., 240., 0., 0., 1.]
        info.p = [330., 0., 324., 0., 0., 334., 220., 0., 0., 0., 1., 0.]
        info.d = [0.2, -0.1, 0., 0., 0., 0.5, 0., 0.]
        image = Image(width=640, height=480, encoding="mono8", step=640, data=bytes(640 * 480))
        image.header.frame_id = "splitter_camera"
        start = node.get_clock().now()
        spin_for(node, 0.15)
        for index in range(9):
            image.header.stamp = (start + Duration(nanoseconds=index * 25_000_000)).to_msg()
            info.header = image.header
            if index % 2:
                images.publish(image)
                spin_for(node, 0.03)
                assert len(fast) == len(infos) == index, "Splitter reused a stale calibration"
                calibration.publish(info)
            else:
                calibration.publish(info)
                spin_for(node, 0.01)
                images.publish(image)
            spin_until(node, lambda: len(fast) == len(infos) == index + 1,
                       "Frame lost to callback-time throttling")
            assert fast[-1].header == infos[-1].header == image.header
            assert (fast[-1].width, fast[-1].height) == (320, 240)
            np.testing.assert_array_equal(infos[-1].k, [165., 0., 160., 0., 167., 120., 0., 0., 1.])
            np.testing.assert_array_equal(infos[-1].p, [165., 0., 162., 0., 0., 167., 110., 0., 0., 0., 1., 0.])
            assert infos[-1].d == info.d
        spin_until(node, lambda: len(hd) == 2, "Throttled stream did not preserve the 5 Hz cadence")
        assert hd[0].header == fast[0].header and hd[1].header == fast[-1].header
        assert (hd[-1].width, hd[-1].height) == (640, 480)


def check_offboard_stop(node, state_pub, reliable):
    from clover_msgs.msg import NavTarget, State as OffboardState
    from clover_msgs.srv import (GetTelemetry, Navigate, NavigateGlobal, SetAltitude,
                                 SetAttitude, SetRates, SetYaw, SetYawRate)
    from mavros_msgs.msg import Thrust
    from sensor_msgs.msg import NavSatFix
    from std_srvs.srv import Trigger

    received = []
    sub = node.create_subscription(PositionTarget, "/mavros/setpoint_raw/local", received.append, reliable)
    clock = node.create_publisher(Clock, "/clock", qos_profile_sensor_data)
    client = node.create_client(SetVelocity, "/set_velocity")
    assert client.wait_for_service(timeout_sec=5.0)
    spin_until(node, lambda: clock.get_subscription_count() and any(
        endpoint.node_name == "simple_offboard" for endpoint in node.get_subscriptions_info_by_topic("/clock")
    ), "Offboard ROS clock endpoint did not match")

    def publish_clock(seconds):
        message = Clock()
        message.clock.sec = seconds
        clock.publish(message)

    publish_clock(1000)
    spin_for(node, 0.1)
    for now, terminal_mode in ((1000, "POSCTL"), (1010, None)):
        state = State(connected=True, armed=True, mode="OFFBOARD")
        state.header.stamp.sec = now
        state_pub.publish(state)
        spin_for(node, 0.1)
        request = SetVelocity.Request(vx=0.25, vy=0.0, vz=0.0, yaw=0.0, frame_id="map")
        future = client.call_async(request)
        spin_until(node, future.done, "set_velocity did not respond")
        assert future.result().success, future.result().message
        spin_until(node, lambda: bool(received), "No OFFBOARD setpoint")
        raw = received[-1]
        assert raw.coordinate_frame == PositionTarget.FRAME_LOCAL_NED
        assert raw.type_mask == (PositionTarget.IGNORE_PX | PositionTarget.IGNORE_PY |
                                 PositionTarget.IGNORE_PZ | PositionTarget.IGNORE_AFX |
                                 PositionTarget.IGNORE_AFY | PositionTarget.IGNORE_AFZ |
                                 PositionTarget.IGNORE_YAW_RATE)
        assert (raw.velocity.x, raw.velocity.y, raw.velocity.z) == (0.25, 0.0, 0.0)
        if terminal_mode:
            publish_clock(1010)
            spin_until(node, lambda: received[-1].header.stamp.sec == 1010,
                       "A ROS clock jump stopped setpoints despite a fresh FCU heartbeat")
            state.mode = terminal_mode
            state.header.stamp.sec = 1010
            state_pub.publish(state)
        spin_for(node, 0.7)
        count = len(received)
        spin_for(node, 0.2)
        assert len(received) == count, "Setpoints continued after pilot takeover or heartbeat loss"
        received.clear()

    state.header.stamp.sec = 1009
    state_pub.publish(state)
    spin_for(node, 0.1)
    future = client.call_async(request)
    spin_until(node, future.done, "Stale-state request did not return")
    assert not future.result().success and future.result().message.startswith("State timeout")
    node.destroy_client(client)

    targets = []

    def receive_tf(message):
        targets.extend(t for t in message.transforms if t.child_frame_id == "navigate_target")

    latched = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    target_sub = node.create_subscription(TFMessage, "/tf_static", receive_tf, latched)
    position_client = node.create_client(SetPosition, "/set_position")
    assert position_client.wait_for_service(timeout_sec=5.0)
    for stamp, x in ((1020, 1.0), (1020, 2.0), (1015, 3.0)):
        publish_clock(stamp)
        spin_for(node, 0.1)
        state.header.stamp.sec = stamp
        state_pub.publish(state)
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

    # Mirror v0.24's service tests with a simulated FCU and clock. No arming
    # or mode-switch service is used in this graph.
    with ExitStack() as cleanup:
        def watch(msg_type, topic, qos=reliable):
            messages = []
            subscription = node.create_subscription(msg_type, topic, messages.append, qos)
            cleanup.callback(node.destroy_subscription, subscription)
            spin_until(node, subscription.get_publisher_count, f"No publisher on {topic}")
            return messages

        def sensor(msg_type, topic):
            pub = node.create_publisher(msg_type, topic, qos_profile_sensor_data)
            cleanup.callback(node.destroy_publisher, pub)
            spin_until(node, lambda: pub.get_subscription_count() and any(
                endpoint.node_name == "simple_offboard" for endpoint in node.get_subscriptions_info_by_topic(topic)
            ), f"No offboard subscriber on {topic}")
            return pub

        def call(service_type, topic, *, success=True, **kwargs):
            service = node.create_client(service_type, topic)
            try:
                assert service.wait_for_service(timeout_sec=5.0), topic
                result = service.call_async(service_type.Request(**kwargs))
                spin_until(node, result.done, f"{topic} timed out")
                response = result.result()
                if hasattr(response, "success"):
                    assert response.success == success, (topic, response.message)
                spin_for(node, 0.05)
                return response
            finally:
                node.destroy_client(service)

        goals = watch(NavTarget, "/simple_offboard/target", latched)
        modes = watch(OffboardState, "/simple_offboard/state", latched)
        poses = watch(PoseStamped, "/mavros/setpoint_position/local")
        attitudes = watch(PoseStamped, "/mavros/setpoint_attitude/attitude")
        thrusts = watch(Thrust, "/mavros/setpoint_attitude/thrust")
        rates = watch(AttitudeTarget, "/mavros/setpoint_raw/attitude")
        transforms = watch(TFMessage, "/tf_static", latched)
        local = sensor(PoseStamped, "/mavros/local_position/pose")
        velocity = sensor(TwistStamped, "/mavros/local_position/velocity_body")
        ranges = sensor(Range, "/rangefinder/range")
        gps = sensor(NavSatFix, "/mavros/global_position/global")
        publish_clock(1040)
        state.header.stamp.sec = 1040
        state_pub.publish(state)
        heartbeat = node.create_timer(0.1, lambda: state_pub.publish(state))
        cleanup.callback(node.destroy_timer, heartbeat)
        spin_for(node, 0.1)
        pose = PoseStamped()
        pose.header.frame_id = "map"
        pose.header.stamp.sec = 1040
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = 1.0, 2.0, 3.0
        pose.pose.orientation.z = pose.pose.orientation.w = 0.5**0.5
        local.publish(pose)
        spin_for(node, 0.1)
        measurement = Range(range=1.25, max_range=4.0)
        measurement.header.stamp.sec = 1040
        measurement.header.frame_id = "rangefinder"
        ranges.publish(measurement)
        spin_until(node, lambda: any(
            tf.child_frame_id == "terrain" and tf.transform.translation.z == 1.75
            for message in transforms for tf in message.transforms), "Missing body.z - range terrain")

        # A newer transform exists. Telemetry must use the requested time for
        # pose and the measurement time for body-frame velocity.
        broadcaster = node.create_publisher(TFMessage, "/tf", reliable)
        cleanup.callback(node.destroy_publisher, broadcaster)
        spin_until(node, lambda: broadcaster.get_subscription_count() and any(
            endpoint.node_name == "simple_offboard" for endpoint in node.get_subscriptions_info_by_topic("/tf")
        ), "Missing offboard TF listener")
        first = TransformStamped()
        first.header = pose.header
        first.child_frame_id = "offboard_test_base"
        first.transform.translation.x = 1.0
        first.transform.rotation.w = 1.0
        second = TransformStamped()
        second.header.frame_id = "map"
        second.header.stamp.sec = 1041
        second.child_frame_id = "offboard_test_base"
        second.transform.translation.x = 2.0
        second.transform.rotation = pose.pose.orientation
        broadcaster.publish(TFMessage(transforms=[first, second]))
        body_velocity = TwistStamped()
        body_velocity.header.frame_id = "offboard_test_base"
        body_velocity.header.stamp.sec = 1041
        body_velocity.twist.linear.x = 0.5
        velocity.publish(body_velocity)
        fix = NavSatFix(latitude=45.0, longitude=0.0)
        fix.header.stamp.sec = 1040
        gps.publish(fix)
        spin_for(node, 0.1)
        telemetry = call(GetTelemetry, "/get_telemetry")
        np.testing.assert_allclose((telemetry.x, telemetry.vx, telemetry.vy), (1.0, 0.0, 0.5), atol=1e-6)
        call(Navigate, "/navigate", x=2.0, y=0.0, z=0.0, yaw=0.0, frame_id="body", speed=1.0)
        assert modes[-1].mode == OffboardState.MODE_NAVIGATE
        assert modes[-1].xy_frame_id == "map"
        np.testing.assert_allclose((modes[-1].x, modes[-1].y, modes[-1].z, modes[-1].yaw),
                                   (1.0, 4.0, 3.0, np.pi / 2), atol=1e-6)
        state.header.stamp.sec = 1041
        state_pub.publish(state)
        publish_clock(1041)
        spin_until(node, lambda: poses and poses[-1].header.stamp.sec == 1041, "Missing interpolated position")
        np.testing.assert_allclose(poses[-1].pose.position.y, 3.0, atol=1e-6)
        call(SetPosition, "/set_position", x=np.nan, y=np.nan, z=2.0, yaw=np.nan)
        np.testing.assert_allclose((modes[-1].x, modes[-1].y, modes[-1].z, modes[-1].yaw),
                                   (1.0, 4.0, 2.0, np.pi / 2), atol=1e-6)
        call(SetAltitude, "/set_altitude", z=1.0, frame_id="terrain")
        assert (modes[-1].xy_frame_id, modes[-1].z_frame_id) == ("map", "terrain")
        np.testing.assert_allclose(poses[-1].pose.position.z, 2.75, atol=1e-6)
        call(SetYawRate, "/set_yaw_rate", yaw_rate=0.25)
        assert received[-1].yaw_rate == 0.25 and received[-1].type_mask & PositionTarget.IGNORE_YAW
        call(SetYaw, "/set_yaw", yaw=np.nan)
        np.testing.assert_allclose(modes[-1].yaw, np.pi / 2, atol=1e-6)
        local.publish(pose)
        spin_for(node, 0.05)
        call(NavigateGlobal, "/navigate_global", lat=45.0, lon=0.01, z=3.0, yaw=0.0, speed=0.0)
        # Equal latitudes in the northern hemisphere distinguish azi2 from azi1.
        assert modes[-1].x > 700 and modes[-1].y < 0 and modes[-1].speed == 0.5
        assert goals[-1].active
        call(SetAttitude, "/set_attitude", roll=0.1, pitch=0.2, yaw=0.3, thrust=0.5)
        quaternion = attitudes[-1].pose.orientation
        np.testing.assert_allclose((quaternion.x, quaternion.y, quaternion.z, quaternion.w),
                                   (0.0342708, 0.10602051, 0.14357218, 0.98334744), atol=1e-6)
        assert thrusts[-1].thrust == 0.5 and not goals[-1].active
        call(SetYawRate, "/set_yaw_rate", yaw_rate=0.1, success=False)
        call(SetRates, "/set_rates", roll_rate=0.3, pitch_rate=0.2, yaw_rate=0.1, thrust=0.4)
        assert rates[-1].type_mask == AttitudeTarget.IGNORE_ATTITUDE
        body = rates[-1].body_rate
        np.testing.assert_allclose((body.x, body.y, body.z, rates[-1].thrust), (0.3, 0.2, 0.1, 0.4))
        call(Trigger, "/simple_offboard/release")
        assert modes[-1].mode == OffboardState.MODE_NONE

    node.destroy_publisher(clock)
    node.destroy_subscription(sub)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mavros", action="store_true", help="Check MAVROS with the image's GeographicLib datasets")
    parser.add_argument("--pose-cov", action="store_true", help="Exercise optional covariance output")
    args = parser.parse_args()
    share = Path(get_package_share_directory("clover_bringup"))
    map_path = share / "maps/map.txt"
    # Keep synthetic state and commands out of the running Clover graph.
    # The test process and every subprocess use the same local-only DDS domain.
    test_domain = 40 + os.getpid() % 60
    if str(test_domain) == os.environ.get("ROS_DOMAIN_ID"):
        test_domain += 1
    os.environ["ROS_DOMAIN_ID"] = str(test_domain)
    os.environ["RMW_IMPLEMENTATION"] = "rmw_cyclonedds_cpp"
    os.environ["CYCLONEDDS_URI"] = (share / "config/cyclonedds.xml").as_uri()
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
                # libmavconn rejects port 0. Have the OS choose unused ports
                # before the launch, keeping both endpoints on loopback.
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as fcu, socket.socket() as gcs:
                    fcu.bind(("127.0.0.1", 0))
                    gcs.bind(("127.0.0.1", 0))
                    mavros["fcu_url"] = f"udp://127.0.0.1:{fcu.getsockname()[1]}@127.0.0.1:{peer_port}"
                    mavros["gcs_url"] = f"tcp-l://127.0.0.1:{gcs.getsockname()[1]}"
                config.write_text(yaml.safe_dump({
                    "features": {"camera": False, "mavros": True, "web": True, "aruco_vpe": False},
                    "mavros": mavros,
                    "rangefinder": {"topic": range_topic},
                }), encoding="utf-8")
                commands.append(["ros2", "launch", "clover_bringup", "clover.launch.py",
                                 f"config_file:={config}"])
            else:
                commands.append(["ros2", "run", "clover_core", "simple_offboard", "--ros-args",
                                 "-p", "terrain_frame_mode:=range", "-p", "fcu_frame:=offboard_test_base",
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
                check_mavros_parameters(node, mavros["fcu_url"], mavros["gcs_url"])
                check_mavros_flow(node, peer, reliable)
                check_mavros_setpoints(node, peer, reliable)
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
            sample.pose.orientation.w = 1.0
            if args.mavros:
                sample.header.stamp = node.get_clock().now().to_msg()
                estimate_input.publish(sample)
                spin_until(node, lambda: bool(estimates), "No vision pose received")
            else:
                # This branch publishes simulated FCU state. Never mix it with another FCU.
                assert node.count_publishers("/mavros/state") == 0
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
                np.testing.assert_array_equal(covariance, np.zeros((6, 6)))
            if args.mavros:
                _, x, y, z, roll, pitch, yaw = read_mavlink(
                    peer, 102, "<Q6f", time.monotonic() + 5.0)
                np.testing.assert_allclose((x, y, z, roll, pitch, yaw),
                                           (0.0, 0.5, 0.0, 0.0, 0.0, np.pi / 2), atol=1e-6, rtol=0)

            # A direct pose input preserves the supplied yaw, capture stamp and translation.
            sample.pose.position.x = 5.0
            sample.pose.orientation.z = 1.0
            sample.pose.orientation.w = 0.0
            sample.header.stamp = node.get_clock().now().to_msg()
            estimate_input.publish(sample)
            spin_until(node, lambda: estimates[-1].header.stamp == sample.header.stamp, "No direct VPE")
            output = estimates[-1].pose.pose if args.pose_cov else estimates[-1].pose
            assert output == sample.pose
            if not args.mavros:
                check_camera_splitter(node)
                check_flow_frames(node, reliable)
                check_offboard_stop(node, state_pub, reliable)
                check_force_init_stops(node, state_pub, reliable)
                check_vpe_anchor(node, state_pub, reliable)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
