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

from ament_index_python.packages import get_package_prefix, get_package_share_directory
import cv2
from clover_msgs.msg import LedState, NavTarget
from clover_msgs.srv import SetPosition, SetVelocity
from composition_interfaces.srv import LoadNode
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, TransformStamped
from mavros_msgs.msg import OpticalFlowRad, PositionTarget, State, TimesyncStatus
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.parameter import Parameter
from rclpy.time import Time
from rclpy.parameter import parameter_value_to_python
from rclpy.qos import (DurabilityPolicy, LivelinessPolicy, QoSCompatibility, QoSProfile, ReliabilityPolicy,
                       qos_check_compatible, qos_profile_sensor_data)
from rcl_interfaces.srv import GetParameters
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image, Range
from tf2_msgs.msg import TFMessage

from check_flow import check_flow_frames
from height_fixture import HeightFixture, isolated, isolated_graph, verify_router


IGNORE_ACCEL = PositionTarget.IGNORE_AFX | PositionTarget.IGNORE_AFY | PositionTarget.IGNORE_AFZ
POSITION = IGNORE_ACCEL | PositionTarget.IGNORE_VX | PositionTarget.IGNORE_VY | PositionTarget.IGNORE_VZ
POSITION_YAW = POSITION | PositionTarget.IGNORE_YAW_RATE
POSITION_RATE = POSITION | PositionTarget.IGNORE_YAW
ZERO_VELOCITY = (IGNORE_ACCEL | PositionTarget.IGNORE_PX | PositionTarget.IGNORE_PY | PositionTarget.IGNORE_PZ |
                 PositionTarget.IGNORE_YAW | PositionTarget.IGNORE_YAW_RATE)


def is_position_yaw(sample):
    return sample.coordinate_frame == PositionTarget.FRAME_LOCAL_NED and sample.type_mask == POSITION_YAW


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


def check_mavros_raw(node, peer, reliable):
    """Verify SET_POSITION_TARGET_LOCAL_NED on the isolated UDP peer."""
    isolated()
    assert peer.getsockname()[0] == "127.0.0.1"
    publisher = node.create_publisher(PositionTarget, "/mavros/setpoint_raw/local", reliable)
    try:
        spin_until(node, publisher.get_subscription_count, "Missing MAVROS raw setpoint subscriber")
        # Wire masks are fixed by MAVLink. Enforce the mask and coordinates
        # independently of the values defined in the ROS message.
        for mask, wire_mask in ((POSITION_YAW, 0x9F8), (POSITION_RATE, 0x5F8), (ZERO_VELOCITY, 0xDC7)):
            sample = PositionTarget(coordinate_frame=PositionTarget.FRAME_LOCAL_NED, type_mask=mask)
            sample.header.stamp = node.get_clock().now().to_msg()
            sample.header.frame_id = "map"
            if mask != ZERO_VELOCITY:
                sample.position.x, sample.position.y, sample.position.z = 1.25, -2.0, 0.75
                if mask == POSITION_YAW:
                    sample.yaw = 0.25
                else:
                    sample.yaw_rate = 0.375
            publisher.publish(sample)
            _, *fields, actual_mask, system, component, frame = read_mavlink(
                peer, 84, "<I11fHBBB", time.monotonic() + 5.0)
            assert (actual_mask, system, component, frame) == (wire_mask, 1, 1, 1), (
                actual_mask, system, component, frame)
            ned = (0.0, 0.0, 0.0) if mask == ZERO_VELOCITY else (-2.0, 1.25, -0.75)
            # MAVROS transforms ENU position and yaw and negates yaw rate,
            # even for ignored fields. Velocity and acceleration remain zero.
            np.testing.assert_allclose(fields, (*ned, *(0.0,) * 6, np.pi / 2 - sample.yaw, -sample.yaw_rate),
                                       atol=1e-6, rtol=0)
        print("MAVROS msg 84: position/yaw, position/yaw rate and zero velocity passed", flush=True)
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


def component_container(node, cleanup, name):
    """Load installed plugins directly through the manager, without a CLI process per node."""
    executable = Path(get_package_prefix("rclcpp_components")) / "lib/rclcpp_components/component_container_mt"
    process = subprocess.Popen([str(executable), "--ros-args", "-r", f"__node:={name}"],
                               start_new_session=True)
    cleanup.callback(stop_component, process)
    client = node.create_client(LoadNode, f"/{name}/_container/load_node")
    cleanup.callback(node.destroy_client, client)
    assert client.wait_for_service(timeout_sec=5.0), f"No component manager {name}"

    def load(package, plugin, params, *, intra_process=False, remaps=()):
        request = LoadNode.Request(package_name=package, plugin_name=f"{package}::{plugin}")
        request.parameters = [Parameter(key, value=value).to_parameter_msg() for key, value in params.items()]
        request.extra_arguments = [Parameter("use_intra_process_comms", value=intra_process).to_parameter_msg()]
        request.remap_rules = list(remaps)
        future = client.call_async(request)
        spin_until(node, future.done, f"Could not load {plugin}")
        assert future.result().success, future.result().error_message

    return load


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
        with ExitStack() as cleanup:
            cleanup.callback(node.destroy_subscription, sub)
            load = component_container(node, cleanup, "bootstrap_test")
            load("clover_core", "VpePublisherNode",
                 {"force_init": True, "force_init_timeout": 0.5, "output_topic": topic,
                  "frame_id": "aruco_map_detected", "offset_frame_id": "aruco_map"})
            aligned = []
            registrations = []
            link = node.create_subscription(TransformStamped, "/vpe_publisher/registration",
                                            registrations.append, reliable)
            cleanup.callback(node.destroy_subscription, link)
            real = node.create_subscription(PoseStamped, "/vpe_publisher/aligned_vision", aligned.append, reliable)
            cleanup.callback(node.destroy_subscription, real)
            spin_until(node, lambda: state_pub.get_subscription_count() > state_subscribers
                       and sub.get_publisher_count() and real.get_publisher_count(),
                       "Bootstrap test endpoints did not match")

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
            assert not aligned, "Bootstrap was incorrectly counted as an ArUco observation"
            assert not registrations, "Bootstrap registered a map without vision"
        spin_until(node, lambda: state_pub.get_subscription_count() == state_subscribers,
                   "Bootstrap test node did not leave the graph")


def check_vpe_anchor(node, state_pub, reliable):
    estimates = []
    topic = "/flight_test/anchored_vision_pose"
    state_subscribers = state_pub.get_subscription_count()
    with ExitStack() as cleanup:
        load = component_container(node, cleanup, "anchor_test")
        load("clover_core", "VpePublisherNode", {
            "frame_id": "aruco_map_detected", "offset_frame_id": "aruco_map",
            "offset_timeout": 0.45, "output_topic": topic})
        aligned = []
        registrations = []
        link = node.create_subscription(TransformStamped, "/vpe_publisher/registration",
                                        registrations.append, reliable)
        cleanup.callback(node.destroy_subscription, link)
        real = node.create_subscription(PoseStamped, "/vpe_publisher/aligned_vision", aligned.append, reliable)
        cleanup.callback(node.destroy_subscription, real)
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

        def heartbeat(connected, armed=True):
            state = State(connected=connected, armed=armed)
            state.header.stamp = node.get_clock().now().to_msg()
            state_pub.publish(state)
            spin_for(node, 0.06)

        def observe(anchor_x=None, stale=False, z=1.0):
            stamp = node.get_clock().now() - Duration(seconds=0.04)
            if anchor_x is not None:
                for delta in ((-0.08,) if stale else (-0.015, 0.015)):
                    anchor = PoseStamped()
                    anchor.header.frame_id = "map"
                    anchor.header.stamp = (stamp + Duration(seconds=delta)).to_msg()
                    anchor.pose.position.x = anchor_x + delta
                    anchor.pose.position.y = 2.0
                    anchor.pose.position.z = z
                    anchor.pose.orientation.z = np.sin((0.4 + delta) / 2)
                    anchor.pose.orientation.w = np.cos((0.4 + delta) / 2)
                    local.publish(anchor)
                    spin_for(node, 0.02)
            board = PoseStamped()
            board.header.frame_id = "base_link"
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
            spin_until(node, lambda: len(aligned) > count, "VPE omitted measured alignment")
            assert aligned == estimates, "Unconfirmed pose entered the aligned vision channel"
            spin_until(node, lambda: len(registrations) > count, "VPE omitted registration")
            assert len(registrations) == count + 1
            registration = registrations[-1]
            assert registration.header == estimates[-1].header and registration.child_frame_id == "aruco_map"
            offset = registration.transform.translation
            np.testing.assert_allclose((offset.x, offset.y, offset.z),
                                       (anchor_x + .5 * np.cos(.4), 2 + .5 * np.sin(.4), 1), atol=1e-6)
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
        # A disarmed height jump with uninterrupted vision must reacquire
        # from measured poses even though the static map has not expired.
        heartbeat(True, armed=False)
        for z in (4.682596, 0.1):
            count = len(registrations)
            observe(9.0, z=z)
            assert len(registrations) == count, "Accepted the old Z registration"
            observe(9.0, z=z)
            spin_until(node, lambda: len(registrations) > count, "No ground re-alignment")
            assert abs(registrations[-1].transform.translation.z - z) < 1e-6
            assert abs(estimates[-1].pose.position.z - z) < 1e-6
        # A similar jump while armed cannot silently move the registration.
        heartbeat(True)
        count = len(registrations)
        for _ in range(2):
            observe(9.0, z=4.682596)
        assert len(registrations) == count, "Re-registered through an in-flight Z reset"


def check_retained_states(node, latched):
    from clover_peripherals.led_node import LedNode

    # No executor spins the software LED node. Only its initial state can arrive.
    led = LedNode()
    try:
        for kind, topic in ((LedState, "/led/state"), (NavTarget, "/simple_offboard/target")):
            spin_until(node, lambda: node.count_publishers(topic), f"No publisher on {topic}")
            offer, = node.get_publishers_info_by_topic(topic)
            assert offer.qos_profile.durability == DurabilityPolicy.TRANSIENT_LOCAL
            assert offer.qos_profile.reliability == ReliabilityPolicy.RELIABLE
            messages = []
            sub = node.create_subscription(kind, topic, messages.append, latched)
            try:
                spin_until(node, lambda: messages, f"No retained state on {topic}")
                if kind is NavTarget:
                    assert not messages[-1].active
                else:
                    assert messages[-1].effect == "fill"
            finally:
                node.destroy_subscription(sub)
    finally:
        led.destroy_node()


def check_offboard_stop(node, state_pub, reliable):
    received = []
    sub = node.create_subscription(PositionTarget, "/mavros/setpoint_raw/local", received.append, 30)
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

    # End the heartbeat-loss scenario before beginning a new simulated flight.
    state_pub.publish(State(connected=True, armed=False, mode="POSCTL"))
    spin_for(node, 0.1)
    targets = []

    def receive_tf(message):
        targets.extend(t for t in message.transforms if t.child_frame_id == "navigate_target")

    target_sub = node.create_subscription(TFMessage, "/tf", receive_tf, reliable)
    active = []
    active_sub = node.create_subscription(NavTarget, "/simple_offboard/target",
                                          lambda goal: active.append(goal.active), reliable)
    legacy = []
    position_sub = node.create_subscription(PoseStamped, "/mavros/setpoint_position/local", legacy.append, reliable)
    position_client = node.create_client(SetPosition, "/set_position")
    assert position_client.wait_for_service(timeout_sec=5.0)
    height = HeightFixture(node, manual=True)
    state = State(connected=True, armed=True, mode="OFFBOARD")

    def advance(stamp):
        state.header.stamp = stamp
        clock.publish(Clock(clock=stamp))
        spin_for(node, 0.01)
        state_pub.publish(state)
        height.send(stamp)
        spin_for(node, 0.04)

    def set_position(x):
        request = SetPosition.Request(x=x, y=0.0, z=1.0, yaw=0.0, frame_id="map")
        future = position_client.call_async(request)
        spin_until(node, future.done, "set_position did not respond")
        return future.result()

    # Distinct goals may share a ROS stamp. Do not replay a sensor sample
    # while the two requests are in progress.
    for step in range(21):
        advance(Time(nanoseconds=1_019_000_000_000 + step * 50_000_000).to_msg())
    for x in (1.0, 2.0):
        result = set_position(x)
        assert result.success, result.message
        spin_until(node, lambda: any(
            target.header.stamp.sec == 1020 and target.transform.translation.x == x
            for target in targets), f"Goal x={x} was lost at ROS time 1020")

    spin_until(node, lambda: active and active[-1] and received and received[-1].position.x == 2.0,
               "Second goal was not actively streamed before clock rollback")
    assert all(is_position_yaw(p) and p.position.z == 1.0 and p.yaw == 0.0 for p in received), received
    advance(Time(seconds=1015).to_msg())
    spin_until(node, lambda: not active[-1], "Clock rollback did not invalidate the active goal", timeout=0.2)
    spin_for(node, 0.05)
    after = [p for p in received if p.header.stamp.sec == 1015]
    assert len(after) <= 1, "Repeated commands after rollback"
    for p in after:
        assert p.coordinate_frame == PositionTarget.FRAME_LOCAL_NED and p.type_mask == ZERO_VELOCITY, p
        assert (p.velocity.x, p.velocity.y, p.velocity.z) == (0.0, 0.0, 0.0), p
    received.clear()
    targets.clear()
    for step in range(1, 10):
        advance(Time(seconds=1015, nanoseconds=step * 50_000_000).to_msg())
    result = set_position(3.0)
    assert not result.success, "A fresh request bypassed the clock reset while still armed"
    spin_for(node, 0.1)
    assert not received and not targets and not active[-1], "Old navigation resumed after clock recovery"
    assert not legacy, "Position command duplicated on a separate MAVROS queue"

    height.close()
    node.destroy_client(position_client)
    node.destroy_subscription(position_sub)
    node.destroy_subscription(active_sub)
    node.destroy_subscription(target_sub)
    node.destroy_publisher(clock)
    node.destroy_subscription(sub)


def main():
    isolated_graph()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mavros", action="store_true", help="Check MAVROS with the image's GeographicLib datasets")
    parser.add_argument("--pose-cov", action="store_true", help="Exercise optional covariance output")
    args = parser.parse_args()
    if args.mavros:
        isolated()
    share = Path(get_package_share_directory("clover_bringup"))
    map_path = share / "maps/map.txt"
    rclpy.init(args=["--ros-args", "-p", "led_node:hardware_enabled:=false",
                     "-p", "led_node:led_notify:=false"])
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
         "-p", "roi_rad:=0.8", "-p", "allow_tf_gyro_fallback:=true", "-p", "disable_on_vpe:=false"],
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
                check_mavros_raw(node, peer, reliable)
                verify_router(node, peer)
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
                check_retained_states(node, latched)
                check_flow_frames(node, reliable, spin_until, spin_for, check_publisher_qos)
                check_offboard_stop(node, state_pub, reliable)
                check_force_init_stops(node, state_pub, reliable)
                check_vpe_anchor(node, state_pub, reliable)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
