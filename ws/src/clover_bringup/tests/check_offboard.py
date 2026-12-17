"""Check navigation against delayed MAVROS TF. Run only on an isolated loopback ROS graph."""

import math
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace
from unittest.mock import Mock

from ament_index_python.packages import get_package_prefix
from clover_msgs.msg import NavTarget
from clover_msgs.srv import GetTelemetry, Navigate, SetPosition
from clover_show.animation import Frame
from clover_show.client import CloverShowNode, SequenceRunner
from clover_show.ros_control import CloverControl
from geometry_msgs.msg import PoseStamped, TransformStamped, TwistStamped
from mavros_msgs.msg import ManualControl, PositionTarget, State
from mavros_msgs.srv import SetMode
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from std_srvs.srv import Trigger
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from check_graph import is_position_yaw, spin_for, spin_until, stop_component
from height_fixture import HeightFixture, isolated_graph


def check_show_rejection(node, heartbeat, targets, setpoints, set_position):
    # Inject a refusal at the Show boundary. The owner of the previous goal
    # is the real simple_offboard process. No Show network client is started.
    control = Mock()
    control.set_position.return_value = SetPosition.Response(success=False, message="Busy")
    show = SimpleNamespace(control=control, config=SimpleNamespace(flight_frame_id="map", led_use=False),
                           connected_state=lambda: heartbeat, _emergency=False, land=Mock())
    show.runner = SequenceRunner(lambda frame: CloverShowNode.execute_frame(show, frame))
    frames = [Frame(17, 7.0, 0.0, 1.0, 0.0, 0, 0, 0, 0.0),
              Frame(18, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0.0, "land")]

    def reject(expected):
        control.set_position.reset_mock()
        show.runner.start(frames, time.time())
        spin_until(node, lambda: show.runner.last_task.startswith("Error"), "Show did not report failure")
        assert expected in show.runner.last_task, show.runner.last_task
        control.set_position.assert_called_once()
        show.land.assert_not_called()
        assert show.runner.cancelled
        start = node.get_clock().now().nanoseconds
        spin_for(node, 0.25)
        recent = [p for p in setpoints if start <= p.header.stamp.sec * 10**9 + p.header.stamp.nanosec
                  < start + 250_000_000]
        assert targets[-1].active and targets[-1].position_in_map.x == 2.0
        assert recent and all(is_position_yaw(p) and p.position.x == 2.0 and p.position.z == 1.0
                              for p in recent), recent
        print(f"{show.runner.last_task}: active x=2, {len(recent)} setpoints in 250 ms, land calls=0",
              flush=True)

    try:
        reject("Busy")
        # Also exercise a reachable rejection through the ROS service.
        ros = CloverControl(node)
        ros.clients["set_position"] = set_position
        control.set_position.side_effect = ros.set_position
        show.config.flight_frame_id = "missing_show_map"
        reject("Can't transform from missing_show_map")
    finally:
        show.runner.stop(wait=True, close=True)


def check_goals(node):
    state = node.create_publisher(State, "/mock_fcu/state", qos_profile_sensor_data)
    position = node.create_publisher(PoseStamped, "/mock_fcu/local_position/pose", qos_profile_sensor_data)
    velocity = node.create_publisher(TwistStamped, "/mock_fcu/local_position/velocity_body", qos_profile_sensor_data)
    tf = TransformBroadcaster(node)
    set_position = node.create_client(SetPosition, "/mock_fcu/set_position")
    navigate = node.create_client(Navigate, "/mock_fcu/navigate")
    get_telemetry = node.create_client(GetTelemetry, "/mock_fcu/get_telemetry")
    readiness = node.create_client(Trigger, "/simple_offboard/height_ready")
    for service in (set_position, navigate, get_telemetry, readiness):
        assert service.wait_for_service(timeout_sec=5.0), service.srv_name
    for source in (state, position, velocity):
        spin_until(node, source.get_subscription_count, "Offboard subscriber did not match")
    spin_until(node, lambda: node.count_subscribers("/tf"), "Missing offboard TF listener")

    def call(service, request):
        future = service.call_async(request)
        spin_until(node, future.done, f"No response from {service.srv_name}")
        return future.result()

    last_x = 0.0
    delay_tf = False

    def sample(x):
        nonlocal last_x
        last_x = x
        pose = PoseStamped()
        pose.header.stamp = node.get_clock().now().to_msg()
        pose.header.frame_id = "map"
        pose.pose.position.x = x
        pose.pose.position.z = 1.0
        pose.pose.orientation.w = 1.0
        position.publish(pose)
        if delay_tf:
            return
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
    height = HeightFixture(node, mavros="mock_fcu", publish_pose=False)
    sample_timer = node.create_timer(0.05, lambda: sample(last_x))
    publish_state()
    sample(0.0)
    spin_until(node, lambda: call(get_telemetry, GetTelemetry.Request(frame_id="map")).connected,
               "No FCU heartbeat")
    spin_until(node, lambda: call(readiness, Trigger.Request()).success, "Missing mock height stream")
    response = call(set_position, SetPosition.Request(z=1.0, frame_id="map"))
    assert response.success, response.message

    # Late joiner and a pose strictly after the first goal. Keep this TF stamp
    # fixed until the first query for the next goal, as with a delayed pose.
    targets = []
    setpoints = []
    legacy = []
    node.create_subscription(PositionTarget, "/mock_fcu/setpoint_raw/local", setpoints.append, 30)
    node.create_subscription(PoseStamped, "/mock_fcu/setpoint_position/local", legacy.append, 30)
    node.create_subscription(NavTarget, "/simple_offboard/target", targets.append,
                             QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    spin_until(node, lambda: targets and targets[-1].active, "No active target")
    sample(0.0)
    delay_tf = True
    spin_until(node, lambda: (t := target()).x == 0.0 and t.vx == 0.25, "Previous goal was not reached")
    response = call(navigate, Navigate.Request(x=2.0, z=1.0, yaw=math.pi / 2, frame_id="map"))
    assert response.success, response.message
    telemetry = target()
    assert abs(telemetry.x) < 1e-5 and abs(telemetry.y - 2.0) < 1e-5, (
        "Expected the new goal in its yaw frame, got", telemetry)
    assert abs(telemetry.yaw + math.pi / 2) < 1e-5, telemetry
    assert abs(telemetry.vx) < 1e-5 and abs(telemetry.vy + 0.25) < 1e-5 and telemetry.vz == 0.5, telemetry

    delay_tf = False
    sample(2.0)
    spin_until(node, lambda: abs(target().y) < 1e-5, "New goal was not reached")
    response = call(navigate, Navigate.Request(x=math.nan, y=1.0, frame_id="map"))
    assert not response.success and "only together" in response.message, response
    assert targets[-1].active and abs(target().y) < 1e-5, "Rejected command changed the target"

    # Use a fixed position, not an interpolated navigate trajectory.
    response = call(set_position, SetPosition.Request(x=2.0, z=1.0, frame_id="map"))
    assert response.success, response.message
    spin_until(node, lambda: setpoints and setpoints[-1].position.x == 2.0, "No position stream")
    assert is_position_yaw(setpoints[-1]) and setpoints[-1].position.z == 1.0, setpoints[-1]
    check_show_rejection(node, heartbeat, targets, setpoints, set_position)

    heartbeat.mode = "POSCTL"
    publish_state()
    spin_until(node, lambda: not targets[-1].active, "Target stayed active after pilot takeover")
    spin_for(node, 0.1)  # Drain messages already queued by DDS.
    assert all(is_position_yaw(p) for p in setpoints), "Unexpected velocity request on pilot takeover"
    setpoints.clear()
    spin_for(node, 0.25)
    assert not setpoints, "Setpoints continued after pilot takeover"
    print("POSCTL: inactive, 0 setpoints in 250 ms", flush=True)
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
    pending = land.call_async(Trigger.Request())
    spin_until(node, lambda: requested_modes, "Missing mock mode request")
    # The server is still awaiting a mode change. A second request can outlive
    # its caller's wait budget. Removing the local future cannot cancel it.
    late = set_position.call_async(SetPosition.Request(x=3.0, z=1.0, frame_id="map"))
    spin_for(node, 0.15)
    assert not pending.done() and not late.done(), "A service bypassed the mutually exclusive group"
    set_position.remove_pending_request(late)
    spin_until(node, pending.done, "Land request did not time out")
    response = pending.result()
    assert not response.success and "timed out" in response.message, response
    spin_until(node, lambda: targets[-1].active and targets[-1].position_in_map.x == 3.0,
               "Queued request did not reach the server")
    spin_until(node, lambda: setpoints and setpoints[-1].position.x == 3.0, "Missing late setpoint")
    assert is_position_yaw(setpoints[-1]) and setpoints[-1].position.z == 1.0, setpoints[-1]
    print("Serialized requests: expired client wait, late target x=3, no Busy", flush=True)
    heartbeat.connected = False
    publish_state()
    spin_until(node, lambda: not targets[-1].active, "Target survived FCU disconnect")
    spin_for(node, 0.1)
    assert all(is_position_yaw(p) for p in setpoints), "Unexpected velocity request after disconnect"
    setpoints.clear()
    spin_for(node, 0.25)
    assert not setpoints, "Setpoints continued after FCU disconnect"
    print("Disconnected: inactive, 0 setpoints in 250 ms", flush=True)
    heartbeat.connected = True
    publish_state()
    spin_until(node, lambda: call(get_telemetry, GetTelemetry.Request()).connected, "Missing FCU recovery")
    response = call(set_position, SetPosition.Request(x=4.0, z=1.0, frame_id="map"))
    assert not response.success and not targets[-1].active, "Reconnect revived movement while armed"
    change_mode = True
    response = call(land, Trigger.Request())
    assert response.success, response.message
    assert requested_modes == ["AUTO.LAND", "AUTO.LAND"], requested_modes
    heartbeat.armed = False
    publish_state()
    spin_until(node, lambda: (t := call(get_telemetry, GetTelemetry.Request())).connected and
               not t.armed and t.mode == "AUTO.LAND", "Missing end of mock flight")

    # A mode change while waiting for TF must not become the starting
    # condition of an automatic transition initiated by the older request.
    change_mode = False
    static = StaticTransformBroadcaster(node)
    manual = node.create_publisher(ManualControl, "/mock_fcu/manual_control/control", qos_profile_sensor_data)
    spin_until(node, manual.get_subscription_count, "Missing mock manual control subscriber")
    spin_until(node, lambda: node.count_subscribers("/tf_static"), "Missing static TF listener")
    results = []
    for interruption in ("pilot", "reconnect", "kill_switch"):
        heartbeat.mode = "OFFBOARD"
        heartbeat.armed = True
        heartbeat.connected = True
        publish_state()
        spin_until(node, lambda: call(get_telemetry, GetTelemetry.Request(frame_id="base_link")).mode
                   == "OFFBOARD", "Missing initial OFFBOARD")
        spin_until(node, lambda: call(readiness, Trigger.Request()).success,
                   "Missing fresh measurements after reconnect")
        requested_modes.clear()
        setpoints.clear()
        transform = TransformStamped()
        transform.header.frame_id = "map"
        transform.child_frame_id = f"delayed_{interruption}"
        transform.transform.rotation.w = 1.0
        pending = set_position.call_async(SetPosition.Request(
            frame_id=transform.child_frame_id, x=4.0, z=1.0, auto_arm=True))
        spin_for(node, 0.1)
        assert not pending.done(), "Did not wait for the missing frame"
        if interruption == "pilot":
            heartbeat.mode = "POSCTL"
        elif interruption == "kill_switch":
            manual.publish(ManualControl(buttons=1 << 12))
        else:
            heartbeat.connected = False
        publish_state()
        spin_for(node, 0.08)
        if not heartbeat.connected:
            heartbeat.connected = True
            publish_state()
            spin_for(node, 0.08)
        transform.header.stamp = node.get_clock().now().to_msg()
        static.sendTransform(transform)
        spin_until(node, pending.done, "Command blocked after the transform arrived")
        spin_for(node, 0.1)
        result = pending.result()
        results.append((interruption, result.success, result.message, len(setpoints), list(requested_modes)))
    print(f"Interruption before TF: {results}", flush=True)
    for reason, success, message, count, modes in results:
        expected = "Kill switch" if reason == "kill_switch" else "changed"
        assert not success and expected in message and not count and not modes, results

    state_timer.cancel()
    sample_timer.cancel()
    height.close()
    spin_until(node, lambda: not call(get_telemetry, GetTelemetry.Request()).connected,
               "Expired heartbeat still reports a connected FCU")
    assert not legacy, "Position command duplicated on a separate MAVROS queue"


def check_land_waits(node):
    """Interleave a real service discovery wait, a mode change and a paused ROS clock."""
    state = node.create_publisher(State, "/mock_land/state", qos_profile_sensor_data)
    clock = node.create_publisher(Clock, "/clock", qos_profile_sensor_data)
    land = node.create_client(Trigger, "/mock_land/land")
    telemetry = node.create_client(GetTelemetry, "/mock_land/get_telemetry")
    for service in (land, telemetry):
        assert service.wait_for_service(timeout_sec=5.0), service.srv_name
    spin_until(node, lambda: state.get_subscription_count() and clock.get_subscription_count(),
               "Missing clock or state subscriber")
    heartbeat = State(connected=True, armed=True, mode="OFFBOARD")
    heartbeat.header.stamp.sec = 42
    last_clock = heartbeat.header.stamp
    running_since = None
    height = None

    def publish():
        nonlocal last_clock
        # /clock and the telemetry topics have independent DDS subscriptions.
        # Stamp each sample with a tick that the mock has already published.
        heartbeat.header.stamp = last_clock
        if running_since is not None:
            elapsed = time.monotonic_ns() - running_since
            last_clock = Clock().clock
            last_clock.sec, last_clock.nanosec = divmod(42_000_000_000 + elapsed, 10**9)
        clock.publish(Clock(clock=last_clock))
        state.publish(heartbeat)
        if running_since is not None:
            height.send(heartbeat.header.stamp)

    def mode_seen():
        future = telemetry.call_async(GetTelemetry.Request(frame_id="base_link"))
        spin_until(node, future.done, "No mode response")
        return future.result().mode == heartbeat.mode

    timer = node.create_timer(0.05, publish)
    publish()
    spin_until(node, mode_seen, "FCU did not enter OFFBOARD")
    sent = []

    def reject_mode(request, response):
        sent.append(request.custom_mode)
        return response

    unexpected = {}
    probe = node.create_client(SetMode, "/mock_land/set_mode")
    for interruption in ("pilot", "pilot_return", "reconnect", "disarm_return"):
        spin_until(node, lambda: not probe.service_is_ready(), "The previous mode service is still visible")
        # A telemetry request in the same service group should stay queued
        # until land has finished waiting for the missing SetMode service.
        pending = land.call_async(Trigger.Request())
        spin_for(node, 0.1)
        queued = telemetry.call_async(GetTelemetry.Request(frame_id="base_link"))
        spin_for(node, 0.1)
        assert not pending.done() and not queued.done(), "Did not enter service discovery"
        if interruption == "reconnect":
            heartbeat.connected = False
        elif interruption == "disarm_return":
            heartbeat.armed = False
        else:
            heartbeat.mode = "POSCTL"
        publish()
        spin_for(node, 0.15)
        if interruption != "pilot":
            heartbeat.connected = True
            heartbeat.armed = True
            heartbeat.mode = "OFFBOARD"
            publish()
            spin_for(node, 0.15)
        server = node.create_service(SetMode, "/mock_land/set_mode", reject_mode)
        spin_until(node, lambda: pending.done() and queued.done(), "Land discovery did not finish")
        assert queued.result().mode == heartbeat.mode and not pending.result().success
        assert "unavailable" not in pending.result().message, "Mock service was discovered too late"
        unexpected[interruption] = list(sent)
        sent.clear()
        node.destroy_service(server)
        heartbeat.mode = "OFFBOARD"
        publish()
        spin_until(node, mode_seen, "OFFBOARD recovery missing")
    print(f"Mode requests after interruption during discovery: {unexpected}", flush=True)

    def accept_mode(request, response):
        sent.append(request.custom_mode)
        response.mode_sent = True
        return response

    # Keep publishing fresh state while /clock stays at 42 s.
    node.create_service(SetMode, "/mock_land/set_mode", accept_mode)
    pending = land.call_async(Trigger.Request())
    spin_until(node, lambda: sent, "SetMode callback missing")
    spin_for(node, 0.7)  # Test node land_timeout = 0.3 s.
    expired = pending.done()
    heartbeat.mode = "AUTO.LAND"
    publish()
    spin_until(node, pending.done, "Paused clock made the service wait forever")
    response = pending.result()
    print(f"Frozen clock: expired before late mode={expired}, response={response}", flush=True)
    assert sent == ["AUTO.LAND"]

    # Keep both the normal OFFBOARD timeout and the frozen-clock transition
    # test. Height evidence must advance through readiness and mode submission.
    # No arming service is provided and the mock never enters OFFBOARD.
    heartbeat.armed = False
    heartbeat.mode = "MANUAL"
    height = HeightFixture(node, mavros="mock_land", z=0.08, manual=True)
    running_since = time.monotonic_ns()
    publish()
    spin_until(node, mode_seen, "Missing mock MANUAL state")
    position = node.create_client(SetPosition, "/mock_land/set_position")
    readiness = node.create_client(Trigger, "/simple_offboard/height_ready")
    assert position.wait_for_service(timeout_sec=5.0)
    assert readiness.wait_for_service(timeout_sec=5.0)

    def ready():
        future = readiness.call_async(Trigger.Request())
        spin_until(node, future.done, "Missing height readiness response")
        if not future.result().success:
            spin_for(node, 0.05)
        return future.result().success

    for freeze in (False, True):
        sent.clear()
        spin_until(node, ready, "Ground height did not stabilize")
        change = position.call_async(SetPosition.Request(z=1.0, frame_id="map", auto_arm=True))
        spin_until(node, lambda: sent or change.done(), "No response during prestream")
        assert sent == ["OFFBOARD"], change.result() if change.done() else sent
        if freeze:
            # Keep the heartbeat live but freeze ROS time and all height samples.
            running_since = None
        spin_for(node, 1.0)
        bounded = change.done()
        if not bounded:
            # End a stuck prestream even when reproducing a regression.
            heartbeat.connected = False
            publish()
            spin_until(node, change.done, "OFFBOARD still waiting after disconnect")
        print(f"Clock frozen={freeze}: OFFBOARD bounded={bounded}, response={change.result()}", flush=True)
        assert bounded and not change.result().success
        if freeze:
            assert not ready(), "Height stayed ready on a frozen clock"
            assert "OFFBOARD timed out" not in change.result().message, "Expired height was ignored"
        else:
            assert "OFFBOARD timed out" in change.result().message
    timer.cancel()
    height.close()
    assert not any(unexpected.values()), "SetMode sent despite interruption during service discovery"
    assert expired and not response.success and "timed out" in response.message


def main():
    isolated_graph()
    executable = Path(get_package_prefix("clover_core")) / "lib/clover_core/simple_offboard"
    rclpy.init()
    try:
        for check, namespace, args in (
            (check_goals, "mock_fcu", []),
            (check_land_waits, "mock_land", ["-p", "use_sim_time:=true", "-p", "land_timeout:=0.3",
                                             "-p", "offboard_timeout:=0.8"]),
        ):
            node = rclpy.create_node("clover_offboard_test")
            try:
                child = subprocess.Popen([
                    str(executable), "--ros-args",
                    "-r", f"__ns:=/{namespace}", "-p", f"mavros:={namespace}", *args,
                ], start_new_session=True)
                try:
                    check(node)
                finally:
                    stop_component(child)
            finally:
                node.destroy_node()
    finally:
        rclpy.shutdown()


if __name__ == "__main__":
    main()
