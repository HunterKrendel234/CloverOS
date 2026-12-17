"""Compare stock RC3 with the candidate in a loopback-only ROS namespace."""
import argparse
import math
from pathlib import Path
import subprocess

from ament_index_python.packages import get_package_prefix
from clover_msgs.msg import NavTarget
from clover_msgs.srv import GetTelemetry, Navigate, SetAttitude, SetPosition
from geometry_msgs.msg import PoseStamped, TransformStamped
from mavros_msgs.msg import State, PositionTarget
from mavros_msgs.srv import SetMode, CommandBool
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_srvs.srv import Trigger
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from check_graph import spin_until, spin_for, stop_component
from height_fixture import HeightFixture, echo_cm, isolated


def exercise(node, stock):
    state = State(connected=True, armed=True, mode="OFFBOARD")
    publisher = node.create_publisher(State, "/height_test/state", 10)
    outputs, raw, targets, modes, arms, poses = [], [], [], [], [], []
    allow_heartbeat = True
    delayed_arm = False
    node.create_subscription(PoseStamped, "/height_test/setpoint_position/local", poses.append, 30)

    def received(msg):
        raw.append(msg)
        if not (msg.type_mask & PositionTarget.IGNORE_PZ):
            outputs.append(msg)

    node.create_subscription(PositionTarget, "/height_test/setpoint_raw/local", received, 30)
    node.create_subscription(NavTarget, "/simple_offboard/target", targets.append,
                             QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))

    def heartbeat():
        if not allow_heartbeat:
            return
        state.header.stamp = node.get_clock().now().to_msg()
        publisher.publish(state)

    def mode(request, response):
        modes.append(request.custom_mode)
        state.mode = request.custom_mode
        heartbeat()
        response.mode_sent = True
        return response

    def arm(request, response):
        arms.append(request.value)
        if not delayed_arm:
            state.armed = request.value
        heartbeat()
        response.success = True
        return response

    node.create_service(SetMode, "/height_test/set_mode", mode)
    node.create_service(CommandBool, "/height_test/cmd/arming", arm)
    node.create_timer(0.1, heartbeat)
    fixture = HeightFixture(node, "height_test", 4.645)
    fixture.range = 0.08
    position = node.create_client(SetPosition, "/height_test/set_position")
    navigate = node.create_client(Navigate, "/height_test/navigate")
    telemetry = node.create_client(GetTelemetry, "/height_test/get_telemetry")
    ready = node.create_client(Trigger, "/simple_offboard/height_ready")
    release = node.create_client(Trigger, "/simple_offboard/release")
    attitude = node.create_client(SetAttitude, "/height_test/set_attitude")
    for service in (position, navigate, telemetry) if stock else (position, navigate, telemetry, ready):
        assert service.wait_for_service(timeout_sec=5.0), service.srv_name

    def call(service, request):
        future = service.call_async(request)
        spin_until(node, future.done, service.srv_name)
        return future.result()

    def hold():
        return call(position, SetPosition.Request(z=4.472, yaw=0.0, frame_id="map"))

    def takeoff():
        return call(navigate, Navigate.Request(z=1.0, speed=0.5, frame_id="body", auto_arm=True))

    def stopped(brake=True):
        spin_until(node, lambda: targets and not targets[-1].active, "Active target survived height fault")
        spin_for(node, 0.1)
        n = len(outputs), len(raw)
        spin_for(node, 0.25)
        assert n == (len(outputs), len(raw)), "Setpoints continued after cancellation"
        assert not poses, "Two writers could reorder the last position and the brake"
        if brake:
            assert raw[-1].coordinate_frame == PositionTarget.FRAME_LOCAL_NED
            assert raw[-1].type_mask == 0xDC7, raw[-1]
            assert not any((raw[-1].velocity.x, raw[-1].velocity.y, raw[-1].velocity.z))
            assert raw[-2].type_mask in (0x9F8, 0x5F8), "Brake was not one-shot"
        else:
            assert raw[-1].type_mask in (0x9F8, 0x5F8), "Unexpected command after loss of ownership"
        assert math.isnan(call(telemetry, GetTelemetry.Request(frame_id="navigate_target")).z)

    spin_until(node, publisher.get_subscription_count, "Missing mock state subscriber")
    spin_for(node, 0.6)
    result = hold()
    assert result.success, result.message
    spin_until(node, lambda: (poses if stock else outputs) and targets and targets[-1].active, "No hold")
    fixture.counter += 1
    fixture.z = 0.08
    if stock:
        spin_for(node, 0.15)
        poses.clear()
        spin_for(node, 0.25)
        assert len(poses) >= 2 and all(abs(p.pose.position.z - 4.472) < 1e-5 for p in poses)
        assert targets[-1].active
        print("Stock RC3 reproduced repeated stale Z, synthetic vertical error 4.392 m", flush=True)
        return

    stopped()
    assert not hold().success and not takeoff().success
    assert not modes and not arms
    print("Candidate invalidated the old target and refused queued commands", flush=True)

    def ground():
        state.mode, state.armed = "POSCTL", False
        heartbeat()
        spin_for(node, 0.2)

    def start():
        spin_until(node, lambda: call(ready, Trigger.Request()).success, "No stable ground window")
        result = takeoff()
        assert result.success, result.message
        spin_until(node, lambda: targets[-1].active and 0.1 < outputs[-1].position.z <= 1.081,
                   "Healthy body navigation did not advance")
        assert abs(targets[-1].position_in_map.z - 1.08) < 1e-4

    ground()
    fixture.range, fixture.echo = 0.03, False
    spin_for(node, 0.5)
    status = call(ready, Trigger.Request())
    assert not status.success and "near-only rangefinder sample" in status.message, status.message
    assert "missing or stale primary range" in status.message, status.message
    assert not takeoff().success
    assert not call(position, SetPosition.Request(z=1.0, auto_arm=True)).success
    fixture.range = 0.08
    spin_for(node, 2.2)
    assert not takeoff().success and not arms and not modes
    fixture.echo = True
    assert echo_cm(0.05) == 4 and echo_cm(0.08) == 7 and echo_cm(0.085) == 8
    fixture.range = 0.05
    spin_for(node, 2.2)
    assert not takeoff().success and not arms and not modes
    fixture.range = 0.085
    start()
    assert modes == ["OFFBOARD"] and arms == [True]
    fixture.echo = False
    stopped()
    fixture.echo = True
    spin_for(node, 0.5)
    assert not hold().success and not targets[-1].active
    ground()
    start()
    state.mode = "POSCTL"
    heartbeat()
    stopped(brake=False)
    count = len(raw)
    assert not takeoff().success, "Auto-arm reclaimed pilot control"
    # A horizontal-only reset during manual Position has no OFFBOARD owner.
    fixture.x = 0.25
    fixture.counter += 1
    spin_for(node, 0.4)
    assert len(raw) == count and modes == ["OFFBOARD"] * 2 and arms == [True] * 2
    fixture.counter += 1
    fixture.z = 3.33
    spin_for(node, 0.4)
    assert len(raw) == count and modes == ["OFFBOARD"] * 2 and arms == [True] * 2
    print("Ground gate, loss, return, fresh restart and manual takeover passed", flush=True)

    # A release must cancel preparation before a delayed TF can complete it.
    ground()
    fixture.z = 0.08
    spin_until(node, lambda: call(ready, Trigger.Request()).success, "No fresh window")
    previous = call(ready, Trigger.Request()).message
    static = StaticTransformBroadcaster(node)
    pending = position.call_async(SetPosition.Request(z=1.0, frame_id="late_map", auto_arm=True))
    spin_for(node, 0.1)
    assert not pending.done()
    assert call(release, Trigger.Request()).success
    transform = TransformStamped()
    transform.header.frame_id = "map"
    transform.header.stamp = node.get_clock().now().to_msg()
    transform.child_frame_id = "late_map"
    transform.transform.rotation.w = 1.0
    static.sendTransform(transform)
    spin_until(node, pending.done, "Release did not cancel TF wait")
    assert not pending.result().success and "changed" in pending.result().message
    assert len(raw) == count and len(modes) == len(arms) == 2

    # The Show arm path must not issue its final Z before an armed heartbeat.
    spin_until(node, lambda: call(ready, Trigger.Request()).success, "No ground window after release")
    assert call(ready, Trigger.Request()).message != previous
    delayed_arm = True
    change = position.call_async(SetPosition.Request(z=1.0, frame_id="map", auto_arm=True))
    spin_until(node, lambda: len(arms) == 3, "Show arm did not reach mock")
    spin_for(node, 0.15)
    assert not change.done() and len(raw) > count
    assert all(abs(p.position.z - 0.08) < 1e-5 for p in raw[count:])
    state.armed = True
    heartbeat()
    spin_until(node, change.done, "No armed confirmation")
    assert change.result().success, change.result().message
    spin_until(node, lambda: outputs[-1].position.z == 1.0, "Show position was never activated")
    count = len(raw)
    repeat = call(position, SetPosition.Request(z=1.25, frame_id="map", auto_arm=True))
    assert repeat.success and len(arms) == 3
    spin_until(node, lambda: outputs[-1].position.z == 1.25, "No repeated Show goal")
    assert all(p.position.z in (1.0, 1.25) for p in raw[count:]), "Old takeoff origin was reused"
    allow_heartbeat = False
    stopped(brake=False)
    allow_heartbeat = True
    heartbeat()
    spin_for(node, 0.5)
    assert not hold().success, "Restored heartbeat revived the old flight"

    # Dynamic references must expire even when all FCU measurements continue.
    delayed_arm = False
    ground()
    start()
    dynamic = TransformBroadcaster(node)
    registration = node.create_publisher(TransformStamped, "/vpe_publisher/registration", 10)
    transform.child_frame_id = "aruco_map"

    def refresh():
        transform.header.stamp = node.get_clock().now().to_msg()
        dynamic.sendTransform(transform)
        registration.publish(transform)

    timer = node.create_timer(0.05, refresh)
    spin_for(node, 0.2)
    result = call(position, SetPosition.Request(z=1.0, frame_id="aruco_map"))
    assert result.success, result.message
    timer.cancel()
    stopped()
    assert not hold().success
    # Show's existing emergency path uses direct attitude without auto_arm.
    # Its availability must not restore motion in a lost coordinate system.
    assert not call(attitude, SetAttitude.Request(frame_id="map", auto_arm=True)).success
    assert call(attitude, SetAttitude.Request(frame_id="map", auto_arm=False)).success
    assert not hold().success
    assert call(release, Trigger.Request()).success
    assert not takeoff().success
    print("Release, Show prestream, heartbeat latch and dynamic TF expiry passed", flush=True)


def main():
    isolated()
    parser = argparse.ArgumentParser()
    parser.add_argument("--stock", action="store_true")
    args = parser.parse_args()
    name = "stock_offboard" if args.stock else "simple_offboard"
    executable = Path(get_package_prefix("clover_core")) / "lib/clover_core" / name
    rclpy.init()
    node = rclpy.create_node("height_replay")
    child = subprocess.Popen([str(executable), "--ros-args", "-r", "__ns:=/height_test",
                              "-p", "mavros:=height_test"], start_new_session=True)
    try:
        exercise(node, args.stock)
    finally:
        stop_component(child)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
