"""Check runtime ArUco detection and debug rates with a loopback-only image source."""

from contextlib import ExitStack
import math
import socket
import time

from clover_msgs.msg import MarkerArray
from rcl_interfaces.srv import GetParameters, SetParametersAtomically
import rclpy
from rclpy.parameter import Parameter, parameter_value_to_python
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from check_graph import component_container, spin_for, spin_until


def load_detector(node, cleanup):
    load = component_container(node, cleanup, "test_aruco_fps")
    load("aruco_pose", "ArucoDetectNode", {
        "image_topic": "/fps_test/image", "camera_info_topic": "/fps_test/info",
        "send_tf": False, "estimate_poses": False, "use_map_markers": False,
        "max_fps": 15.0, "debug_fps": 10.0,
    }, intra_process=True, remaps=["/aruco_detect/markers:=/fps_test/markers",
                                  "/aruco_detect/debug:=/fps_test/debug"])


def stamp(message):
    value = message.header.stamp
    return value.sec * 10**9 + value.nanosec


def check_aruco_fps(node):
    set_client = node.create_client(SetParametersAtomically, "/aruco_detect/set_parameters_atomically")
    get_client = node.create_client(GetParameters, "/aruco_detect/get_parameters")
    for client in (set_client, get_client):
        assert client.wait_for_service(timeout_sec=5.0), "Detector parameter service unavailable"

    def update(accepted=True, **values):
        params = [Parameter(name, value=value).to_parameter_msg() for name, value in values.items()]
        future = set_client.call_async(SetParametersAtomically.Request(parameters=params))
        spin_until(node, future.done, "Detector parameter update timed out")
        result = future.result().result
        assert result.successful == accepted, (values, result.reason)

    qos = qos_profile_sensor_data
    images = node.create_publisher(Image, "/fps_test/image", qos)
    calibration = node.create_publisher(CameraInfo, "/fps_test/info", qos)
    attempts, debug = set(), set()
    node.create_subscription(MarkerArray, "/fps_test/markers", lambda msg: attempts.add(stamp(msg)), qos)
    node.create_subscription(Image, "/fps_test/debug", lambda msg: debug.add(stamp(msg)), qos)
    spin_until(node, lambda: images.get_subscription_count() and calibration.get_subscription_count()
               and node.count_publishers("/fps_test/markers") and node.count_publishers("/fps_test/debug"),
               "Synthetic inputs or detector outputs did not match")
    image = Image(width=128, height=96, encoding="mono8", step=128, data=bytes([255]) * (128 * 96))
    image.header.frame_id = "synthetic_camera"
    info = CameraInfo(width=image.width, height=image.height)
    info.header.frame_id = image.header.frame_id
    for _ in range(3):
        info.header.stamp = node.get_clock().now().to_msg()
        calibration.publish(info)
        spin_for(node, 0.05)

    def measure(limit, debug_limit):
        # Feed faster than either limit. Skip missed slots instead of publishing a burst.
        source_hz, seconds = 60, 2.5
        attempts.clear()
        debug.clear()
        sent = set()
        start = time.monotonic()
        index = 0
        while index < source_hz * seconds:
            spin_for(node, start + index / source_hz - time.monotonic())
            elapsed = time.monotonic() - start
            if elapsed >= seconds:
                break
            image.header.stamp = node.get_clock().now().to_msg()
            sent.add(stamp(image))
            images.publish(image)
            index = max(index + 1, int(elapsed * source_hz) + 1)
        spin_for(node, 0.2)
        assert len(sent) >= 0.8 * source_hz * seconds, "Insufficient synthetic input rate"
        assert attempts <= sent and debug <= sent, "Unexpected capture outside measurement window"
        rate, debug_rate = len(attempts) / seconds, len(debug) / seconds
        print(f"max_fps={limit:g}, debug_fps={debug_limit:g}, measured {rate:.1f} and {debug_rate:.1f} Hz",
              flush=True)
        if limit:
            assert abs(rate - limit) <= limit * 0.2, f"cadence mismatch at {limit:g} Hz, measured {rate:.1f} Hz"
        else:
            assert len(attempts) >= 0.85 * len(sent), "Zero must remove the detection limit"
        assert abs(debug_rate - debug_limit) <= debug_limit * 0.25, (debug_rate, debug_limit)

    measure(15, 10)
    update(max_fps=30.0, debug_fps=5.0)
    measure(30, 5)
    update(max_fps=15.0, debug_fps=10.0)
    # A rejected transaction must leave both stored and effective limits intact.
    for invalid in ({"max_fps": -1.0}, {"max_fps": math.nan}, {"debug_fps": 0.0},
                    {"debug_fps": math.inf}, {"enabled": False, "max_fps": 1.0, "length": -1.0}):
        update(False, **invalid)
    names = ["enabled", "max_fps", "debug_fps", "length"]
    future = get_client.call_async(GetParameters.Request(names=names))
    spin_until(node, future.done, "Detector parameter read timed out")
    actual = [parameter_value_to_python(value) for value in future.result().values]
    assert actual == [True, 15.0, 10.0, 0.22], actual
    measure(15, 10)
    update(max_fps=0.0)
    measure(0, 10)


def main():
    if not __debug__ or {name for _, name in socket.if_nameindex()} != {"lo"}:
        raise RuntimeError("Run with assertions enabled in a loopback-only network namespace")
    rclpy.init(args=[])
    with ExitStack() as cleanup:
        cleanup.callback(rclpy.try_shutdown)
        node = rclpy.create_node("clover_aruco_fps_test")
        cleanup.callback(node.destroy_node)
        load_detector(node, cleanup)
        check_aruco_fps(node)


if __name__ == "__main__":
    main()
