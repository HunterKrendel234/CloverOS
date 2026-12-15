"""Run both Jazzy components on a known board and duplicate off-map markers."""

from contextlib import ExitStack
import os
from pathlib import Path
import signal
import subprocess
import time

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import get_package_prefix
from composition_interfaces.srv import LoadNode
from rcl_interfaces.srv import SetParametersAtomically
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data

from clover_msgs.msg import MarkerArray
from clover_msgs.srv import SetMarkers
from geometry_msgs.msg import PoseWithCovarianceStamped
from sensor_msgs.msg import CameraInfo, Image
from tf2_msgs.msg import TFMessage
from visualization_msgs.msg import Marker, MarkerArray as Visualization


def stop(child):
    if child.poll() is None:
        os.killpg(child.pid, signal.SIGINT)
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()


def request(node, service, topic, message):
    client = node.create_client(service, topic)
    try:
        assert client.wait_for_service(timeout_sec=10), topic
        future = client.call_async(message)
        # Loading the first component also loads the OpenCV shared libraries.
        rclpy.spin_until_future_complete(node, future, timeout_sec=25 if service is LoadNode else 8)
        assert future.done(), topic
        return future.result()
    finally:
        node.destroy_client(client)


def configure(node, name, **updates):
    payload = SetParametersAtomically.Request()
    payload.parameters = [Parameter(key, value=value).to_parameter_msg()
                          for key, value in updates.items()]
    return request(node, SetParametersAtomically,
                   f"/{name}/set_parameters_atomically", payload).result.successful


def test_detector_map(tmp_path, monkeypatch):
    # Keep test-only frames and camera topics separate from the caller's ROS graph.
    monkeypatch.setenv("ROS_DOMAIN_ID", str(30 + os.getpid() % 60))
    monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
    board = tmp_path / "map.txt"
    board.write_text(
        "  # id length x y\n\n1 0.30 0.25 0.10 # missing z, yaw, pitch and roll\n"
        "1 0.01 0 0\n250 0.35 0 0\n2 0.22\n", encoding="utf-8")
    with ExitStack() as cleanup:
        rclpy.init(args=[])
        cleanup.callback(rclpy.shutdown)
        node = rclpy.create_node("aruco_test")
        cleanup.callback(node.destroy_node)
        executable = Path(get_package_prefix("rclcpp_components")) / "lib/rclcpp_components/component_container_mt"
        child = subprocess.Popen(
            [str(executable), "--ros-args", "-r", "__node:=aruco_test_container"],
            start_new_session=True)
        cleanup.callback(stop, child)
        for component, params in [
            ("ArucoMapNode", {"map": str(board), "frame_id": "aruco_map_detected",
                              "markers_parent_frame": "aruco_map", "markers_child_frame_prefix": "aruco_",
                              "put_markers_count_to_covariance": True}),
            ("ArucoDetectNode", {"use_map_markers": True, "length_override.3": 0.15}),
        ]:
            load = LoadNode.Request(package_name="aruco_pose", plugin_name=f"aruco_pose::{component}")
            load.parameters = [Parameter(name, value=value).to_parameter_msg()
                               for name, value in params.items()]
            load.extra_arguments = [Parameter("use_intra_process_comms", value=True).to_parameter_msg()]
            response = request(node, LoadNode, "/aruco_test_container/_container/load_node", load)
            assert response.success, response.error_message

        image_pub = node.create_publisher(Image, "/main_camera/image_raw", qos_profile_sensor_data)
        info_pub = node.create_publisher(CameraInfo, "/main_camera/camera_info", qos_profile_sensor_data)
        markers, poses, fixed, dynamic = [], [], [], []
        overlay, board_overlay, visual, board_visual = [], [], [], []
        retained = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        for msg, topic, data, qos in [
            (MarkerArray, "/aruco_detect/markers", markers, qos_profile_sensor_data),
            (Image, "/aruco_detect/debug", overlay, qos_profile_sensor_data),
            (Image, "/aruco_map/debug", board_overlay, qos_profile_sensor_data),
            (Visualization, "/aruco_detect/visualization", visual, 10),
            (Visualization, "/aruco_map/visualization", board_visual, retained),
            (PoseWithCovarianceStamped, "/aruco_map/pose", poses, qos_profile_sensor_data),
            (TFMessage, "/tf_static", fixed, retained),
            (TFMessage, "/tf", dynamic, qos_profile_sensor_data),
        ]:
            node.create_subscription(msg, topic, data.append, qos)

        aruco = cv2.aruco
        dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_250)
        render = aruco.generateImageMarker if hasattr(aruco, "generateImageMarker") else aruco.drawMarker
        pixels = np.full((480, 640), 255, np.uint8)
        for x, marker_id in [(320, 1), (120, 3), (520, 3)]:
            pixels[190:291, x - 50:x + 51] = render(dictionary, marker_id, 101)
        image = Image(width=640, height=480, encoding="mono8", step=640, data=pixels.tobytes())
        image.header.frame_id = "main_camera_optical"
        info = CameraInfo(width=640, height=480, distortion_model="plumb_bob")
        info.header.frame_id = image.header.frame_id
        info.k = [500.0, 0.0, 320.0, 0.0, 500.0, 240.0, 0.0, 0.0, 1.0]
        info.d = [0.0] * 5

        def spin(seconds):
            until = time.monotonic() + seconds
            while time.monotonic() < until:
                assert child.poll() is None
                rclpy.spin_once(node, timeout_sec=0.02)

        deadline = time.monotonic() + 25
        while not (fixed and board_visual and image_pub.get_subscription_count() == 2
                   and info_pub.get_subscription_count() == 2):
            assert time.monotonic() < deadline, "Camera or map discovery failed"
            spin(0.1)
        assert len(board_visual[0].markers) == 1
        assert board_visual[0].markers[0].header.frame_id == "aruco_map_detected"
        assert board_visual[0].markers[0].type == Marker.CUBE
        static_marker = fixed[0].transforms[0]
        assert static_marker.header.frame_id == "aruco_map"
        assert static_marker.child_frame_id == "aruco_1"
        assert static_marker.transform.translation.x == 0.25

        # No detection may pair this image with stale intrinsics.
        info.header.stamp.sec = 1
        image.header.stamp.sec = 2
        info_pub.publish(info)
        image_pub.publish(image)
        spin(0.3)
        assert not markers and not poses
        for stamp in range(3, 60):
            info.header.stamp.sec = image.header.stamp.sec = stamp
            if stamp % 2:
                image_pub.publish(image)
                info_pub.publish(info)
            else:
                info_pub.publish(info)
                image_pub.publish(image)
            spin(0.12)
            if (poses and markers and overlay and board_overlay and visual and
                    {"aruco_3", "aruco_map_detected"}.issubset(
                        {t.child_frame_id for msg in dynamic for t in msg.transforms})):
                break
        assert markers and poses and overlay and board_overlay and visual
        assert overlay[-1].encoding == board_overlay[-1].encoding == "bgr8"
        assert len(visual[-1].markers) == 7
        assert visual[-1].markers[0].action == Marker.DELETEALL
        assert sorted(m.id for m in markers[-1].markers) == [1, 3, 3]
        for marker in markers[-1].markers:
            expected_length = 0.30 if marker.id == 1 else 0.15
            assert abs(marker.length - expected_length) < 1e-5
            assert abs(marker.pose.position.z - 5 * expected_length) < 0.025
        assert poses[-1].header.frame_id == "main_camera_optical"
        assert poses[-1].header.stamp.sec >= 3
        assert poses[-1].pose.covariance[0] == 1.0
        origin = poses[-1].pose.pose.position
        assert abs(origin.x + 0.25) < 0.01 and abs(origin.y - 0.10) < 0.01
        assert abs(origin.z - 1.5) < 0.025
        children_seen = set()
        for message in dynamic:
            frames = [t.child_frame_id for t in message.transforms]
            assert len(frames) == len(set(frames))
            for transform in message.transforms:
                assert transform.header.frame_id == "main_camera_optical"
                assert transform.header.stamp.sec >= 3
                children_seen.add(transform.child_frame_id)
        assert children_seen == {"aruco_3", "aruco_map_detected"}

        assert not configure(node, "aruco_detect", length=0.25, corner_refinement_method=9)
        assert configure(node, "aruco_detect", corner_refinement_method=1)
        override = SetMarkers.Request()
        override.markers = [next(m for m in markers[-1].markers if m.id == 1)]
        override.markers[0].length = 0.20
        assert request(node, SetMarkers, "/aruco_detect/set_length_override", override).success
        # A marker override changes only the individual pose, never map geometry.
        markers.clear()
        poses.clear()
        for stamp in range(60, 75):
            image.header.stamp.sec = info.header.stamp.sec = stamp
            info_pub.publish(info)
            image_pub.publish(image)
            spin(0.12)
            if poses and markers and min(poses[-1].header.stamp.sec, markers[-1].header.stamp.sec) >= 60:
                break
        assert poses and markers
        assert min(poses[-1].header.stamp.sec, markers[-1].header.stamp.sec) >= 60
        assert abs(poses[-1].pose.pose.position.z - 1.5) < 0.025
        observed = next(m for m in markers[-1].markers if m.id == 1)
        assert abs(observed.pose.position.z - 1.0) < 0.025
        # Invalid first tokens invalidate the entire map, as in v0.24.
        malformed = tmp_path / "malformed.txt"
        malformed.write_text("1 0.30 0 0\ninvalid\n", encoding="utf-8")
        assert configure(node, "aruco_map", map=str(malformed), image_axis=False)
        spin(0.2)
        assert not board_visual[-1].markers
