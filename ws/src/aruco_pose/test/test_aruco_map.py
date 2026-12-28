"""Feed synthetic observations of a 10 by 12 marker grid to the map component."""

import math
from pathlib import Path
import subprocess
import time
import unittest

from ament_index_python.packages import get_package_prefix
from clover_msgs.msg import Marker, MarkerArray
from composition_interfaces.srv import LoadNode
import cv2
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_msgs.msg import TFMessage


class ArucoMapTest(unittest.TestCase):
    def start(self, **params):
        rclpy.init()
        self.addCleanup(rclpy.shutdown)
        self.node = rclpy.create_node("test_aruco_map")
        self.addCleanup(self.node.destroy_node)
        prefix = Path(get_package_prefix("rclcpp_components"))
        self.process = subprocess.Popen([
            prefix / "lib/rclcpp_components/component_container",
            "--ros-args", "-r", "__node:=map_test_container",
        ])
        self.addCleanup(self.process.wait, timeout=5)
        self.addCleanup(self.process.terminate)
        loader = self.node.create_client(LoadNode, "/map_test_container/_container/load_node")
        self.assertTrue(loader.wait_for_service(timeout_sec=15))
        params.update(type="gridboard", markers_x=10, markers_y=12, markers_side=0.18,
                      markers_sep_x=0.32, markers_sep_y=0.32, put_markers_count_to_covariance=True)
        future = loader.call_async(LoadNode.Request(
            package_name="aruco_pose", plugin_name="aruco_pose::ArucoMapNode",
            parameters=[Parameter(k, value=v).to_parameter_msg() for k, v in params.items()]))
        self.wait_until(future.done)
        self.assertTrue(future.result().success, str(future.result()))

        self.images = self.node.create_publisher(Image, "/main_camera/image_raw", 1)
        self.infos = self.node.create_publisher(CameraInfo, "/main_camera/camera_info", 1)
        self.markers = self.node.create_publisher(MarkerArray, "/aruco_detect/markers", 1)
        self.poses, self.transforms, self.debug = [], [], []
        pose = self.node.create_subscription(PoseWithCovarianceStamped, "/aruco_map/pose",
                                             self.poses.append, qos_profile_sensor_data)
        tf = self.node.create_subscription(TFMessage, "/tf", self.transforms.append, 10)
        debug = self.node.create_subscription(Image, "/aruco_map/debug", self.debug.append,
                                              qos_profile_sensor_data)
        self.wait_until(lambda: all(p.get_subscription_count() for p in (self.images, self.infos, self.markers))
                        and all(s.get_publisher_count() for s in (pose, tf, debug)))

    def wait_until(self, predicate):
        deadline = time.monotonic() + 10
        while not predicate():
            self.assertIsNone(self.process.poll())
            self.assertLess(time.monotonic(), deadline, "Missing map component response")
            rclpy.spin_once(self.node, timeout_sec=0.05)

    def frame(self, ids, expected, *, wrong_id=False, deform=False, info=None, stamp=None,
              noise_px=0.1, seed=42, edge_error_px=0.0, max_distance=0.02, max_angle_deg=1.0):
        if info is None:
            info = CameraInfo(width=320, height=240)
            info.k = [240., 0., 160., 0., 240., 120., 0., 0., 1.]
        info.header.stamp = (stamp or self.node.get_clock().now()).to_msg()
        info.header.frame_id = "camera"
        distortion = np.asarray(info.d) if info.d else None
        image = Image(header=info.header, width=320, height=240, encoding="mono8",
                      step=320, data=bytes(320 * 240))
        detections = MarkerArray(header=info.header)
        # Downward camera, with a nonzero heading and an off-center map origin.
        q = np.array([math.cos(0.11), -math.sin(0.11), 0., 0.])
        rotation = q[:3] * math.pi
        translation = np.array([-0.45, 0.33, 1.7])
        square = np.array([[-1., 1., 0.], [1., 1., 0.], [1., -1., 0.], [-1., -1., 0.]])
        rng = np.random.default_rng(seed)
        for i in ids:
            corners = 0.09 * square + [0.5 * (i % 10), 0.5 * (11 - i // 10), 0.]
            pixels, _ = cv2.projectPoints(corners, rotation, translation, info.k.reshape(3, 3), distortion)
            if wrong_id:
                pixels += rng.normal(0.0, noise_px, size=pixels.shape)
            if deform:
                pixels[0, 0] += [35., 30.]
            if i == ids[-1] and edge_error_px:
                # Alternate directions so a translation cannot absorb the corner errors.
                pixels[:, 0, 0] += edge_error_px * np.array([1., -1., 1., -1.])
            marker = Marker(id=i, length=0.18)
            for corner, (x, y) in zip((marker.c1, marker.c2, marker.c3, marker.c4), pixels[:, 0]):
                corner.x, corner.y = float(x), float(y)
            detections.markers.append(marker)
        if wrong_id:
            detections.markers[-1].id = 9  # A real map ID on the opposite side of the grid.

        self.poses.clear()
        self.transforms.clear()
        self.debug.clear()
        self.images.publish(image)
        self.infos.publish(info)
        self.markers.publish(detections)
        # Debug images are also emitted for processed frames with no valid pose.
        self.wait_until(lambda: self.debug)
        self.assertEqual(self.debug[-1].header.stamp, info.header.stamp)
        if not expected:
            rclpy.spin_once(self.node, timeout_sec=0.1)
            self.assertFalse(self.poses)
            self.assertFalse(self.transforms)
            return
        self.wait_until(lambda: self.poses and self.transforms)
        self.assertEqual(self.poses[-1].header.stamp, info.header.stamp)
        self.assertEqual(self.transforms[-1].transforms[0].header.stamp, info.header.stamp)
        self.assertEqual(self.poses[-1].pose.covariance[0], expected)
        if deform:
            return  # With filtering disabled only publication is expected for a distorted square.
        pose = self.poses[-1].pose.pose
        p, r = pose.position, pose.orientation
        distance = np.linalg.norm([p.x, p.y, p.z] - translation)
        angle = 2 * math.acos(min(1., abs(np.dot(q, [r.x, r.y, r.z, r.w]))))
        self.assertLess(distance, max_distance)
        self.assertLess(math.degrees(angle), max_angle_deg)

    def test_recent_vertical_without_waiting(self):
        # A frozen ROS clock prevents a timed TF wait from ever reaching its deadline.
        self.start(known_vertical="map", use_sim_time=True)
        publisher = self.node.create_publisher(TFMessage, "/tf", 1)
        self.wait_until(lambda: publisher.get_subscription_count() >= 2)
        stamp = Time(seconds=10)
        vertical = TransformStamped(child_frame_id="camera")
        vertical.header.frame_id = "map"
        vertical.header.stamp = stamp.to_msg()
        tilt = 0.01
        vertical.transform.rotation.x = math.cos(tilt / 2)
        vertical.transform.rotation.w = math.sin(tilt / 2)

        def normal_y(age_ms):
            camera_stamp = stamp + Duration(nanoseconds=age_ms * 1_000_000)
            self.frame([100, 101, 110, 111], 4, stamp=camera_stamp)
            q = self.poses[-1].pose.pose.orientation
            # The board normal is independent of heading. PnP alone gives zero tilt.
            return 2 * (q.y * q.z - q.w * q.x)

        def vertical_ready():
            self.transforms.clear()
            publisher.publish(TFMessage(transforms=[vertical]))
            self.wait_until(lambda: self.transforms)  # Consume our own TF before the board TF.
            return math.isclose(normal_y(0), math.sin(tilt), abs_tol=1e-5)

        # Confirm delivery to the component's TF listener with an exact-stamp observation.
        self.wait_until(vertical_ready)
        for age_ms in (16, 500, 501, -500, -501):
            with self.subTest(age_ms=age_ms):
                expected = math.sin(tilt) if abs(age_ms) <= 500 else 0.0
                self.assertAlmostEqual(normal_y(age_ms), expected, places=5)

    def test_wrong_id_and_inlier_centroid(self):
        self.start(known_vertical="camera", flip_vertical=True, min_markers=4)
        self.frame([100, 101, 110, 111, 112], 5)
        self.frame([100, 101, 110, 111, 112], 4, wrong_id=True)
        self.frame([100, 101, 110, 111], 0, wrong_id=True)

    def test_fisheye_recovers_noisy_marker_and_rejects_wrong_id(self):
        self.start(min_markers=6)
        # fisheye_cam_960x720.yaml scaled to 320x240. Distortion stays unchanged.
        info = CameraInfo(width=320, height=240, distortion_model="rational_polynomial")
        info.k = [166.24, 0., 160., 0., 166.59, 120., 0., 0., 1.]
        info.d = [0.215356885, -0.117472846, -0.000306197672, -0.000109444025,
                  -0.00453657258, 0.573090623, -0.127574577, -0.0286125589]
        # RANSAC must retain the six noisy inliers and exclude the false map ID.
        self.frame([90, 91, 92, 110, 111, 112, 101], 6, wrong_id=True, info=info,
                   noise_px=1.0, seed=6, max_distance=0.05, max_angle_deg=2.0)

    def test_default_filter_and_single_marker_rms(self):
        self.start()
        self.frame([100, 101, 110, 111], 4, edge_error_px=4.5)
        self.frame([100, 101, 110, 111], 3, edge_error_px=5.5)
        self.frame([100, 101, 110, 111], 3, wrong_id=True)
        self.frame([110], 1)
        self.frame([110], 0, deform=True)

    def test_disabled_reprojection_filter(self):
        self.start(max_reprojection_error=0.0)
        self.frame([110], 1, deform=True)
