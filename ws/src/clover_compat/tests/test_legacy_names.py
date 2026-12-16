"""Compatibility checks for graph names, sensor queues and the historical service module."""

import unittest
from unittest.mock import Mock, patch

import rospy


class SensorQueueTests(unittest.TestCase):
    def setUp(self):
        self.node = Mock(spec=["get_publishers_info_by_topic"])
        self.node.get_publishers_info_by_topic.return_value = []

    def test_camera_queue_before_discovery(self):
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, ReliabilityPolicy, qos_profile_sensor_data

        original_depth = qos_profile_sensor_data.depth
        raw = rospy._qos_for_subscriber(self.node, "/main_camera/image_raw", 1)
        preview = rospy._qos_for_subscriber(self.node, "/main_camera/image_raw_throttled", 3)
        if (raw.depth, preview.depth) != (1, 3):
            self.fail("Camera queue_size ignored before publisher discovery")
        for profile in (raw, preview):
            self.assertIsNot(profile, qos_profile_sensor_data)
            self.assertEqual(profile.history, HistoryPolicy.KEEP_LAST)
            self.assertEqual(profile.reliability, ReliabilityPolicy.BEST_EFFORT)
            self.assertEqual(profile.durability, DurabilityPolicy.VOLATILE)
        self.assertEqual(qos_profile_sensor_data.depth, original_depth)

    def test_sensor_queue_on_discovery_error(self):
        self.node.get_publishers_info_by_topic.side_effect = RuntimeError("Graph unavailable")
        for topic in ("/main_camera/image_raw", "/optical_flow/preview"):
            with self.subTest(topic=topic):
                profile = rospy._qos_for_subscriber(self.node, topic, 2)
                self.assertEqual(profile.depth, 2)
                self.node.get_publishers_info_by_topic.assert_called_with(topic)

    def test_discovered_camera_preserves_offered_policies(self):
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

        offer = QoSProfile(depth=8, reliability=ReliabilityPolicy.RELIABLE,
                           durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.node.get_publishers_info_by_topic.return_value = [Mock(qos_profile=offer)]
        profile = rospy._qos_for_subscriber(self.node, "/main_camera/image_raw", 1)
        self.assertEqual(profile.depth, 1)
        self.assertEqual(profile.reliability, offer.reliability)
        self.assertEqual(profile.durability, offer.durability)
        self.assertEqual(offer.depth, 8)

    def test_default_and_mavros_fallback_unchanged(self):
        from rclpy.qos import qos_profile_sensor_data

        for topic, size in (("/main_camera/image_raw", None), ("/main_camera/image_raw", 0),
                            ("/mavros/compat_probe", 1)):
            with self.subTest(topic=topic, size=size):
                profile = rospy._qos_for_subscriber(self.node, topic, size)
                self.assertIs(profile, qos_profile_sensor_data)


class LegacyNameTests(unittest.TestCase):
    def test_camera_imports_and_projection(self):
        from cv_bridge import CvBridge
        from image_geometry import PinholeCameraModel
        from sensor_msgs.msg import CameraInfo, Image

        data = Image(width=2, height=1, encoding="mono8", step=2, data=bytes([7, 91]))
        self.assertEqual(CvBridge().imgmsg_to_cv2(data, "mono8").tolist(), [[7, 91]])
        info = CameraInfo(width=320, height=200, distortion_model="plumb_bob")
        info.d = [0.0] * 5
        info.k = [200.0, 0.0, 160.0, 0.0, 200.0, 100.0, 0.0, 0.0, 1.0]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [200.0, 0.0, 160.0, 0.0, 0.0, 200.0, 100.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        model = PinholeCameraModel()
        model.fromCameraInfo(info)
        x, y, z = model.projectPixelTo3dRay(model.rectifyPoint((180.0, 100.0)))
        self.assertAlmostEqual(x / z, 0.1, places=5)
        self.assertAlmostEqual(y / z, 0.0, places=5)

    def test_private_names_follow_current_node(self):
        with patch.object(rospy.RUNTIME, "ensure_node") as current:
            for prefix in ("/image_test", "/demo/image_test_2345"):
                current.return_value.get_fully_qualified_name.return_value = prefix
                for resolve in (rospy._normalize_topic, rospy._normalize_service):
                    self.assertEqual(resolve("~output"), prefix + "/output")
                    self.assertEqual(resolve("~/preview/output"), prefix + "/preview/output")
                    self.assertEqual(resolve("~"), prefix)
                self.assertEqual(rospy._normalize_topic("~mavlink/from"), prefix + "/mavlink/from")

    def test_public_names_keep_existing_mapping(self):
        with patch.object(rospy.RUNTIME, "ensure_node") as current:
            self.assertEqual(rospy._normalize_service("/get_telemetry"), "/get_telemetry")
            self.assertEqual(rospy._normalize_service("led/set_effect"), "/led/set_effect")
            self.assertEqual(rospy._normalize_topic("/main_camera/image_raw"), "/main_camera/image_raw")
            self.assertEqual(rospy._normalize_topic("mavlink/from"), "/uas1/mavlink_source")
            current.assert_not_called()

    def test_legacy_service_identity(self):
        from clever import srv as historical
        from clover import srv as current

        self.assertIn("GetTelemetry", historical.__all__)
        self.assertIn("SetLEDEffect", historical.__all__)
        self.assertEqual(set(historical.__all__), set(current.__all__))
        for name in current.__all__:
            with self.subTest(service=name):
                self.assertIs(getattr(historical, name), getattr(current, name))
