"""Tests for map rendering, alert rules, and websocket payload formatting."""

from __future__ import annotations

import asyncio
from concurrent.futures import Future
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch
import threading

from aiohttp.test_utils import TestClient, TestServer

try:
    import rclpy
except ModuleNotFoundError as exc:
    if exc.name != "rclpy":
        raise
    rclpy = None

if rclpy is not None:
    from geometry_msgs.msg import PoseStamped, TransformStamped
    from mavros_msgs.msg import ManualControl, StatusText
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Imu, Range
    from tf2_msgs.msg import TFMessage

    from clover_web.ros_node import DashboardNode

from clover_web.backend import build_status_payload, create_app, critical_alerts
from clover_web.critical import (
    CriticalErrorStore,
    hardware_alert,
    is_critical_statustext,
    sensor_timeout_alerts,
)
from clover_web.map_data import apply_live_markers, compute_map_image_bounds, load_map_info, parse_map_text, render_map_svg
from clover_web.telemetry import range_reading_status, status_payload
from clover_web.transforms import FrameTransforms, quaternion_to_euler


@unittest.skipIf(rclpy is None, "ROS 2 Jazzy required")
class AttitudeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.now = 10.0
        clock = patch("clover_web.ros_node.time", SimpleNamespace(monotonic=lambda: self.now, time=lambda: 0.0))
        clock.start()
        self.addCleanup(clock.stop)
        rclpy.init()
        self.addCleanup(rclpy.shutdown)
        self.node = DashboardNode()
        self.addCleanup(self.node.destroy_node)

    def publish_imu_attitude(self) -> None:
        imu = Imu()
        s, c = math.sin(math.pi / 12), math.cos(math.pi / 12)
        imu.orientation.x = imu.orientation.z = s * c * c - c * s * s
        imu.orientation.y = c * s * c + s * c * s
        imu.orientation.w = c**3 + s**3
        self.node._on_imu(imu)

    def telemetry(self) -> dict:
        return self.node.pose_snapshot(aruco_map_enabled=False)

    def assert_imu_attitude(self, telemetry: dict) -> None:
        for angle in quaternion_to_euler(telemetry["quaternion"]):
            self.assertAlmostEqual(angle, math.pi / 6)

    def test_imu_supplies_attitude_without_local_pose(self) -> None:
        self.publish_imu_attitude()
        telemetry = self.telemetry()
        self.assert_imu_attitude(telemetry)
        self.assertEqual(telemetry["position"], (0.0, 0.0, 0.0))

    def test_view_cleanup_keeps_safety_subscriptions_and_discards_old_attitude(self) -> None:
        topics = {"pose", "imu", "velocity", "tf", "camera"}
        visualization, calibration = object(), object()
        self.assertFalse(self.node._view_subscriptions)
        self.node.set_view_topics(visualization, frozenset(topics))
        self.node.set_view_topics(calibration, frozenset({"pose", "imu"}))
        self.node._sync_subscriptions()
        self.assertEqual(set(self.node._view_subscriptions), topics)

        self.node._on_fcu_state(SimpleNamespace(connected=True, armed=False))
        self.node._on_manual_control(ManualControl(buttons=1 << 12))
        self.node._on_statustext(StatusText(severity=3, text="Preflight Fail: Compass"))
        self.publish_imu_attitude()
        self.node.set_view_topics(visualization, frozenset())
        self.node._sync_subscriptions()
        self.assertEqual(set(self.node._view_subscriptions), {"pose", "imu"})
        self.assert_imu_attitude(self.telemetry())

        self.node.set_view_topics(calibration, frozenset())
        self.node._sync_subscriptions()
        self.assertFalse(self.node._view_subscriptions)
        self.assertIsNone(self.telemetry()["quaternion"])
        snapshot = self.node.snapshot(include_topics=False)
        self.assertTrue(snapshot["fcu"]["kill_switch"])
        self.assertEqual(len(snapshot["transient_errors"]), 1)

    def test_camera_fault_survives_view_exit_and_clears_after_frames_return(self) -> None:
        client = object()
        self.node._camera_publisher_present = True
        self.node._on_fcu_state(SimpleNamespace(connected=True, armed=False))
        self.node._on_range(Range(range=0.75, min_range=0.0, max_range=4.0))
        self.assertFalse(self.node.snapshot(include_topics=False)["starting"])
        self.node.set_view_topics(client, frozenset({"camera"}))
        self.node._sync_subscriptions()
        self.node._on_camera(None)
        self.now += 3.1
        self.node.snapshot(include_topics=False)
        self.now += 3.1
        self.node.set_view_topics(client, frozenset())
        self.node._sync_subscriptions()

        def camera_fault():
            return any(alert["code"] == "camera_lost"
                       for alert in self.node.snapshot(include_topics=False)["persistent_errors"])

        self.assertTrue(camera_fault())
        self.node.set_view_topics(client, frozenset({"camera"}))
        self.node._sync_subscriptions()
        self.node._on_camera(None)
        self.assertTrue(camera_fault())
        self.now += 1.1
        self.assertFalse(camera_fault())

    def test_topic_preview_expires_without_another_http_request(self) -> None:
        topic = "/preview_test"
        with patch.object(self.node, "get_topic_names_and_types", return_value=[(topic, ["std_msgs/msg/String"])]):
            self.assertEqual(self.node.topic_preview(topic)["type"], "std_msgs/msg/String")
            self.node._sync_subscriptions()
            self.assertIn(topic, [sub.topic_name for sub in self.node.subscriptions])
            self.now += 2.0
            self.node.topic_preview(topic)
            self.now += 2.0
            self.node._monitor_health()
            self.assertIn(topic, [sub.topic_name for sub in self.node.subscriptions])
            self.now += 1.1
            self.node._monitor_health()
            self.assertNotIn(topic, [sub.topic_name for sub in self.node.subscriptions])

    def test_live_fcu_armed_updates_calibration_snapshot(self) -> None:
        self.node._on_fcu_state(SimpleNamespace(connected=True, armed=True))
        snap = self.node.snapshot(include_topics=False)
        self.assertTrue(snap["fcu"]["connected"])
        self.assertTrue(snap["fcu"]["armed"])
        self.assertTrue(snap["calibration"]["armed"])
        self.assertEqual(snap["calibration"]["state"], "armed")

        self.node._calibration["state"] = "armed"
        self.node._on_fcu_state(SimpleNamespace(connected=True, armed=False))
        snap = self.node.snapshot(include_topics=False)
        self.assertFalse(snap["calibration"]["armed"])
        self.assertEqual(snap["calibration"]["state"], "idle")

    def test_raw_calibration_reuses_fcu_and_led_without_tf(self) -> None:
        topics = [sub.topic_name for sub in self.node.subscriptions]
        self.assertIn("/mavros/state", topics)
        self.assertIn("/led/state", topics)
        self.node.set_view_topics(object(), frozenset({"pose", "imu"}))
        self.node._sync_subscriptions()
        led = {"effect": "fill", "r": 30, "g": 180, "b": 70, "active": True}
        self.node._on_led(SimpleNamespace(**led))
        self.node._on_fcu_state(SimpleNamespace(connected=True, armed=True))
        self.publish_imu_attitude()

        def calibration():
            return self.node.pose_snapshot(aruco_map_enabled=True, raw=True, attitude_only=True)

        sample = calibration()
        self.assertEqual(set(sample), {"sample_time", "pose", "imu", "armed", "led"})
        self.assertTrue(sample["armed"])
        self.assertEqual(sample["led"], led)
        full = self.node.pose_snapshot(aruco_map_enabled=True, raw=True)
        self.assertEqual({key: full[key] for key in sample}, sample)
        self.now += 3.1
        self.assertFalse(calibration()["armed"], "Stale FCU data must stop the motors")
        self.assertCountEqual(
            [sub.topic_name for sub in self.node.subscriptions],
            [*topics, "/mavros/local_position/pose", "/mavros/imu/data"],
        )

    def test_imu_takes_precedence_and_stale_range_falls_back_to_pose_z(self) -> None:
        pose = PoseStamped()
        pose.pose.position.x = 20.0
        pose.pose.position.z = 1.5
        pose.pose.orientation.w = 1.0
        self.node._on_pose(pose)
        self.assertEqual(self.telemetry()["quaternion"], (0.0, 0.0, 0.0, 1.0))
        self.node._on_range(Range(range=0.75, min_range=0.0, max_range=4.0))
        self.publish_imu_attitude()
        self.assert_imu_attitude(self.telemetry())
        self.assertEqual(self.telemetry()["position"], (0.0, 0.0, 0.75))

        self.now += 3.1
        self.assertEqual(self.telemetry()["position"], (0.0, 0.0, 1.5))
        unavailable = Imu()
        unavailable.orientation.w = 1.0
        unavailable.orientation_covariance[0] = -1.0
        last_attitude = self.node._imu_attitude
        self.node._on_imu(unavailable)
        self.assertIs(self.node._imu_attitude, last_attitude)
        self.assertIsNone(self.telemetry()["quaternion"])


class RangefinderTests(unittest.TestCase):
    def test_out_of_range_readings_have_a_label(self) -> None:
        for reading, status, label in [
            (-math.inf, "too_close", "< 0.03 м"),
            (math.inf, "too_far", "> 4.00 м"),
        ]:
            with self.subTest(reading=reading):
                self.assertEqual(range_reading_status(reading, 0.03, 4.0), status)
                snapshot = {
                    "rangefinder": {
                        "enabled": True,
                        "status": status,
                        "valid": False,
                        "range_m": None,
                        "min_range": 0.03,
                        "max_range": 4.0,
                    },
                }
                payload = status_payload(snapshot, wifi={}, aruco_map={}, cpu={}, critical_errors=[])
                self.assertEqual(payload["rangefinder"]["formatted"], label)
                self.assertIsNone(payload["rangefinder"]["range_m"])

    def test_timeout_distinguishes_silence_from_invalid_readings(self) -> None:
        self.assertEqual(range_reading_status(math.nan, 0.03, 4.0), "invalid")
        for healthy_age, message_age, expected in [(0.1, 0.1, None), (4.0, 0.1, "измерений"), (4.0, 4.0, "сообщений")]:
            with self.subTest(healthy_age=healthy_age, message_age=message_age):
                alerts = sensor_timeout_alerts(
                    fcu_age=0.1, fcu_received=True, fcu_connected=True,
                    camera_age=0.1, camera_enabled=True, range_enabled=True,
                    range_age=healthy_age, range_message_age=message_age,
                )
                if expected is None:
                    self.assertEqual(alerts, [])
                else:
                    self.assertEqual(alerts[0]["code"], "rangefinder_lost")
                    self.assertIn(expected, alerts[0]["detail"])


class MapTests(unittest.TestCase):
    def test_map_rows_preserve_full_pose_and_size(self) -> None:
        markers = parse_map_text(
            "# id length x y z yaw pitch roll\n"
            "7 0.25 1.0 2.0 3.0 1.57079632679 0.2 -0.1 # target marker\n"
            "8 0.33 -1 0 0 0 0 0\n"
        )
        self.assertEqual(len(markers), 2)
        self.assertEqual(markers[0].marker_id, 7)
        self.assertAlmostEqual(markers[0].length, 0.25)
        self.assertAlmostEqual(markers[0].yaw, math.pi / 2.0)
        self.assertAlmostEqual(markers[0].pitch, 0.2)
        self.assertAlmostEqual(markers[0].roll, -0.1)

    def test_svg_draws_each_rotated_marker_and_id(self) -> None:
        info = {
            "filename": "test.txt",
            "markers": [marker.to_dict() for marker in parse_map_text("3 0.2 0 0 0 0.7 0 0")],
        }
        svg = render_map_svg(info)
        self.assertIn('data-marker-id="3"', svg)
        self.assertIn(">3</text>", svg)
        self.assertIn("<polygon", svg)
        self.assertIn("test.txt", svg)

    def test_map_image_bounds_use_only_rotated_corners_and_200_pixel_margin(self) -> None:
        markers = parse_map_text(f"1 2 4 -5 0 {math.pi / 4}\n2 2 8 -5")
        bounds = compute_map_image_bounds(markers)
        left = 4 - math.sqrt(2)
        self.assertAlmostEqual(bounds["min_x"], left)
        self.assertAlmostEqual(bounds["max_x"], 9)
        self.assertAlmostEqual(bounds["min_y"], -5 - math.sqrt(2))
        self.assertAlmostEqual(bounds["max_y"], -5 + math.sqrt(2))
        self.assertAlmostEqual(bounds["center_x"], (left + 9) / 2)
        self.assertAlmostEqual(bounds["center_y"], -5)
        for key in ("world_width", "world_height", "world_size"):
            self.assertAlmostEqual(bounds[key], (9 - left) * 2000 / 1600)

    def test_map_bounds_project_small_tilted_markers_without_a_minimum_side_length(self) -> None:
        markers = parse_map_text(f"1 0.04 3 2 0 0 {math.pi / 3} 0")
        bounds = compute_map_image_bounds(markers)
        self.assertAlmostEqual(bounds["min_x"], 2.99)
        self.assertAlmostEqual(bounds["max_x"], 3.01)
        self.assertAlmostEqual(bounds["world_size"], 0.05)

    def test_map_image_settings_survive_live_marker_updates(self) -> None:
        config = {
            "features": {"aruco": True, "aruco_map": True},
            "aruco_map": {
                "image_width": 1200, "image_height": 800, "image_margin": 100,
                "markers": {"frame_id": "floor"},
            },
        }
        with TemporaryDirectory() as directory:
            maps = Path(directory)
            (maps / "map.txt").write_text("1 2 3 4", encoding="utf-8")
            info = load_map_info(config, maps)
        self.assertEqual(info["parameters"]["markers_parent_frame"], "floor")
        self.assertAlmostEqual(info["image_bounds"]["world_width"], 4)
        self.assertAlmostEqual(info["image_bounds"]["world_height"], 800 / 300)
        updated = apply_live_markers(info, parse_map_text("1 1 1 3\n2 1 5 3"))
        self.assertAlmostEqual(updated["image_bounds"]["world_width"], 6)
        self.assertAlmostEqual(updated["image_bounds"]["world_height"], 4)
        self.assertAlmostEqual(updated["image_bounds"]["world_size"], 6)
        self.assertIsNone(apply_live_markers(updated, [])["image_bounds"])

    def test_parse_short_map_rows_and_live_overlay(self) -> None:
        markers = parse_map_text("17 0.18 3.5 5.0\n")
        self.assertEqual(len(markers), 1)
        self.assertEqual(markers[0].marker_id, 17)
        self.assertEqual(markers[0].z, 0.0)
        base = {"enabled": True, "filename": "map1.txt", "marker_count": 0, "marker_size_m": 0.33, "markers": []}
        updated = apply_live_markers(base, markers)
        self.assertEqual(updated["marker_count"], 1)
        self.assertAlmostEqual(updated["marker_size_m"], 0.18)

    def test_map_info_rejects_path_escape(self) -> None:
        with self.assertRaises(ValueError):
            load_map_info({"aruco_map": {"map_file": "../secret.txt"}}, Path("."))

    @unittest.skipIf(rclpy is None, "ROS 2 Jazzy required")
    def test_graph_refresh_retains_markers_when_publisher_disappears(self) -> None:
        message = object()
        markers = parse_map_text("1 0.3 0 0")
        node = SimpleNamespace(
            _lock=threading.Lock(),
            _previews={},
            _map_markers=message,
            _parsed_map_markers=(message, markers),
            _map_image=None,
            get_topic_names_and_types=lambda: [("/aruco_map/map", ["clover_msgs/msg/MarkerArray"])],
            get_publishers_info_by_topic=lambda _topic: [],
        )
        DashboardNode._refresh_topics(node)
        self.assertEqual(DashboardNode.map_markers(node), markers)


class CriticalAlertTests(unittest.TestCase):
    @unittest.skipIf(rclpy is None, "ROS 2 Jazzy required")
    def test_kill_switch_matches_the_manual_control_bit_field(self) -> None:
        node = SimpleNamespace(_lock=threading.Lock())
        for buttons, active in ((0, False), (1, False), (1 << 12, True),
                                ((1 << 12) | 4, True), (2 << 12, False), (3 << 12, False)):
            DashboardNode._on_manual_control(node, ManualControl(buttons=buttons))
            self.assertEqual(node._manual_control[0], active)

    def test_statustext_error_severity_and_keywords(self) -> None:
        self.assertTrue(is_critical_statustext(3, "generic failure"))
        self.assertTrue(is_critical_statustext(6, "Preflight Fail: EKF variance"))
        self.assertFalse(is_critical_statustext(6, "GPS position received"))

    def test_transient_alerts_are_dismissible(self) -> None:
        store = CriticalErrorStore()
        code = store.add_statustext(6, "Preflight Fail: Compass not calibrated")
        self.assertIsNotNone(code)
        alert = store.snapshot()[0]
        self.assertTrue(alert["dismissible"])
        self.assertIn("Compass not calibrated", alert["detail"])
        self.assertTrue(store.dismiss(str(code)))
        self.assertEqual(store.snapshot(), [])

    def test_battery_and_cpu_alerts_are_persistent(self) -> None:
        snapshot = {
            "battery": {"available": True, "percentage": 0.12, "voltage": 13.1, "cell_voltage": []},
            "persistent_errors": [],
            "transient_errors": [],
        }
        alerts = critical_alerts(snapshot, {"temperature_c": 91.2, "load_pct": 95.0})
        self.assertEqual({alert["code"] for alert in alerts}, {"battery_critical", "cpu_overheating"})
        self.assertTrue(all(not alert["dismissible"] for alert in alerts))

    def test_sensor_loss_is_delayed_and_resolves_after_recovery(self) -> None:
        healthy_start = sensor_timeout_alerts(
            fcu_age=1.0,
            fcu_received=False,
            fcu_connected=False,
            camera_age=1.0,
            camera_enabled=True,
            range_age=1.0,
            range_enabled=True,
        )
        self.assertEqual(healthy_start, [])
        disconnected = sensor_timeout_alerts(
            fcu_age=0.1,
            fcu_received=True,
            fcu_connected=False,
            camera_age=4.0,
            camera_enabled=True,
            range_age=4.0,
            range_enabled=True,
        )
        self.assertEqual(
            {alert["code"] for alert in disconnected},
            {"fcu_disconnected", "camera_lost", "rangefinder_lost"},
        )
        recovered = sensor_timeout_alerts(
            fcu_age=0.1,
            fcu_received=True,
            fcu_connected=True,
            camera_age=0.1,
            camera_enabled=True,
            range_age=0.1,
            range_enabled=True,
        )
        self.assertEqual(recovered, [])


class PayloadTests(unittest.TestCase):
    def test_status_payload_formats_sensor_status_and_includes_alerts(self) -> None:
        payload = build_status_payload(
            {
                "timestamp": 123.0,
                "fcu": {"connected": True, "armed": False},
                "calibration": {
                    "state": "idle",
                    "paused": False,
                    "seconds_until_next": 87,
                    "interval_sec": 120,
                    "armed": False,
                    "connected": True,
                    "last_result": "Калибровка выполнена",
                    "last_completed_ts": 123.0,
                },
                "battery": {"available": True, "percentage": 0.82, "voltage": 15.4},
                "rangefinder": {"enabled": True, "valid": True, "range_m": 1.236},
                "topics": [{"name": "/mavros/state", "type": "mavros_msgs/msg/State"}],
                "persistent_errors": [hardware_alert("camera_lost", "Нет сигнала с камеры", "no frame")],
                "transient_errors": [],
            },
            wifi={"mode": "ap", "clients": ["192.168.11.20"], "ssid": "clover-1234"},
            map_info={"enabled": True, "filename": "map.txt", "marker_size_m": 0.33, "marker_count": 4, "dictionary": 2},
            cpu={"temperature_c": 58.2, "load_pct": 31.0},
        )
        self.assertEqual(payload["rangefinder"]["formatted"], "1.24 м")
        self.assertEqual(payload["battery"]["percentage"], 82.0)
        self.assertEqual(payload["wifi"]["clients"], ["192.168.11.20"])
        self.assertTrue(payload["fcu"]["connected"])
        self.assertEqual(payload["aruco_map"]["marker_count"], 4)
        self.assertEqual(payload["critical_errors"][0]["code"], "camera_lost")
        self.assertEqual(payload["calibration"]["seconds_until_next"], 87)

    def test_status_payload_includes_feature_flags(self) -> None:
        payload = build_status_payload(
            {"fcu": {"connected": True, "armed": False}, "battery": {}, "rangefinder": {}, "topics": []},
            wifi={},
            map_info={},
            cpu={},
            features={"camera": True, "optical_flow": False, "aruco_detect": True, "aruco_map": True},
        )
        self.assertFalse(payload["features"]["optical_flow"])
        self.assertTrue(payload["features"]["aruco_detect"])


class TransformTests(unittest.TestCase):
    def test_tf_graph_applies_translation_and_inverse(self) -> None:
        transforms = FrameTransforms()
        transforms.update("aruco_map", "map", (2.0, -1.0, 0.5), (0.0, 0.0, 0.0, 1.0))
        point = transforms.transform_point("map", "aruco_map", (1.0, 3.0, 0.0))
        self.assertEqual(point, (3.0, 2.0, 0.5))
        inverse = transforms.transform_point("aruco_map", "map", point)
        self.assertEqual(inverse, (1.0, 3.0, 0.0))

    @unittest.skipIf(rclpy is None, "ROS 2 Jazzy required")
    def test_late_joining_dashboard_receives_all_retained_static_transforms(self) -> None:
        rclpy.init(args=["--ros-args", "-r", "/tf_static:=/dashboard_test/tf_static"])
        self.addCleanup(rclpy.shutdown)
        publisher_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        frame_groups = (
            (("base_link", "main_camera_optical"),),
            (("base_link", "rangefinder"),),
            (("map", "aruco_map"), ("base_link", "body")),
        )
        for index, frames in enumerate(frame_groups):
            publisher_node = rclpy.create_node(f"dashboard_test_static_tf_{index}")
            self.addCleanup(publisher_node.destroy_node)
            publisher = publisher_node.create_publisher(TFMessage, "/tf_static", publisher_qos)
            transforms = []
            for parent, child in frames:
                transform = TransformStamped()
                transform.header.frame_id = parent
                transform.child_frame_id = child
                transform.transform.rotation.w = 1.0
                transforms.append(transform)
            publisher.publish(TFMessage(transforms=transforms))

        dashboard = DashboardNode()
        self.addCleanup(dashboard.destroy_node)
        expected = {edge for frames in frame_groups for edge in frames}
        deadline = time.monotonic() + 5.0
        while True:
            rclpy.spin_once(dashboard, timeout_sec=0.1)
            received = {(parent, child) for parent, child, *_ in dashboard._static_tf.values()}
            if received == expected or time.monotonic() >= deadline:
                break
        self.assertEqual(received, expected)
        self.assertEqual(dashboard.pose_snapshot(aruco_map_enabled=True)["mode"], "flow")


class CalibrationApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.node = _FakeDashboardNode()
        self.node.topics = [{"name": "/aruco_map/map", "type": "clover_msgs/msg/MarkerArray"}]
        app = create_app(
            self.node,
            {"features": {"aruco": True, "aruco_map": True}, "clover_web": {"telemetry_rate_hz": 60}},
            {"enabled": True, "filename": "", "markers": []},
            cpu_metrics=_FakeReader({"temperature_c": 50.0, "load_pct": 10.0}),
            wifi_reader=_FakeReader({"mode": "ap", "clients": []}),
        )
        self.client = TestClient(TestServer(app))
        await self.client.start_server()

    async def asyncTearDown(self) -> None:
        await self.client.close()

    async def test_status_route_includes_calibration_snapshot(self) -> None:
        response = await self.client.get("/api/status")
        self.assertEqual(response.status, 200)
        payload = await response.json()
        self.assertEqual(payload["calibration"]["state"], "idle")
        self.assertEqual(payload["calibration"]["seconds_until_next"], 42)
        self.assertTrue(payload["image_version"])

    async def test_status_websocket_includes_calibration_snapshot(self) -> None:
        socket = await self.client.ws_connect("/api/ws/status")
        payload = await socket.receive_json(timeout=2.0)
        self.assertEqual(payload["calibration"]["state"], "idle")
        self.assertTrue(payload["calibration"]["connected"])
        await socket.close()

    async def test_hidden_status_client_keeps_alerts_and_releases_camera(self) -> None:
        async with self.client.ws_connect("/api/ws/status?topics=0&visibility=1") as socket:
            await socket.receive_json(timeout=2.0)
            self.assertFalse(self.node.view_clients)
            await socket.send_str("visible")
            await socket.receive_json(timeout=2.0)
            self.assertEqual(list(self.node.view_clients.values()), [frozenset({"camera"})])
            async with self.client.ws_connect("/api/ws/status") as other:
                await other.receive_json(timeout=2.0)
                await socket.send_str("hidden")
                payload = await socket.receive_json(timeout=2.0)
                self.assertTrue(payload["fcu"]["connected"])
                self.assertIn("critical_errors", payload)
                self.assertEqual(list(self.node.view_clients.values()), [frozenset({"camera"})])
            await socket.receive_json(timeout=2.0)
            self.assertFalse(self.node.view_clients)

    async def test_pose_websocket_requests_topics_for_its_view(self) -> None:
        led = {"effect": "fill", "r": 0, "g": 255, "b": 64, "active": True}

        def pose_snapshot(*, aruco_map_enabled, raw, attitude_only):
            self.assertTrue(raw)
            sample = {"armed": True, "led": led}
            if not attitude_only:
                sample["tf"] = []
            return sample

        self.node.pose_snapshot = pose_snapshot
        async with self.client.ws_connect("/api/ws/3d?raw=1&view=calibration") as calibration:
            sample = await calibration.receive_json(timeout=2.0)
            self.assertTrue(sample["armed"])
            self.assertEqual(sample["led"], led)
            self.assertNotIn("tf", sample)
            self.assertEqual(list(self.node.view_clients.values()), [frozenset({"pose", "imu"})])
            async with self.client.ws_connect("/api/ws/3d?raw=1&view=visualization") as visualization:
                self.assertIn("tf", await visualization.receive_json(timeout=2.0))
                self.assertEqual(set().union(*self.node.view_clients.values()), {"pose", "imu", "velocity", "tf"})
        self.assertFalse(self.node.view_clients)

    async def test_pose_websocket_waits_for_delayed_ack_then_sends_latest_sample(self) -> None:
        sample = 1
        enabled_flags = []

        def pose_snapshot(*, aruco_map_enabled):
            enabled_flags.append(aruco_map_enabled)
            return {"sample_time": sample}

        self.node.pose_snapshot = pose_snapshot
        async with self.client.ws_connect("/api/ws/3d") as socket:
            first = await socket.receive_json(timeout=2.0)
            self.assertEqual(first["sequence"], 1)
            self.assertEqual(first["sample_time"], 1)
            self.assertEqual(first["interval_ms"], 50.0)
            sample = 2
            with self.assertRaises(asyncio.TimeoutError):
                await socket.receive(timeout=0.4)
            self.assertEqual(enabled_flags, [True])

            sample = 3
            await socket.send_str(str(first["sequence"]))
            latest = await socket.receive_json(timeout=2.0)
            self.assertEqual(latest["sequence"], 2)
            self.assertEqual(latest["sample_time"], 3)
            self.assertEqual(enabled_flags, [True, True])

    async def test_map_route_uses_ros_pixels_and_returns_404_when_missing(self):
        self.node.map_image = lambda: None
        response = await self.client.get("/api/aruco_map.png")
        self.assertEqual(response.status, 404)
        image = SimpleNamespace(encoding="mono8", width=2, height=2, step=2,
                                data=bytes((0, 255, 255, 0)),
                                header=SimpleNamespace(stamp=SimpleNamespace(sec=1, nanosec=2)))
        self.node.map_image = lambda: image
        response = await self.client.get("/api/aruco_map.png")
        self.assertEqual(response.content_type, "image/png")
        self.assertTrue((await response.read()).startswith(b"\x89PNG\r\n\x1a\n"))
        response = await self.client.get("/api/aruco_map.png", headers={"If-None-Match": '"1-2"'})
        self.assertEqual(response.status, 304)
        color_image = SimpleNamespace(
            encoding="bgr8",
            width=2,
            height=2,
            step=6,
            data=bytes((255, 255, 255, 42, 48, 224, 48, 168, 52, 0, 0, 0)),
            header=SimpleNamespace(stamp=SimpleNamespace(sec=2, nanosec=3)),
        )
        self.node.map_image = lambda: color_image
        response = await self.client.get("/api/aruco_map.png")
        self.assertEqual(response.status, 200)
        self.assertEqual(response.content_type, "image/png")
        self.assertTrue((await response.read()).startswith(b"\x89PNG\r\n\x1a\n"))

    async def test_health_responds_while_status_snapshot_waits(self):
        snapshot = self.node.snapshot
        started = threading.Event()
        release = threading.Event()

        def slow_snapshot():
            started.set()
            release.wait(5)
            return snapshot()

        self.node.snapshot = slow_snapshot
        request = asyncio.create_task(self.client.get("/api/status"))
        try:
            self.assertTrue(await asyncio.to_thread(started.wait, 1))
            health = await asyncio.wait_for(self.client.get("/api/health"), timeout=1)
            self.assertEqual(health.status, 200)
        finally:
            release.set()
            response = await request
            self.assertEqual(response.status, 200)

    async def test_trigger_route_returns_ros_service_result(self) -> None:
        response = await self.client.post("/api/calibration/trigger")
        self.assertEqual(response.status, 200)
        payload = await response.json()
        self.assertEqual(payload, {"success": True, "message": "Калибровка запущена"})
        self.assertTrue(self.node.trigger_called)

    async def test_pause_route_passes_requested_value_and_returns_state(self) -> None:
        response = await self.client.post("/api/calibration/pause", json={"paused": True})
        self.assertEqual(response.status, 200)
        payload = await response.json()
        self.assertEqual(payload, {"success": True, "paused": True, "message": "Автокалибровка приостановлена"})
        self.assertEqual(self.node.pause_value, True)

    async def test_pause_route_rejects_non_boolean_body(self) -> None:
        response = await self.client.post("/api/calibration/pause", json={"paused": "yes"})
        self.assertEqual(response.status, 400)

    async def test_logs_download_returns_plain_text_snapshot(self) -> None:
        process = _FakeJournalProcess(
            b'{"PRIORITY":"3","_SYSTEMD_UNIT":"clover.service","MESSAGE":"Preflight failed","__REALTIME_TIMESTAMP":"123"}\n'
        )
        with patch("clover_web.backend.asyncio.create_subprocess_exec", new_callable=AsyncMock) as create_process:
            create_process.return_value = process
            response = await self.client.get("/api/logs/download?source=clover&lines=20")
        self.assertEqual(response.status, 200)
        self.assertEqual(response.content_type, "text/plain")
        self.assertIn("attachment; filename=\"clover-logs-clover.txt\"", response.headers["Content-Disposition"])
        self.assertEqual(await response.text(), "123 [ERROR] [clover.service] Preflight failed\n")
        self.assertEqual(create_process.await_args.args[:5], ("journalctl", "-n", "20", "--no-pager", "-o"))

    async def test_logs_download_rejects_unknown_source(self) -> None:
        response = await self.client.get("/api/logs/download?source=journal-injection")
        self.assertEqual(response.status, 400)


class _FakeReader:
    def __init__(self, value: dict) -> None:
        self.value = value

    def snapshot(self) -> dict:
        return self.value


class MapReloadTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.map_path = directory / "map.txt"
        self.map_path.write_text("1 0.3 0 0\n", encoding="utf-8")
        self.config_path = directory / "clover.yaml"
        self.config_path.write_text("features: {aruco: true, aruco_map: true}\n", encoding="utf-8")
        config = {"features": {"aruco": True, "aruco_map": True}}
        self.node = _FakeDashboardNode()
        self.node.topics = [{"name": "/aruco_map/map", "type": "clover_msgs/msg/MarkerArray"}]
        app = create_app(
            self.node, config, load_map_info(config, directory),
            config_path=self.config_path, maps_dir=directory,
            cpu_metrics=_FakeReader({}), wifi_reader=_FakeReader({}),
        )
        self.client = TestClient(TestServer(app))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    async def test_config_reload_disables_map_with_cached_ros_markers(self) -> None:
        self.node.markers = parse_map_text("7 0.3 0 0")
        self.node.map_image_revision = "1-0"
        async with self.client.ws_connect("/api/ws/status") as socket:
            status = await socket.receive_json(timeout=3.0)
            self.assertTrue(status["aruco_map"]["enabled"])
            self.assertEqual(status["aruco_map"]["marker_count"], 1)
            self.assertEqual(status["aruco_map"]["image_revision"], "1-0")
            self.config_path.write_text("features: {aruco: true, aruco_map: false}\n", encoding="utf-8")
            status = await socket.receive_json(timeout=3.0)
            self.assertFalse(status["aruco_map"]["enabled"])
            self.assertFalse(status["features"]["aruco_map"])
            self.assertIsNone(status["aruco_map"]["image_revision"])
        response = await self.client.get("/api/aruco_map.json")
        map_info = await response.json()
        self.assertFalse(map_info["enabled"])
        self.assertEqual(map_info["markers"], [])

    async def test_pose_websocket_reloads_aruco_flag_without_status_client(self) -> None:
        self.node.pose_snapshot = lambda *, aruco_map_enabled: {"mode": "aruco" if aruco_map_enabled else "flow"}
        async with self.client.ws_connect("/api/ws/3d") as socket:
            sample = await socket.receive_json(timeout=2.0)
            self.assertEqual(sample["mode"], "aruco")
            self.config_path.write_text("features: {aruco: true, aruco_map: false}\n", encoding="utf-8")
            async with asyncio.timeout(2.0):
                while sample["mode"] == "aruco":
                    await socket.send_str(str(sample["sequence"]))
                    sample = await socket.receive_json()
            self.assertEqual(sample["mode"], "flow")

    async def test_file_reload_and_retained_map_during_rediscovery(self) -> None:
        first_status = await (await self.client.get("/api/status")).json()
        self.map_path.write_text("2 0.35 2 0\n", encoding="utf-8")
        new_status = await (await self.client.get("/api/status")).json()
        self.assertNotEqual(first_status["aruco_map"]["marker_revision"], new_status["aruco_map"]["marker_revision"])
        map_info = await (await self.client.get("/api/aruco_map.json")).json()
        self.assertEqual([marker["id"] for marker in map_info["markers"]], [2])

        self.node.markers = parse_map_text("7 0.3 0 0")
        self.node.topics = []
        status = await (await self.client.get("/api/status")).json()
        self.assertTrue(status["aruco_map"]["enabled"])
        self.assertTrue(status["features"]["aruco_map"])
        map_info = await (await self.client.get("/api/aruco_map.json")).json()
        self.assertTrue(map_info["enabled"])
        self.assertEqual([marker["id"] for marker in map_info["markers"]], [7])


class _FakeDashboardNode:
    def __init__(self) -> None:
        self.trigger_called = False
        self.pause_value: bool | None = None
        self.topics: list[dict[str, str]] = []
        self.markers = None
        self.map_image_revision = None
        self.view_clients = {}

    def set_view_topics(self, client, topics):
        if topics:
            self.view_clients[client] = topics
        else:
            self.view_clients.pop(client, None)

    def snapshot(self, *, include_topics: bool = True) -> dict:
        return {
            "timestamp": 1.0,
            "map_image_revision": self.map_image_revision,
            "fcu": {"connected": True, "armed": False},
            "battery": {"available": False},
            "rangefinder": {"enabled": False, "valid": False, "range_m": None},
            "calibration": {
                "state": "idle",
                "paused": False,
                "seconds_until_next": 42,
                "interval_sec": 120,
                "armed": False,
                "connected": True,
                "last_result": "",
                "last_completed_ts": None,
            },
            "topics": self.topics if include_topics else [],
            "persistent_errors": [],
            "transient_errors": [],
        }

    def map_markers(self):
        return self.markers

    def calibration_trigger_future(self):
        self.trigger_called = True
        future = Future()
        future.set_result(SimpleNamespace(success=True, message="Калибровка запущена"))
        return future

    def calibration_pause_future(self, paused: bool):
        self.pause_value = paused
        future = Future()
        future.set_result(SimpleNamespace(success=True, message="Автокалибровка приостановлена"))
        return future

    def dismiss_error(self, _code: str) -> bool:
        return False

    def topic_preview(self, _name: str):
        return None


class _FakeJournalProcess:
    def __init__(self, stdout: bytes) -> None:
        self._stdout = stdout
        self.returncode = 0

    async def communicate(self) -> tuple[bytes, bytes]:
        return self._stdout, b""


if __name__ == "__main__":
    unittest.main()
