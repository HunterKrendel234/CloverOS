"""ROS 2 subscriptions and thread-safe telemetry snapshots for the web API."""

from __future__ import annotations

import array
import json
import math
import threading
import time
from typing import Any

from clover_msgs.msg import LedState, MarkerArray, NavTarget
from geometry_msgs.msg import PoseStamped, TwistStamped
from mavros_msgs.msg import ManualControl, State, StatusText
from rcl_interfaces.msg import Log as RosLog
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)
from rosidl_runtime_py.convert import message_to_ordereddict
from rosidl_runtime_py.utilities import get_message
from sensor_msgs.msg import BatteryState, CameraInfo, Image, Imu, Range
from std_msgs.msg import String
from std_srvs.srv import SetBool, Trigger
from tf2_msgs.msg import TFMessage

from .critical import CriticalErrorStore, SensorAlertGate, sensor_timeout_alerts
from .map_data import Marker, markers_from_ros_msg
from .telemetry import range_reading_status, telemetry_3d_payload


_POSE_FRAMES = {
    "map", "odom", "base_link", "body", "main_camera_optical", "rangefinder",
    "aruco_map", "aruco_map_detected", "navigate_target",
}
_CAMERA_INFO_TOPIC = "/main_camera/camera_info"
_PREVIEW_LEASE_SEC = 3.0


class DashboardNode(Node):
    def __init__(
        self,
        *,
        rangefinder_enabled: bool = True,
        camera_enabled: bool = True,
        stale_timeout_sec: float = 3.0,
        startup_grace_sec: float = 35.0,
        range_topic: str = "/rangefinder/range",
    ) -> None:
        super().__init__("clover_web_backend")
        self._lock = threading.RLock()
        self._started_at = time.monotonic()
        self._rangefinder_enabled = rangefinder_enabled
        self._camera_enabled = camera_enabled
        self._stale_timeout_sec = max(0.1, float(stale_timeout_sec))
        self._critical_errors = CriticalErrorStore()
        self._sensor_alerts = SensorAlertGate(self._started_at, max(0.0, startup_grace_sec))
        self._last_known_armed = False
        self._manual_control: tuple[bool, float] | None = None
        self._tf: dict[str, tuple] = {}
        self._static_tf: dict[str, tuple] = {}
        self._fcu: dict[str, Any] = {"connected": False, "armed": False, "last_received": None}
        self._battery: dict[str, Any] = {"available": False, "percentage": None, "voltage": None, "cell_voltage": []}
        self._rangefinder: dict[str, Any] = {
            "enabled": rangefinder_enabled,
            "frame_id": "rangefinder",
            "valid": False,
            "range_m": None,
            "min_range": 0.0,
            "max_range": 0.0,
            "status": "offline",
            "last_received": None,
            "last_healthy": None,
        }
        self._pose: dict[str, Any] | None = None
        self._imu_attitude: dict[str, Any] | None = None
        self._velocity: dict[str, Any] | None = None
        self._led: dict[str, Any] = {"effect": "off", "r": 96, "g": 104, "b": 120, "active": False}
        self._target_received = False
        self._target: dict[str, Any] = {
            "active": False,
            "frame_id": "",
            "marker_id": -1,
            "position_in_map": None,
        }
        self._calibration: dict[str, Any] = {
            "state": "waiting_boot",
            "paused": False,
            "seconds_until_next": None,
            "interval_sec": 120.0,
            "armed": False,
            "connected": False,
            "last_result": "",
            "last_completed_ts": None,
        }
        self._last_camera_frame: float | None = None
        self._camera_frame_watch_since: float | None = None
        self._camera_publisher_present = False
        self._camera_stalled = False
        self._map_image: Image | None = None
        self._map_markers: MarkerArray | None = None
        self._parsed_map_markers: tuple[MarkerArray, list[Marker]] | None = None
        self._topics: list[dict[str, str]] = []
        self._previews: dict[str, dict[str, Any]] = {}
        self._retired_previews = []
        self._topic_refresh_lock = threading.Lock()
        self._next_topic_refresh = 0.0

        latest_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(State, "/mavros/state", self._on_fcu_state, qos_profile_sensor_data)
        self.create_subscription(ManualControl, "/mavros/manual_control/control",
                                 self._on_manual_control, latest_qos)
        self.create_subscription(StatusText, "/mavros/statustext/recv", self._on_statustext, qos_profile_sensor_data)
        self.create_subscription(BatteryState, "/mavros/battery", self._on_battery, qos_profile_sensor_data)
        self.create_subscription(Range, range_topic, self._on_range, qos_profile_sensor_data)
        self.create_subscription(Range, range_topic.rstrip("/") + "/ground",
                                 self._on_ground_range, qos_profile_sensor_data)
        led_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.create_subscription(Image, "/aruco_map/image", self._on_map_image, led_qos)
        self.create_subscription(MarkerArray, "/aruco_map/map", self._on_map_markers, led_qos)
        self.create_subscription(LedState, "/led/state", self._on_led, led_qos)
        self.create_subscription(NavTarget, "/simple_offboard/target", self._on_target, led_qos)
        self.create_subscription(String, "/autocalib/status", self._on_calibration, led_qos)
        tf_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=20,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        static_tf_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=100,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._view_topics = {
            "pose": (PoseStamped, "/mavros/local_position/pose", self._on_pose, qos_profile_sensor_data),
            "imu": (Imu, "/mavros/imu/data", self._on_imu, qos_profile_sensor_data),
            "velocity": (TwistStamped, "/mavros/local_position/velocity_local",
                         self._on_velocity, qos_profile_sensor_data),
            "tf": (TFMessage, "/tf", self._on_tf, tf_qos),
        }
        if camera_enabled:
            self._view_topics["camera"] = (CameraInfo, _CAMERA_INFO_TOPIC, self._on_camera, latest_qos)
        self._view_clients: dict[object, frozenset[str]] = {}
        self._view_subscriptions = {}
        self._subscription_guard = self.create_guard_condition(self._sync_subscriptions)
        self.create_subscription(TFMessage, "/tf_static", self._on_static_tf, static_tf_qos)
        self._calibration_trigger_client = self.create_client(Trigger, "/autocalib/trigger")
        self._calibration_pause_client = self.create_client(SetBool, "/autocalib/set_paused")
        self.create_timer(1.0, self._monitor_health)

    def set_view_topics(self, client: object, topics: frozenset[str]) -> None:
        """Update one HTTP client's demand and wake the ROS executor."""
        with self._lock:
            if self._view_clients.get(client, frozenset()) == topics:
                return
            if topics:
                self._view_clients[client] = topics
            else:
                self._view_clients.pop(client, None)
            self._subscription_guard.trigger()

    def _sync_subscriptions(self) -> None:
        # Mutate ROS handles on the executor thread, outside its middleware wait.
        with self._lock:
            wanted = set().union(*self._view_clients.values()) & self._view_topics.keys()
            for name in self._view_subscriptions.keys() - wanted:
                self.destroy_subscription(self._view_subscriptions.pop(name))
                if name == "camera":
                    self._camera_status(time.monotonic())
                    self._camera_frame_watch_since = None
                elif name == "tf":
                    self._tf.clear()
                else:
                    setattr(self, {"pose": "_pose", "imu": "_imu_attitude", "velocity": "_velocity"}[name], None)
            for name in wanted - self._view_subscriptions.keys():
                self._view_subscriptions[name] = self.create_subscription(*self._view_topics[name])
                if name == "camera":
                    self._last_camera_frame = None
                    self._camera_frame_watch_since = time.monotonic()
            self._sync_topic_previews()

    def _monitor_health(self) -> None:
        camera_present = self._camera_enabled and self.count_publishers(_CAMERA_INFO_TOPIC) > 0
        with self._lock:
            self._camera_publisher_present = camera_present
            self._update_sensor_alerts(time.monotonic())
            self._sync_topic_previews()

    def _camera_status(self, now: float) -> tuple[bool, float]:
        if self._camera_frame_watch_since is not None:
            age = now - (self._last_camera_frame or self._camera_frame_watch_since)
            self._camera_stalled |= age > self._stale_timeout_sec
            ready = self._last_camera_frame is not None and not self._camera_stalled
        else:
            # With no frame consumer, discovery still detects a missing publisher.
            age = 0.0 if self._camera_publisher_present else now - self._started_at
            ready = self._camera_publisher_present and not self._camera_stalled
        if self._camera_stalled:
            age = max(age, self._stale_timeout_sec + 1.0)
        return ready, age

    def _update_sensor_alerts(self, now: float) -> tuple[list[dict[str, object]], float]:
        fcu = self._fcu
        rangefinder = self._rangefinder
        camera_ready, camera_age = self._camera_status(now)
        fcu_age = now - (fcu["last_received"] or self._started_at)
        persistent = sensor_timeout_alerts(
            fcu_age=fcu_age,
            fcu_received=fcu["last_received"] is not None,
            fcu_connected=fcu["connected"],
            camera_age=camera_age,
            camera_enabled=self._camera_enabled,
            range_age=now - (rangefinder["last_healthy"] or self._started_at),
            range_message_age=now - (rangefinder["last_received"] or self._started_at),
            range_enabled=self._rangefinder_enabled,
            timeout_sec=self._stale_timeout_sec,
        )
        ready = (fcu["connected"] and fcu["last_received"] is not None
                 and fcu_age <= self._stale_timeout_sec
                 and (camera_ready or not self._camera_enabled)
                 and (rangefinder["last_healthy"] is not None or not self._rangefinder_enabled))
        alerts = self._sensor_alerts.update(
            persistent, now, ready=ready and not persistent, armed=self._last_known_armed,
        )
        return alerts, camera_age

    def _on_map_image(self, message: Image) -> None:
        with self._lock:
            self._map_image = message

    def map_image(self) -> Image | None:
        with self._lock:
            return self._map_image

    def _on_map_markers(self, message: MarkerArray) -> None:
        with self._lock:
            self._map_markers = message

    def map_markers(self) -> list[Marker] | None:
        with self._lock:
            message = self._map_markers
            if message is None:
                return None
            cached = self._parsed_map_markers
        if cached is not None and cached[0] is message:
            return list(cached[1])
        parsed = markers_from_ros_msg(message)
        with self._lock:
            if self._map_markers is message:
                self._parsed_map_markers = (message, parsed)
        return list(parsed)

    def _on_fcu_state(self, message: State) -> None:
        with self._lock:
            if message.connected:
                self._last_known_armed = bool(message.armed)
            self._fcu = {
                "connected": bool(message.connected),
                "armed": bool(message.armed),
                "last_received": time.monotonic(),
            }

    def _on_manual_control(self, message: ManualControl) -> None:
        with self._lock:
            self._manual_control = ((int(message.buttons) >> 12) & 0b11 == 1, time.monotonic())

    def _on_statustext(self, message: StatusText) -> None:
        with self._lock:
            self._critical_errors.add_statustext(int(message.severity), message.text)

    def _on_battery(self, message: BatteryState) -> None:
        with self._lock:
            self._battery = {
                "available": True,
                "percentage": float(message.percentage),
                "voltage": float(message.voltage),
                "cell_voltage": [float(value) for value in message.cell_voltage],
            }

    def _on_range(self, message: Range) -> None:
        self._record_range(message, ground=False)

    def _on_ground_range(self, message: Range) -> None:
        if 0.0 < message.range <= 0.05 and message.min_range <= message.range <= message.max_range:
            self._record_range(message, ground=True)

    def _record_range(self, message: Range, *, ground: bool) -> None:
        now = time.monotonic()
        value = float(message.range)
        minimum, maximum = float(message.min_range), float(message.max_range)
        status = "ground" if ground else range_reading_status(value, minimum, maximum)
        valid = status in {"valid", "ground"}
        with self._lock:
            self._rangefinder.update(
                {
                    "frame_id": message.header.frame_id.lstrip("/") or "rangefinder",
                    "valid": valid,
                    "status": status,
                    "range_m": value if valid else None,
                    "last_received": now,
                    "min_range": minimum,
                    "max_range": maximum,
                }
            )
            if status != "invalid":
                self._rangefinder["last_healthy"] = now

    def _on_imu(self, message: Imu) -> None:
        q = message.orientation
        quaternion = (q.x, q.y, q.z, q.w)
        if message.orientation_covariance[0] == -1 or not 1e-12 <= math.hypot(*quaternion) < math.inf:
            return
        with self._lock:
            self._imu_attitude = {
                "quaternion": quaternion, "received_at": time.monotonic(),
            }

    def _on_pose(self, message: PoseStamped) -> None:
        p = message.pose.position
        q = message.pose.orientation
        if not all(map(math.isfinite, (p.x, p.y, p.z))):
            return
        quaternion = (q.x, q.y, q.z, q.w)
        with self._lock:
            self._pose = {
                "frame_id": message.header.frame_id.lstrip("/") or "map",
                "z": float(p.z),
                "position": (p.x, p.y, p.z),
                "quaternion": quaternion if 1e-12 <= math.hypot(*quaternion) < math.inf else None,
                "received_at": time.monotonic(),
            }

    def _on_velocity(self, message: TwistStamped) -> None:
        vector = message.twist.linear
        if not all(map(math.isfinite, (vector.x, vector.y, vector.z))):
            return
        with self._lock:
            self._velocity = {
                "frame_id": message.header.frame_id.lstrip("/") or "map",
                "vx": float(vector.x),
                "vy": float(vector.y),
                "vz": float(vector.z),
                "received_at": time.monotonic(),
            }

    def _on_camera(self, _message: Any) -> None:
        with self._lock:
            self._last_camera_frame = time.monotonic()
            self._camera_stalled = False

    def _on_led(self, message: LedState) -> None:
        with self._lock:
            self._led = {
                "effect": message.effect,
                "r": int(message.r),
                "g": int(message.g),
                "b": int(message.b),
                "active": bool(message.active),
            }

    def _on_target(self, message: NavTarget) -> None:
        point = message.position_in_map
        with self._lock:
            self._target_received = True
            self._target = {
                "active": bool(message.active),
                "frame_id": message.frame_id,
                "marker_id": int(message.marker_id),
                "position_in_map": {"x": point.x, "y": point.y, "z": point.z}
                if all(map(math.isfinite, (point.x, point.y, point.z))) else None,
            }

    def _on_calibration(self, message: String) -> None:
        try:
            value = json.loads(message.data)
        except (TypeError, json.JSONDecodeError):
            self.get_logger().warning("Ignoring malformed /autocalib/status JSON")
            return
        if not isinstance(value, dict):
            return
        defaults = {
            "state": "waiting_boot",
            "paused": False,
            "seconds_until_next": None,
            "interval_sec": 120.0,
            "armed": False,
            "connected": False,
            "last_result": "",
            "last_completed_ts": None,
        }
        allowed_states = {"waiting_boot", "idle", "calibrating", "paused", "armed", "disconnected"}
        parsed = {**defaults, **{key: value.get(key, default) for key, default in defaults.items()}}
        if parsed["state"] not in allowed_states:
            parsed["state"] = "waiting_boot"
        parsed["paused"] = bool(parsed["paused"])
        parsed["armed"] = bool(parsed["armed"])
        parsed["connected"] = bool(parsed["connected"])
        parsed["last_result"] = str(parsed["last_result"] or "")
        with self._lock:
            self._calibration = parsed

    def calibration_trigger_future(self):
        if not self._calibration_trigger_client.service_is_ready():
            return None
        return self._calibration_trigger_client.call_async(Trigger.Request())

    def calibration_pause_future(self, paused: bool):
        if not self._calibration_pause_client.service_is_ready():
            return None
        request = SetBool.Request()
        request.data = bool(paused)
        return self._calibration_pause_client.call_async(request)

    def create_rosout_subscription(self, callback):
        """Create a temporary /rosout reader for an attached Logs client."""
        return self.create_subscription(RosLog, "/rosout", callback, 100)

    def destroy_rosout_subscription(self, subscription) -> None:
        self.destroy_subscription(subscription)

    def _on_tf(self, message: TFMessage) -> None:
        self._store_tf(message, static=False)

    def _on_static_tf(self, message: TFMessage) -> None:
        self._store_tf(message, static=True)

    def _store_tf(self, message: TFMessage, *, static: bool) -> None:
        received_at = None if static else time.monotonic()
        updates = {}
        for transform in message.transforms:
            child, parent = transform.child_frame_id.lstrip("/"), transform.header.frame_id.lstrip("/")
            if not parent or parent == child or not child:
                continue
            if child not in _POSE_FRAMES and not (static and parent in {"base_link", "body"}):
                continue
            p, q = transform.transform.translation, transform.transform.rotation
            translation, rotation = (p.x, p.y, p.z), (q.x, q.y, q.z, q.w)
            if all(map(math.isfinite, translation)) and 1e-12 <= math.hypot(*rotation) < math.inf:
                updates[child] = (parent, child, translation, rotation, received_at)
        if not updates:
            return
        with self._lock:
            (self._static_tf if static else self._tf).update(updates)

    def _refresh_topics(self) -> None:
        try:
            topics = [
                {"name": name, "type": ", ".join(types)}
                for name, types in self.get_topic_names_and_types()
                if self.get_publishers_info_by_topic(name)
            ]
        except Exception as exc:
            self.get_logger().warning(f"Unable to refresh topic list: {exc}")
            return
        with self._lock:
            self._topics = sorted(topics, key=lambda topic: topic["name"])

    def _refresh_topics_if_due(self) -> None:
        # This runs in the HTTP worker, outside the single-threaded ROS executor.
        with self._topic_refresh_lock:
            now = time.monotonic()
            if now >= self._next_topic_refresh:
                self._refresh_topics()
                self._next_topic_refresh = now + 3.0

    @staticmethod
    def _compact_message(value: Any, depth: int = 0) -> Any:
        if isinstance(value, bytes):
            return {"byte_length": len(value)}
        if isinstance(value, dict):
            if depth >= 5:
                return "…"
            return {str(key): DashboardNode._compact_message(item, depth + 1) for key, item in value.items()}
        if isinstance(value, (list, tuple, array.array)):
            if len(value) > 48:
                return {
                    "items": [DashboardNode._compact_message(item, depth + 1) for item in value[:48]],
                    "total_length": len(value),
                    "truncated": True,
                }
            return [DashboardNode._compact_message(item, depth + 1) for item in value]
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    def topic_preview(self, name: str) -> dict[str, Any] | None:
        """Create a bounded, best-effort subscription for an expanded topic row."""
        topic = "/" + name.strip("/")
        if topic == "/":
            return None
        now = time.monotonic()
        with self._lock:
            existing = self._previews.get(topic)
            if existing is not None:
                existing["requested_at"] = now
                message, received_at, type_name = (
                    existing["message"], existing["received_at"], existing["type"],
                )
        if existing is not None:
            if existing.get("error"):
                return {"name": topic, "type": type_name, "error": existing["error"]}
            return {
                "name": topic, "type": type_name, "received_at": received_at,
                "message": self._decode_preview(message) if message is not None else None,
            }
        with self._lock:
            if topic in self._previews:
                return {"name": topic, "type": self._previews[topic]["type"], "message": None}
            type_names = dict(self.get_topic_names_and_types()).get(topic)
            if not type_names:
                return None
            type_name = type_names[0]
            try:
                message_type = get_message(type_name)
            except (AttributeError, ImportError, ValueError) as exc:
                return {"name": topic, "type": type_name, "error": f"Message type unavailable: {exc}"}
            if len(self._previews) >= 16:
                oldest = min(self._previews, key=lambda name: self._previews[name]["requested_at"])
                retired = self._previews.pop(oldest)["subscription"]
                if retired is not None:
                    self._retired_previews.append(retired)
            preview: dict[str, Any] = {
                "type": type_name,
                "message_type": message_type,
                "message": None,
                "received_at": None,
                "requested_at": now,
                "subscription": None,
            }

            self._previews[topic] = preview
            self._subscription_guard.trigger()
            return {"name": topic, "type": type_name, "message": None, "received_at": None}

    def _sync_topic_previews(self) -> None:
        now = time.monotonic()
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        while self._retired_previews:
            self.destroy_subscription(self._retired_previews.pop())
        for topic, preview in list(self._previews.items()):
            subscription = preview["subscription"]
            if now - preview["requested_at"] >= _PREVIEW_LEASE_SEC:
                del self._previews[topic]
                if subscription is not None:
                    self.destroy_subscription(subscription)
                continue
            if subscription is not None or "error" in preview:
                continue

            try:
                preview["subscription"] = self.create_subscription(
                    preview["message_type"], topic, self._preview_callback(preview), qos,
                )
            except Exception as exc:
                preview["error"] = f"Unable to subscribe: {exc}"

    def _preview_callback(self, preview: dict[str, Any]):
        def receive(message: Any) -> None:
            with self._lock:
                preview["message"] = message
                preview["received_at"] = time.time()

        return receive

    def _decode_preview(self, message: Any) -> Any:
        try:
            payload = getattr(message, "data", None)
            if payload is not None and hasattr(payload, "__len__") and len(payload) > 8192:
                decoded = {}
                for field_name in message.get_fields_and_field_types():
                    field_value = getattr(message, field_name)
                    if field_name == "data":
                        decoded[field_name] = {"length": len(payload), "truncated": True}
                    elif hasattr(field_value, "get_fields_and_field_types"):
                        decoded[field_name] = message_to_ordereddict(field_value)
                    else:
                        decoded[field_name] = self._compact_message(field_value)
            else:
                decoded = message_to_ordereddict(message)
            return self._compact_message(decoded)
        except Exception as exc:
            return {"error": f"Unable to decode message: {exc}"}

    def dismiss_error(self, code: str) -> bool:
        with self._lock:
            return self._critical_errors.dismiss(code)

    def pose_snapshot(self, *, aruco_map_enabled: bool, raw: bool = False,
                      attitude_only: bool = False) -> dict[str, Any]:
        """Copy the latest samples and resolve the scene outside the ROS callback lock."""
        with self._lock:
            now = time.monotonic()
            fcu = self._fcu
            sample = {
                "sample_time": now,
                "pose": self._pose,
                "imu": self._imu_attitude,
                "velocity": self._velocity,
                "rangefinder": dict(self._rangefinder),
                "led": self._led,
                "target": self._target if self._target_received else None,
                "armed": fcu["armed"] and now - (fcu["last_received"] or 0) <= self._stale_timeout_sec,
                "tf": () if attitude_only else (*self._static_tf.values(), *self._tf.values()),
            }
        if raw:
            result = {
                "sample_time": now, "pose": sample["pose"], "imu": sample["imu"],
                "led": sample["led"], "armed": sample["armed"],
            }
            if not attitude_only:
                result.update(
                    velocity=sample["velocity"], rangefinder={
                        key: sample["rangefinder"][key] for key in
                        ("range_m", "valid", "frame_id", "last_received", "enabled")
                    },
                    range_timeout=self._stale_timeout_sec,
                    target=sample["target"], tf=sample["tf"],
                    aruco_enabled=aruco_map_enabled,
                )
            return result
        return telemetry_3d_payload(
            sample, aruco_map_enabled=aruco_map_enabled, range_timeout_sec=self._stale_timeout_sec,
        )

    def status_snapshot(self, *, include_topics: bool = True) -> dict[str, Any]:
        if include_topics:
            self._refresh_topics_if_due()
        return self.snapshot(include_topics=include_topics)

    def snapshot(self, *, include_topics: bool = True) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            fcu = dict(self._fcu)
            battery = {**self._battery, "cell_voltage": list(self._battery.get("cell_voltage", ()))}
            rangefinder = dict(self._rangefinder)
            calibration = dict(self._calibration)
            topics = [dict(item) for item in self._topics] if include_topics else []
            map_stamp = self._map_image.header.stamp if self._map_image is not None else None
            px4_alerts = self._critical_errors.snapshot()
            manual = self._manual_control
            persistent, camera_age = self._update_sensor_alerts(now)
            starting = self._sensor_alerts.starting

        fcu_age = now - (fcu["last_received"] or self._started_at)
        range_message_age = now - (rangefinder["last_received"] or self._started_at)
        if range_message_age > self._stale_timeout_sec:
            rangefinder.update(status="offline", valid=False, range_m=None)

        fcu_fresh = fcu["last_received"] is not None and fcu_age <= self._stale_timeout_sec
        fcu_connected = bool(fcu["connected"] and fcu_fresh)
        fcu_armed = bool(fcu["armed"] and fcu_fresh)
        if fcu_fresh:
            calibration["connected"] = fcu_connected
            calibration["armed"] = fcu_armed
            if fcu_armed and calibration.get("state") not in {"calibrating", "paused"}:
                calibration["state"] = "armed"
            elif not fcu_armed and calibration.get("state") == "armed":
                calibration["state"] = "idle" if fcu_connected else "disconnected"

        return {
            "timestamp": time.time(),
            "fcu": {
                "connected": fcu_connected,
                "armed": fcu_armed,
                "kill_switch": bool(fcu_connected and manual and manual[0] and
                                    now - manual[1] <= self._stale_timeout_sec),
                "age_sec": fcu_age,
            },
            "starting": starting,
            "map_image_revision": f"{map_stamp.sec}-{map_stamp.nanosec}" if map_stamp else None,
            "battery": battery,
            "rangefinder": rangefinder,
            "calibration": calibration,
            "camera_age_sec": camera_age,
            "topics": topics,
            "persistent_errors": persistent,
            "transient_errors": px4_alerts,
        }
