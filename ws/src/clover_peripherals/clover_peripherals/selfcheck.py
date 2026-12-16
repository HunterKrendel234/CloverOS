#!/usr/bin/env python3
"""Check Clover's ROS 2 links, PX4 estimator settings and hardware before flight."""

from __future__ import annotations

import argparse
from collections import deque
import math
from pathlib import Path
from statistics import median
import subprocess
import time

from clover_msgs.msg import LedState, MarkerArray
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from mavros_msgs.msg import OpticalFlowRad, State, StatusEvent, TimesyncStatus
from rcl_interfaces.srv import GetParameters
import rclpy
from rclpy.node import Node
from rclpy.parameter import parameter_value_to_python
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)
from sensor_msgs.msg import BatteryState, Image, Range


ESTIMATORS = {1: "LPE", 2: "EKF2"}
ESTIMATOR_PARAMS = {
    1: {"LPE_FUSION": (86,), "LPE_FLW_QMIN": (10,), "ATT_W_EXT_HDG": (0.5,)},
    2: {"EKF2_AID_MASK": (26,), "EKF2_HGT_MODE": (2, 3), "EKF2_RNG_AID": (1,)},
}
EKF2_TUNING_PARAMS = ("EKF2_MIN_RNG", "EKF2_RNG_NOISE", "MPC_THR_HOVER")
ESTIMATOR_GROUP = "SYS_MC_EST_GROUP"
RANGE_TOPIC = "/rangefinder/range"
FLOW_TOPIC = "/mavros/px4flow/raw/send"
VISION_POSE_TOPIC = "/mavros/vision_pose/pose"
VISION_COV_TOPIC = "/mavros/vision_pose/pose_cov"
VISION_TOPICS = (VISION_POSE_TOPIC, VISION_COV_TOPIC)
SAMPLE_WINDOW_SEC = 2.0
# Diagnostic continuity for the 10 Hz range and timesync streams.
MAX_SAMPLE_GAP_SEC = 0.5
POSE_PAIR_MAX_AGE = 0.25
TIMESYNC_RTT_LIMIT_MS = 10.0  # Matches the MAVROS time plugin's max_rtt_sample.
MODE_SWITCH_REJECTED = 10503063  # PX4 v1.13.3 commander_modeswitch_not_avail.


def report(ok: bool, name: str, detail: str, warn_only: bool = False) -> None:
    tag = "OK" if ok else ("WARN" if warn_only else "FAIL")
    print(f"[{tag:4s}] {name}: {detail}", flush=True)


def _range_reading(message: Range) -> float | None:
    value = float(message.range)
    if math.isfinite(value) and message.min_range <= value <= message.max_range:
        return value
    return None


def _recent_series(samples, now: float):
    """Keep only the uninterrupted tail. A pause requires fresh evidence."""
    recent = []
    newer = now
    for received_at, value in reversed(samples):
        if now - received_at > SAMPLE_WINDOW_SEC or not 0 <= newer - received_at <= MAX_SAMPLE_GAP_SEC:
            break
        recent.append((received_at, value))
        newer = received_at
    return recent[::-1]


def _age(now: float, received_at: float | None) -> str:
    return "age unknown" if received_at is None else f"age {now - received_at:.2f} s"


def _stamp_ns(message) -> int:
    stamp = message.header.stamp
    return stamp.sec * 1_000_000_000 + stamp.nanosec


class Selfcheck(Node):
    def __init__(self) -> None:
        super().__init__("clover_selfcheck")
        self.received: set[str] = set()
        self.last_seen: dict[str, tuple[float, int]] = {}
        self.connected = False
        self.armed = False
        self.mode = ""
        self.battery_voltage: float | None = None
        self.camera_size: tuple[int, int] | None = None
        self.aruco_markers_count: int | None = None
        self.led_effect: str = ""
        self.range_samples: deque[tuple[float, Range]] = deque(maxlen=128)
        self.flow_samples: deque[tuple[float, OpticalFlowRad]] = deque(maxlen=128)
        self.rtt_samples: deque[tuple[float, TimesyncStatus]] = deque(maxlen=64)
        self.local_pose: tuple[float, PoseStamped] | None = None
        self.vision_pose: tuple[float, PoseStamped | PoseWithCovarianceStamped] | None = None
        self.vision_warned = False
        self.mode_switch_rejected = False
        self.params: dict[str, int | float] = {}
        self.param_client = self.create_client(GetParameters, "/mavros/param/get_parameters")
        self.param_future = None
        self.param_request: tuple[str, ...] = ()
        self.next_param_request = 0.0
        latched_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.create_subscription(State, "/mavros/state", self._state, qos_profile_sensor_data)
        self.create_subscription(BatteryState, "/mavros/battery", self._battery, qos_profile_sensor_data)
        self.create_subscription(PoseStamped, "/mavros/local_position/pose", self._local_pose, qos_profile_sensor_data)
        self.create_subscription(PoseStamped, VISION_POSE_TOPIC, self._vision_pose, qos_profile_sensor_data)
        self.create_subscription(PoseWithCovarianceStamped, VISION_COV_TOPIC, self._vision_pose, qos_profile_sensor_data)
        self.create_subscription(Range, RANGE_TOPIC, self._range, qos_profile_sensor_data)
        self.create_subscription(OpticalFlowRad, FLOW_TOPIC, self._flow, qos_profile_sensor_data)
        self.create_subscription(TimesyncStatus, "/mavros/timesync_status", self._timesync, qos_profile_sensor_data)
        self.create_subscription(StatusEvent, "/mavros/status_event", self._status_event, qos_profile_sensor_data)
        self.create_subscription(Image, "/main_camera/image_raw", self._camera, qos_profile_sensor_data)
        self.create_subscription(LedState, "/led/state", self._led, latched_qos)
        self.create_subscription(MarkerArray, "/aruco_map/map", self._aruco_map, latched_qos)

    def _state(self, message: State) -> None:
        self.last_seen["mavros"] = (time.monotonic(), _stamp_ns(message))
        self.received.add("mavros")
        if self.connected and not message.connected:
            self.received.discard("pose")
            self.last_seen.pop("pose", None)
            self.last_seen.pop("battery", None)
            self.battery_voltage = None
            self.local_pose = None
            self.vision_pose = None
            self.vision_warned = False
            self.rtt_samples.clear()
            self.params.clear()
            if self.param_future is not None:
                self.param_future.cancel()
                self.param_future = None
        self.connected = bool(message.connected)
        self.armed = bool(message.armed)
        self.mode = str(message.mode or "")

    def _battery(self, message: BatteryState) -> None:
        if not self.connected:
            return
        self.last_seen["battery"] = (time.monotonic(), _stamp_ns(message))
        value = float(message.voltage)
        self.battery_voltage = value if math.isfinite(value) and value > 0.0 else None

    def _range(self, message: Range) -> None:
        self.range_samples.append((time.monotonic(), message))

    def _flow(self, message: OpticalFlowRad) -> None:
        self.flow_samples.append((time.monotonic(), message))

    def flow_status(self, now: float, ros_now_ns: int) -> tuple[bool, str] | None:
        """Report ROS output only. MAVLink forwarding and estimator fusion are separate checks."""
        if not self.count_publishers(FLOW_TOPIC) and not self.flow_samples:
            return None
        samples = _recent_series(self.flow_samples, now)
        age = _age(now, self.flow_samples[-1][0] if self.flow_samples else None)
        source = f"{FLOW_TOPIC}, {age}"
        if len(samples) < 3:
            return False, f"need three recent flow samples ({source})"
        threshold = self.params.get("LPE_FLW_QMIN", 1) if self.params.get(ESTIMATOR_GROUP) == 1 else 1
        previous = 0
        good = []
        for received, msg in samples:
            stamp = _stamp_ns(msg)
            if stamp <= previous or not 0 < msg.integration_time_us <= 100_000:
                return False, f"invalid flow stamp or integration time ({source})"
            latency = (ros_now_ns - stamp) / 1e9 - (now - received)
            if not -0.05 <= latency <= 0.3:
                return False, f"capture age at receipt {latency:.3f} s outside window ({source})"
            previous = stamp
            if not all(map(math.isfinite, (msg.integrated_x, msg.integrated_y, msg.integrated_xgyro,
                                          msg.integrated_ygyro, msg.integrated_zgyro))):
                return False, f"non-finite flow or gyro ({source})"
            if msg.quality > 0 and msg.quality >= threshold:
                good.append(received)
        delay = (ros_now_ns - previous) / 1e9
        detail = f"{source}, capture age {delay:.3f} s, {len(good)}/{len(samples)} quality >= {threshold:g}"
        if not -0.05 <= delay <= 0.3:
            return False, f"flow outside capture window ({detail})"
        if len(good) < 3 or len(good) * 2 <= len(samples) or now - good[-1] > MAX_SAMPLE_GAP_SEC:
            return False, f"insufficient recent flow quality ({detail})"
        return True, detail

    def range_status(self, now: float, ros_now_ns: int | None = None) -> tuple[bool, str]:
        samples = _recent_series(self.range_samples, now)
        age = _age(now, self.range_samples[-1][0] if self.range_samples else None)
        detail = f"{RANGE_TOPIC}, {age}"
        if len(samples) < 2 or samples[-1][0] <= samples[0][0]:
            return False, f"need two fresh stamped samples ({detail})"
        rate = (len(samples) - 1) / (samples[-1][0] - samples[0][0])
        detail += f", {rate:.2f} Hz"
        stamps = [_stamp_ns(message) for _, message in samples]
        if stamps[0] <= 0 or any(a >= b for a, b in zip(stamps, stamps[1:])):
            return False, f"duplicate, missing or reversed measurement timestamp ({detail})"
        if ros_now_ns is not None:
            for (received, _), stamp in zip(samples, stamps):
                # Compare elapsed durations, never a monotonic timestamp to a ROS timestamp.
                delay = (ros_now_ns - stamp) / 1e9 - (now - received)
                if not -0.05 <= delay <= MAX_SAMPLE_GAP_SEC:
                    return False, f"measurement age at receipt {delay:.2f} s outside window ({detail})"
            if (ros_now_ns - stamps[-1]) / 1e9 > MAX_SAMPLE_GAP_SEC:
                return False, f"stale measurement ({detail})"
        if any(_range_reading(message) is None for _, message in samples):
            return False, f"invalid reading ({detail})"
        latest = samples[-1][1].range
        return True, f"{latest:.2f} m, {len(samples)} samples ({detail})"

    def _timesync(self, message: TimesyncStatus) -> None:
        if self.connected:
            self.rtt_samples.append((time.monotonic(), message))

    def timesync_status(self, now: float, ros_now_ns: int) -> tuple[bool, str]:
        samples = _recent_series(self.rtt_samples, now)
        age = _age(now, self.rtt_samples[-1][0] if self.rtt_samples else None)
        source = f"/mavros/timesync_status, {age}"
        # MAVROS stamps each reply locally. The remote timestamp is in the FCU clock domain.
        previous = bad_stamps = 0
        valid, accepted = [], []
        for received, message in samples:
            stamp = _stamp_ns(message)
            latency = (ros_now_ns - stamp) / 1e9 - (now - received)
            if stamp <= previous or not -0.05 <= latency <= 0.3:
                bad_stamps += 1
                continue
            previous = stamp
            rtt = message.round_trip_time_ms
            if math.isfinite(rtt) and rtt >= 0.0:
                valid.append(rtt)
                if rtt < TIMESYNC_RTT_LIMIT_MS:
                    accepted.append((received, stamp))
        if bad_stamps:
            source += f", {bad_stamps} stale, repeated or invalid timestamps"
        if not valid:
            return False, f"{source}, " + ("no valid RTT" if samples else "no recent replies")
        good = len(accepted)
        detail = (
            f"{source}, RTT median {median(valid):.2f} ms, max {max(valid):.2f} ms, "
            f"{len(samples) - len(valid)} invalid, {good}/{len(samples)} below {TIMESYNC_RTT_LIMIT_MS:g} ms"
        )
        if good < 3 or good * 2 <= len(samples):
            return False, f"need at least three good replies and a majority ({detail})"
        received, stamp = accepted[-1]
        age = max(now - received, (ros_now_ns - stamp) / 1e9)
        if age > MAX_SAMPLE_GAP_SEC:
            return False, f"last good reply age {age:.2f} s ({detail})"
        return True, detail

    def _status_event(self, message: StatusEvent) -> None:
        if message.px4_id == MODE_SWITCH_REJECTED and not self.mode_switch_rejected:
            self.mode_switch_rejected = True
            report(False, "PX4", "flight mode switch rejected. Check the position estimate and estimator inputs.",
                   warn_only=True)

    def _local_pose(self, message: PoseStamped) -> None:
        self.local_pose = (time.monotonic(), message)
        self.last_seen["pose"] = (self.local_pose[0], _stamp_ns(message))
        p = message.pose.position
        q = message.pose.orientation
        if all(map(math.isfinite, (p.x, p.y, p.z, q.x, q.y, q.z, q.w))) and any((q.x, q.y, q.z, q.w)):
            self.received.add("pose")
        else:
            self.received.discard("pose")
        self._warn_vision_z()

    def _vision_pose(self, message: PoseStamped | PoseWithCovarianceStamped) -> None:
        self.vision_pose = (time.monotonic(), message)
        self._warn_vision_z()

    def vision_enabled(self) -> bool:
        # force_init advertises an output even with no map or external pose source.
        outputs = [info for topic in VISION_TOPICS for info in self.get_publishers_info_by_topic(topic)]
        if not outputs or any(info.node_name != "vpe_publisher" for info in outputs):
            return bool(outputs)
        return (any(self.count_publishers(topic) for topic in ("/vpe_publisher/pose", "/vpe_publisher/pose_cov"))
                or any(info.node_name == "vpe_publisher"
                       for info in self.get_subscriptions_info_by_topic("/aruco_map/pose")))

    def vision_z_status(self, now: float) -> tuple[bool, str] | None:
        if self.local_pose is None or self.vision_pose is None or not self.vision_enabled():
            return None
        local_at, local = self.local_pose
        vision_at, vision = self.vision_pose
        if now - min(local_at, vision_at) > POSE_PAIR_MAX_AGE:
            return None
        ros_now_ns = self.get_clock().now().nanoseconds
        if any(_stamp_ns(msg) <= 0 or not -0.05 <= (ros_now_ns - _stamp_ns(msg)) / 1e9 <= POSE_PAIR_MAX_AGE
               for msg in (local, vision)):
            return None
        if not local.header.frame_id or local.header.frame_id != vision.header.frame_id:
            return False, f"frame mismatch ({local.header.frame_id!r} vs {vision.header.frame_id!r})"
        if isinstance(vision, PoseWithCovarianceStamped):
            vision_z = vision.pose.pose.position.z
        else:
            vision_z = vision.pose.position.z
        local_z = local.pose.position.z
        if not (math.isfinite(local_z) and math.isfinite(vision_z)):
            return False, "non-finite Z in local or vision pose"
        delta = abs(local_z - vision_z)
        detail = f"local {local_z:+.2f} m, vision {vision_z:+.2f} m, difference {delta:.2f} m"
        # Ignore sign flips caused by centimetre-scale noise around the origin.
        if local_z * vision_z < 0 and min(abs(local_z), abs(vision_z)) >= 0.05:
            return False, f"opposite Z signs ({detail})"
        if delta > 0.5:
            return False, f"Z offset exceeds 0.50 m ({detail})"
        return True, detail

    def _warn_vision_z(self) -> None:
        status = self.vision_z_status(time.monotonic())
        if status is not None and not status[0] and not self.vision_warned:
            self.vision_warned = True
            report(False, "VPE Z", status[1], warn_only=True)

    def missing_parameters(self) -> tuple[str, ...]:
        if ESTIMATOR_GROUP not in self.params:
            return (ESTIMATOR_GROUP,)
        group = self.params[ESTIMATOR_GROUP]
        if group not in ESTIMATOR_PARAMS:
            return ()
        tuning = EKF2_TUNING_PARAMS if group == 2 else ()
        names = ("SENS_FLOW_ROT", *ESTIMATOR_PARAMS[group], *tuning)
        return tuple(name for name in names if name not in self.params)

    def poll_parameters(self, now: float) -> None:
        # GetParameters reads the MAVROS cache. A forced ParamPull would add serial traffic.
        if not self.connected:
            return
        if self.param_future is not None and self.param_future.done():
            try:
                response = self.param_future.result()
                for name, value in zip(self.param_request, response.values):
                    number = parameter_value_to_python(value)
                    if type(number) in (int, float):
                        self.params[name] = number
            except Exception as exc:
                self.get_logger().debug(f"MAVROS parameter cache read failed: {exc}")
            self.param_future = None
            if self.param_request == (ESTIMATOR_GROUP,) and ESTIMATOR_GROUP in self.params:
                self.next_param_request = now
        missing = self.missing_parameters()
        if missing and now >= self.next_param_request and self.param_client.service_is_ready():
            if self.param_future is not None:
                self.param_future.cancel()
            self.param_request = missing
            self.param_future = self.param_client.call_async(GetParameters.Request(names=list(missing)))
            self.next_param_request = now + 2.0

    def _camera(self, message: Image) -> None:
        self.last_seen["camera"] = (time.monotonic(), _stamp_ns(message))
        self.camera_size = (int(message.width), int(message.height))
        pixel_bytes = {"bgr8": 3, "rgb8": 3, "bgra8": 4, "rgba8": 4, "mono16": 2}.get(message.encoding, 1)
        if (min(self.camera_size) > 0 and message.step >= message.width * pixel_bytes
                and len(message.data) == message.height * message.step):
            self.received.add("camera")
        else:
            self.received.discard("camera")

    def stream_status(self, name: str, now: float, ros_now_ns: int) -> tuple[bool, str]:
        topic = {"mavros": "/mavros/state", "pose": "/mavros/local_position/pose",
                 "camera": "/main_camera/image_raw", "battery": "/mavros/battery"}[name]
        if name not in self.last_seen:
            return False, f"no data on {topic}, age unknown"
        received, stamp = self.last_seen[name]
        delay = (ros_now_ns - stamp) / 1e9
        detail = f"{topic}, receipt {_age(now, received)}, stamp age {delay:.2f} s"
        # Battery messages may arrive at 0.5 Hz. Allow for ordinary delivery jitter.
        window = 2.5 if name == "battery" else SAMPLE_WINDOW_SEC
        if stamp <= 0 or not -0.05 <= delay <= window or now - received > window:
            return False, f"stale or invalid timestamp ({detail})"
        if name == "mavros" and not self.connected:
            return False, f"FCU disconnected ({detail})"
        if name == "battery":
            if self.battery_voltage is None:
                return False, f"invalid voltage ({detail})"
            return self.battery_voltage >= 10.5, f"{self.battery_voltage:.2f} V ({detail})"
        if name == "pose" and name not in self.received:
            return False, f"invalid local pose ({detail})"
        if name == "camera" and (name not in self.received or not self.camera_size or min(self.camera_size) <= 0):
            return False, f"empty or malformed frame ({detail})"
        return True, detail

    def _led(self, message: LedState) -> None:
        self.received.add("led")
        self.led_effect = str(message.effect or "off")

    def _aruco_map(self, message: MarkerArray) -> None:
        self.aruco_markers_count = len(message.markers)


def _report_estimator(params: dict[str, int | float]) -> bool:
    group = params.get(ESTIMATOR_GROUP)
    estimator = ESTIMATORS.get(group)
    if estimator is None:
        detail = ("SYS_MC_EST_GROUP missing from the MAVROS parameter cache"
                  if group is None else f"unsupported SYS_MC_EST_GROUP={group:g}, expected 1 (LPE) or 2 (EKF2)")
        report(False, "Estimator", detail)
        return False
    report(True, "Estimator", f"{estimator} (SYS_MC_EST_GROUP={group:g}, restart required after a PX4 change)")

    expected = {"SENS_FLOW_ROT": (0,), **ESTIMATOR_PARAMS[group]}
    if group == 2 and params.get("EKF2_HGT_MODE") == 2:
        expected["EKF2_RNG_AID"] = (0, 1)  # Range is already the primary height source.

    checks = [(name, params.get(name) in values, " or ".join(str(value) for value in values))
              for name, values in expected.items()]
    if group == 2:
        # PX4 lists 0.10 m defaults and a 0.01 m minimum for both tunable values.
        for name in ("EKF2_MIN_RNG", "EKF2_RNG_NOISE"):
            value = params.get(name, math.nan)
            checks.append((name, math.isfinite(value) and value >= 0.01 - 1e-8, "at least 0.01 m"))
        hover = params.get("MPC_THR_HOVER", math.nan)
        checks.append(("MPC_THR_HOVER", 0.1 - 1e-8 <= hover <= 0.8 + 1e-8, "0.10 to 0.80"))

    for name, ok, expectation in checks:
        value = params.get(name)
        detail = "missing from the MAVROS parameter cache" if value is None else f"{value:g}"
        if not ok:
            detail += f" (expected {expectation})"
        high_hover = name == "MPC_THR_HOVER" and value is not None and ok and value >= 0.5
        if high_hover:
            detail += " (may be high for a light Clover 4; verify against measured hover thrust)"
        report(ok and not high_hover, name, detail, warn_only=high_hover)
    return all(ok for _, ok, _ in checks)


def _read_cpu_temp() -> float | None:
    for p in (
        Path("/sys/class/thermal/thermal_zone0/temp"),
        Path("/sys/devices/virtual/thermal/thermal_zone0/temp"),
    ):
        try:
            raw = float(p.read_text(encoding="ascii").strip())
            return raw / 1000.0 if raw > 200.0 else raw
        except (OSError, ValueError):
            continue
    return None


def _report_cpu_status() -> None:
    temp = _read_cpu_temp()
    report(temp is not None and temp < 80.0, "CPU temp",
           f"{temp:.1f} C" if temp is not None else "unavailable", warn_only=True)
    try:
        result = subprocess.run(
            ["vcgencmd", "get_throttled"], capture_output=True, text=True, check=True, timeout=1.0,
        )
        key, _, value = result.stdout.strip().partition("=")
        if key != "throttled":
            raise ValueError("unexpected vcgencmd response")
        flags = int(value, 16)
    except (OSError, ValueError, subprocess.SubprocessError):
        report(False, "Pi throttling", "vcgencmd get_throttled unavailable", warn_only=True)
        return

    conditions = ("undervoltage", "ARM frequency capped", "throttling", "soft temperature limit")
    active = ", ".join(name for bit, name in enumerate(conditions) if flags & (1 << bit))
    history = ", ".join(name for bit, name in enumerate(conditions) if flags & (1 << (bit + 16)))
    detail = f"0x{flags:x}, active: {active or 'none'}"
    if history:
        detail += f", since boot: {history}"
    report(not active, "Pi throttling", detail, warn_only=True)


def main(args: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, default=20.0, help="seconds to wait for preflight data")
    parser.add_argument("--skip-camera", action="store_true", help="do not require the camera image topic")
    parser.add_argument("--skip-rangefinder", action="store_true", help="do not require the rangefinder topic")
    parser.add_argument("--skip-led", action="store_true", help="do not require the LED state topic")
    parsed = parser.parse_args(args)
    if not math.isfinite(parsed.timeout) or parsed.timeout <= 0:
        parser.error("--timeout must be finite and positive")

    rclpy.init(args=[])
    node = Selfcheck()
    required = {"mavros", "pose"}
    if not parsed.skip_camera:
        required.add("camera")
    if not parsed.skip_led:
        required.add("led")
    deadline = time.monotonic() + parsed.timeout
    try:
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=min(0.1, max(0.0, deadline - time.monotonic())))
            now = time.monotonic()
            node.poll_parameters(now)
            if not (node.connected and required.issubset(node.received)):
                continue
            ros_now_ns = node.get_clock().now().nanoseconds
            if not all(node.stream_status(name, now, ros_now_ns)[0] for name in required - {"led"}):
                continue
            if node.missing_parameters() or not node.timesync_status(now, ros_now_ns)[0]:
                continue
            if not parsed.skip_rangefinder and not node.range_status(now, ros_now_ns)[0]:
                continue
            if node.vision_enabled() and node.vision_z_status(now) is None:
                continue
            break

        now = time.monotonic()
        ros_now_ns = node.get_clock().now().nanoseconds
        fcu_ok, fcu_detail = node.stream_status("mavros", now, ros_now_ns)
        if fcu_ok:
            fcu_detail += f", connected ({node.mode or 'unknown'}, {'armed' if node.armed else 'disarmed'})"
        report(fcu_ok, "FCU", fcu_detail)
        pose_ok, pose_detail = node.stream_status("pose", now, ros_now_ns)
        report(pose_ok, "Local pose", pose_detail)
        estimator_ok = _report_estimator(node.params)
        timesync_ok, timesync_detail = node.timesync_status(now, ros_now_ns)
        report(timesync_ok, "Timesync", timesync_detail)
        battery_ok, battery_detail = node.stream_status("battery", now, ros_now_ns)
        report(battery_ok, "Battery", battery_detail, warn_only=True)
        cam_ok, cam_detail = node.stream_status("camera", now, ros_now_ns)
        if node.camera_size:
            cam_detail += f", {node.camera_size[0]}x{node.camera_size[1]}"
        if not parsed.skip_camera:
            report(cam_ok, "Camera", cam_detail)
            flow = node.flow_status(now, ros_now_ns)
            if flow is not None:
                report(flow[0], "Optical flow (ROS)", flow[1], warn_only=True)
        rng_ok, rng_detail = node.range_status(now, ros_now_ns)
        if not parsed.skip_rangefinder:
            report(rng_ok, "Rangefinder", rng_detail)
        led_ok = "led" in node.received
        if not parsed.skip_led:
            report(led_ok, "LED", f"active ({node.led_effect})" if led_ok else "no /led/state")
        if node.aruco_markers_count is not None:
            report(node.aruco_markers_count > 0, "ArUco map", f"{node.aruco_markers_count} markers loaded", warn_only=True)
        vision = node.vision_z_status(now)
        if vision is not None and (vision[0] or not node.vision_warned):
            report(vision[0], "VPE Z", vision[1], warn_only=True)
        elif vision is None and node.vision_enabled():
            age = _age(now, node.vision_pose[0] if node.vision_pose else None)
            report(False, "VPE Z", f"no recent pose pair ({pose_detail}, /mavros/vision_pose {age})",
                   warn_only=True)
        _report_cpu_status()

        preflight_ok = all((fcu_ok, pose_ok, estimator_ok, timesync_ok,
                            cam_ok or parsed.skip_camera, rng_ok or parsed.skip_rangefinder,
                            led_ok or parsed.skip_led))
        return 0 if preflight_ok else 1
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
