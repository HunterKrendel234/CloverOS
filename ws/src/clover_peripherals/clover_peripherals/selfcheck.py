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
from mavros_msgs.msg import State, StatusEvent, TimesyncStatus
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
VISION_POSE_TOPIC = "/mavros/vision_pose/pose"
VISION_COV_TOPIC = "/mavros/vision_pose/pose_cov"
VISION_TOPICS = (VISION_POSE_TOPIC, VISION_COV_TOPIC)
SAMPLE_WINDOW_SEC = 2.0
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


def _range_samples(
    samples: deque[tuple[float, Range]], now: float,
) -> dict[int, tuple[float, float | None]]:
    unique = {}
    for received_at, message in samples:
        stamp = message.header.stamp
        stamp_ns = stamp.sec * 1_000_000_000 + stamp.nanosec
        if stamp_ns and now - received_at <= SAMPLE_WINDOW_SEC:
            unique.setdefault(stamp_ns, (received_at, _range_reading(message)))
    return unique


def _sample_rate(samples: dict[int, tuple[float, float | None]]) -> float:
    if len(samples) < 2:
        return 0.0
    first, _ = next(iter(samples.values()))
    last, _ = next(reversed(samples.values()))
    return (len(samples) - 1) / (last - first) if last > first else 0.0


class Selfcheck(Node):
    def __init__(self) -> None:
        super().__init__("clover_selfcheck")
        self.received: set[str] = set()
        self.connected = False
        self.armed = False
        self.mode = ""
        self.battery_voltage: float | None = None
        self.camera_size: tuple[int, int] | None = None
        self.aruco_markers_count: int | None = None
        self.led_effect: str = ""
        self.range_samples: deque[tuple[float, Range]] = deque(maxlen=128)
        self.rtt_samples: deque[tuple[float, float]] = deque(maxlen=64)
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
        self.create_subscription(TimesyncStatus, "/mavros/timesync_status", self._timesync, qos_profile_sensor_data)
        self.create_subscription(StatusEvent, "/mavros/status_event", self._status_event, qos_profile_sensor_data)
        self.create_subscription(Image, "/main_camera/image_raw", self._camera, qos_profile_sensor_data)
        self.create_subscription(LedState, "/led/state", self._led, latched_qos)
        self.create_subscription(MarkerArray, "/aruco_map/map", self._aruco_map, latched_qos)

    def _state(self, message: State) -> None:
        self.received.add("mavros")
        if self.connected and not message.connected:
            self.received.discard("pose")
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
        if math.isfinite(message.voltage) and message.voltage > 0.0:
            self.battery_voltage = float(message.voltage)

    def _range(self, message: Range) -> None:
        self.range_samples.append((time.monotonic(), message))

    def range_status(self, now: float) -> tuple[bool, str]:
        samples = _range_samples(self.range_samples, now)
        rate = _sample_rate(samples)
        detail = f"{RANGE_TOPIC} {rate:.2f} Hz"
        fresh_count = sum(now - received_at <= SAMPLE_WINDOW_SEC for received_at, _ in self.range_samples)
        if fresh_count != len(samples):
            return False, f"duplicate or missing measurement timestamp ({detail})"
        if not rate:
            return False, f"need two fresh stamped samples ({detail})"
        if any(value is None for _, value in samples.values()):
            return False, f"invalid reading ({detail})"
        latest = next(reversed(samples.values()))[1]
        return True, f"{latest:.2f} m, {len(samples)} samples ({detail})"

    def _timesync(self, message: TimesyncStatus) -> None:
        rtt = float(message.round_trip_time_ms)
        if math.isfinite(rtt) and rtt >= 0.0:
            self.rtt_samples.append((time.monotonic(), rtt))

    def timesync_status(self, now: float) -> tuple[bool, str]:
        samples = [rtt for received_at, rtt in self.rtt_samples if now - received_at <= SAMPLE_WINDOW_SEC]
        if not samples:
            return False, "no recent /mavros/timesync_status replies"
        good = sum(rtt < TIMESYNC_RTT_LIMIT_MS for rtt in samples)
        detail = (
            f"RTT median {median(samples):.2f} ms, max {max(samples):.2f} ms, "
            f"{good}/{len(samples)} below {TIMESYNC_RTT_LIMIT_MS:g} ms"
        )
        return good >= 3 and good * 2 > len(samples), detail

    def _status_event(self, message: StatusEvent) -> None:
        if message.px4_id == MODE_SWITCH_REJECTED and not self.mode_switch_rejected:
            self.mode_switch_rejected = True
            report(False, "PX4", "flight mode switch rejected. Check the position estimate and estimator inputs.",
                   warn_only=True)

    def _local_pose(self, message: PoseStamped) -> None:
        self.local_pose = (time.monotonic(), message)
        if math.isfinite(message.pose.position.z):
            self.received.add("pose")
        else:
            self.received.discard("pose")
        self._warn_vision_z()

    def _vision_pose(self, message: PoseStamped | PoseWithCovarianceStamped) -> None:
        self.vision_pose = (time.monotonic(), message)
        self._warn_vision_z()

    def vision_enabled(self) -> bool:
        return any(self.count_publishers(topic) for topic in VISION_TOPICS)

    def vision_z_status(self, now: float) -> tuple[bool, str] | None:
        if self.local_pose is None or self.vision_pose is None:
            return None
        local_at, local = self.local_pose
        vision_at, vision = self.vision_pose
        if now - min(local_at, vision_at) > POSE_PAIR_MAX_AGE:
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
        self.received.add("camera")
        self.camera_size = (int(message.width), int(message.height))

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
            if node.missing_parameters() or not node.timesync_status(now)[0]:
                continue
            if not parsed.skip_rangefinder and not node.range_status(now)[0]:
                continue
            if node.vision_enabled() and node.vision_z_status(now) is None:
                continue
            break

        now = time.monotonic()
        fcu_ok = "mavros" in node.received and node.connected
        report(
            fcu_ok,
            "FCU",
            f"connected ({node.mode or 'unknown'}, {'armed' if node.armed else 'disarmed'})"
            if fcu_ok
            else ("MAVROS active, FCU disconnected" if "mavros" in node.received else "no /mavros/state"),
        )
        pose_ok = ("pose" in node.received and node.local_pose is not None
                   and now - node.local_pose[0] <= SAMPLE_WINDOW_SEC)
        report(pose_ok, "Local pose", "receiving /mavros/local_position/pose" if pose_ok else "no recent finite pose")
        estimator_ok = _report_estimator(node.params)
        timesync_ok, timesync_detail = node.timesync_status(now)
        report(timesync_ok, "Timesync", timesync_detail)
        if node.battery_voltage is not None:
            report(node.battery_voltage >= 10.5, "Battery", f"{node.battery_voltage:.2f} V", warn_only=True)
        cam_ok = "camera" in node.received
        cam_detail = f"{node.camera_size[0]}x{node.camera_size[1]}" if node.camera_size else "no frames on /main_camera/image_raw"
        report(cam_ok, "Camera", cam_detail, warn_only=parsed.skip_camera)
        rng_ok, rng_detail = node.range_status(now)
        report(rng_ok, "Rangefinder", rng_detail, warn_only=parsed.skip_rangefinder)
        led_ok = "led" in node.received
        report(led_ok, "LED", f"active ({node.led_effect})" if led_ok else "no /led/state", warn_only=parsed.skip_led)
        if node.aruco_markers_count is not None:
            report(node.aruco_markers_count > 0, "ArUco map", f"{node.aruco_markers_count} markers loaded", warn_only=True)
        vision = node.vision_z_status(now)
        if vision is not None and (vision[0] or not node.vision_warned):
            report(vision[0], "VPE Z", vision[1], warn_only=True)
        elif vision is None and node.vision_enabled():
            report(False, "VPE Z", "no recent pair of local and vision poses", warn_only=True)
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
