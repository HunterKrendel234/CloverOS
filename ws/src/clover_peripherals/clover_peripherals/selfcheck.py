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
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, TwistStamped
from mavros_msgs.msg import OpticalFlowRad, State, StatusEvent, StatusText, TimesyncStatus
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
from sensor_msgs.msg import BatteryState, CameraInfo, Image, Imu, Range
from tf2_ros import Buffer, TransformListener


ESTIMATORS = {1: "LPE", 2: "EKF2"}
ESTIMATOR_PARAMS = {
    1: ("LPE_FUSION", "LPE_FLW_QMIN", "LPE_FLW_SCALE", "LPE_VIS_DELAY", "ATT_W_EXT_HDG"),
    2: ("EKF2_AID_MASK", "EKF2_HGT_MODE", "EKF2_RNG_AID", "EKF2_EV_DELAY", "EKF2_OF_DELAY"),
}
EKF2_TUNING_PARAMS = ("EKF2_MIN_RNG", "EKF2_RNG_NOISE", "MPC_THR_HOVER")
ESTIMATOR_GROUP = "SYS_MC_EST_GROUP"
RANGE_TOPIC = "/rangefinder/range"
VISION_POSE_TOPIC = "/mavros/vision_pose/pose"
VISION_COV_TOPIC = "/mavros/vision_pose/pose_cov"
FLOW_TOPIC = "/mavros/px4flow/raw/send"
SERVICES = {"/navigate", "/get_telemetry", "/land", "/set_position", "/simple_offboard/release"}
SAMPLE_WINDOW_SEC = 2.0
POSE_PAIR_MAX_AGE = 0.25
TIMESYNC_RTT_LIMIT_MS = 10.0
MODE_SWITCH_REJECTED = 10503063  # commander_modeswitch_not_avail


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
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.samples = {}
        self.preflight_errors = set()
        self.flow_stamps = deque(maxlen=64)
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
        for name, kind, topic in (
            ("camera_info", CameraInfo, "/main_camera/camera_info"),
            ("imu", Imu, "/mavros/imu/data"),
            ("velocity", TwistStamped, "/mavros/local_position/velocity_local"),
            ("rates", TwistStamped, "/mavros/local_position/velocity_body"),
            ("board", PoseWithCovarianceStamped, "/aruco_map/pose"),
            ("markers", MarkerArray, "/aruco_detect/markers"),
            ("flow", OpticalFlowRad, FLOW_TOPIC),
        ):
            self.create_subscription(kind, topic, self._record(name), qos_profile_sensor_data)
        self.create_subscription(StatusText, "/mavros/statustext/recv", self._text, qos_profile_sensor_data)

    def _record(self, name):
        def receive(msg):
            self.samples[name] = (time.monotonic(), msg)
            self.received.add(name)
            if name == "flow":
                stamp = rclpy.time.Time.from_msg(msg.header.stamp).nanoseconds
                self.flow_stamps.append((time.monotonic(), stamp))
        return receive

    def _text(self, msg):
        if msg.severity <= 4 and any(key in msg.text.lower() for key in ("preflight", "prearm", "pre-arm")):
            self.preflight_errors.add(msg.text)

    def recent(self, name, now):
        sample = self.samples.get(name)
        return sample[1] if sample and now - sample[0] <= SAMPLE_WINDOW_SEC else None

    def _state(self, message: State) -> None:
        self.received.add("mavros")
        if self.connected and not message.connected:
            self.received.discard("pose")
            self.local_pose = None
            self.vision_pose = None
            self.samples.clear()
            self.flow_stamps.clear()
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
        p, q = message.pose.position, message.pose.orientation
        if all(map(math.isfinite, (p.x, p.y, p.z, q.w, q.x, q.y, q.z))) and math.hypot(q.w, q.x, q.y, q.z) > 0:
            self.received.add("pose")
        else:
            self.received.discard("pose")

    def _vision_pose(self, message: PoseStamped | PoseWithCovarianceStamped) -> None:
        self.vision_pose = (time.monotonic(), message)

    def vision_enabled(self) -> bool:
        # Ignore force-init-only publishers.
        return any(s.node_name == "vpe_publisher" for s in self.get_subscriptions_info_by_topic("/aruco_map/pose"))

    def vision_status(self, now: float) -> tuple[bool, str] | None:
        if self.local_pose is None or self.vision_pose is None or not self.recent("board", now):
            return None
        local_at, local = self.local_pose
        vision_at, vision = self.vision_pose
        if now - min(local_at, vision_at) > POSE_PAIR_MAX_AGE:
            return None
        if not local.header.frame_id or local.header.frame_id != vision.header.frame_id:
            return False, f"frame mismatch ({local.header.frame_id!r} vs {vision.header.frame_id!r})"
        v = vision.pose.pose if isinstance(vision, PoseWithCovarianceStamped) else vision.pose
        p = local.pose
        delta_xy = math.hypot(v.position.x - p.position.x, v.position.y - p.position.y)
        delta_z = abs(v.position.z - p.position.z)

        def yaw(q):
            return math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))

        delta_yaw = abs(math.degrees(math.remainder(yaw(v.orientation) - yaw(p.orientation), math.tau)))
        detail = f"XY {delta_xy:.2f} m, Z {delta_z:.2f} m, yaw {delta_yaw:.1f} deg"
        return delta_xy <= 0.5 and delta_z <= 0.5 and delta_yaw <= 8, detail

    def report_inputs(self, now, camera):
        missing = SERVICES.difference(name for name, _ in self.get_service_names_and_types())
        report(not missing, "Services", ", ".join(sorted(missing)) if missing else "available")
        ok = not missing
        for error in sorted(self.preflight_errors):
            report(False, "PX4", error)
        for frame in ["base_link", "body"] + (["main_camera_optical"] if camera else []):
            valid = self.buffer.can_transform("map", frame, rclpy.time.Time())
            report(valid, "TF", f"map -> {frame}")
            ok &= valid
        imu = self.recent("imu", now)
        valid = imu is not None and imu.orientation_covariance[0] != -1
        report(valid, "IMU", "attitude available" if valid else "no recent attitude")
        ok &= valid
        if self.local_pose:
            q = self.local_pose[1].pose.orientation
            tilt = math.degrees(math.acos(max(-1, min(1, 1 - 2 * (q.x*q.x + q.y*q.y)))))
            report(tilt <= 2, "Level", f"tilt {tilt:.1f} deg", warn_only=True)
        velocity, rates = self.recent("velocity", now), self.recent("rates", now)
        if velocity is None or rates is None:
            report(False, "Velocity", "missing local or body velocity")
            ok = False
        else:
            v, w = velocity.twist.linear, rates.twist.angular
            valid = all(map(math.isfinite, (v.x, v.y, v.z, w.x, w.y, w.z)))
            ok &= valid
            stationary = math.hypot(v.x, v.y) <= 0.1 and max(map(abs, (v.z, w.x, w.y, w.z))) <= 0.1
            report(valid and stationary, "Velocity", f"{math.hypot(v.x, v.y, v.z):.2f} m/s, "
                   f"{math.hypot(w.x, w.y, w.z):.2f} rad/s", warn_only=valid)
        if camera:
            info = self.recent("camera_info", now)
            valid = bool(info and info.k[0] > 0 and info.k[4] > 0 and info.p[0] > 0 and
                         info.p[5] > 0 and (info.width, info.height) == self.camera_size)
            report(valid, "Calibration", "camera_info matches image" if valid else "missing or invalid camera_info")
            ok &= valid
        vision = self.vision_status(now)
        if self.count_publishers(FLOW_TOPIC) and camera:
            flow = self.recent("flow", now)
            stamps = [stamp for t, stamp in self.flow_stamps if now - t <= SAMPLE_WINDOW_SEC]
            valid = (flow is not None and len(set(stamps)) >= 2 and 0 < flow.integration_time_us <= 100000
                     and all(map(math.isfinite, (flow.integrated_x, flow.integrated_y,
                                                  flow.integrated_xgyro, flow.integrated_ygyro))))
            suppressed = vision is not None
            detail = (f"dt {flow.integration_time_us} us, quality {flow.quality}" if flow else
                      "vision stream active" if suppressed else "no recent measurements")
            report(valid, "Optical flow", detail, warn_only=suppressed)
            ok &= valid or suppressed
        markers = self.recent("markers", now)
        if markers is not None:
            report(bool(markers.markers), "Detected markers", str(len(markers.markers)), warn_only=True)
        if self.vision_enabled():
            report(vision is not None and vision[0], "VPE", vision[1] if vision else
                   "no recent board, vision and local pose pair", warn_only=True)
        return ok and not self.preflight_errors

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


def _report_estimator(params: dict[str, int | float], flow: bool, vision: bool) -> bool:
    group = params.get(ESTIMATOR_GROUP)
    estimator = ESTIMATORS.get(group)
    if estimator is None:
        detail = ("SYS_MC_EST_GROUP missing"
                  if group is None else f"unsupported SYS_MC_EST_GROUP={group:g}, expected 1 (LPE) or 2 (EKF2)")
        report(False, "Estimator", detail)
        return False
    report(True, "Estimator", f"{estimator} (SYS_MC_EST_GROUP={group:g}, restart required after a PX4 change)")

    mask = "LPE_FUSION" if group == 1 else "EKF2_AID_MASK"
    required = 0
    expected = {}
    if flow:
        required |= 1 << 1
        expected["SENS_FLOW_ROT"] = 0
        if group == 1:
            required |= 1 << 6
            expected["LPE_FLW_SCALE"] = 1
        else:
            expected["EKF2_OF_DELAY"] = 0
    if vision:
        required |= (1 << 2) if group == 1 else (1 << 3) | (1 << 4)
        expected["LPE_VIS_DELAY" if group == 1 else "EKF2_EV_DELAY"] = 0
    bits = int(params.get(mask, 0))
    checks = [(mask, mask in params and bits & required == required, f"bits {required:#x} enabled")]
    checks.extend((name, params.get(name) == value, str(value)) for name, value in expected.items())
    for name in ESTIMATOR_PARAMS[group]:
        if name != mask and name not in expected:
            report(name in params, name, str(params.get(name, "unavailable")), warn_only=True)
    if group == 2:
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
    required = {"mavros", "pose", "imu", "velocity", "rates"}
    if not parsed.skip_camera:
        required.update(("camera", "camera_info"))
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
            if not parsed.skip_camera and node.vision_status(now) is None and (
                node.vision_enabled() or (node.count_publishers(FLOW_TOPIC) and len(node.flow_stamps) < 2)
            ):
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
        estimator_ok = _report_estimator(node.params, bool(node.count_publishers(FLOW_TOPIC)), node.vision_enabled())
        inputs_ok = node.report_inputs(now, not parsed.skip_camera)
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
        _report_cpu_status()

        preflight_ok = all((fcu_ok, pose_ok, estimator_ok, timesync_ok, inputs_ok,
                            cam_ok or parsed.skip_camera, rng_ok or parsed.skip_rangefinder,
                            led_ok or parsed.skip_led))
        return 0 if preflight_ok else 1
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
