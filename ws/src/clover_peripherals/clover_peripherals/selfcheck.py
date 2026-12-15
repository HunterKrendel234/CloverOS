#!/usr/bin/env python3
"""Check Clover's ROS 2 links, PX4 estimator settings and hardware before flight."""

from __future__ import annotations

import argparse
from collections import deque
import math
from pathlib import Path
from statistics import median, pstdev
import subprocess
import time

from clover_msgs.msg import LedState, MarkerArray
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, TwistStamped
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
from rclpy.time import Time
from sensor_msgs.msg import BatteryState, CameraInfo, Image, Imu, Range
from tf2_ros import Buffer, TransformListener

from clover_peripherals.flight_checks import (
    ESTIMATOR_GROUP, ESTIMATORS, FLOW_TOPIC, board_for_vision, estimator_checks, finite_orientation,
    finite_pose, finite_vector, flow_status, flow_suppressed, level_status, pose_status, stamp_ns, velocity_status,
)


RANGE_TOPIC = "/rangefinder/range"
FCU_RANGE_TOPIC = "/mavros/distance_sensor/rangefinder"
ESTIMATOR_INFO = {
    1: ("ATT_W_MAG", "LPE_FUSION", "LPE_VIS_XY", "LPE_VIS_Z", "LPE_FLW_R", "LPE_FLW_RR"),
    2: ("EKF2_HGT_MODE", "EKF2_RNG_AID", "EKF2_MIN_RNG", "EKF2_RNG_NOISE",
        "EKF2_EVA_NOISE", "EKF2_EVP_NOISE", "MPC_THR_HOVER"),
}
VISION_POSE_TOPIC = "/mavros/vision_pose/pose"
VISION_COV_TOPIC = "/mavros/vision_pose/pose_cov"
SAMPLE_WINDOW_SEC = 2.0
POSE_PAIR_MAX_AGE = 0.25
TIMESYNC_RTT_LIMIT_MS = 10.0  # Matches the MAVROS time plugin's max_rtt_sample.
MODE_SWITCH_REJECTED = 10503063  # PX4 v1.13.3 commander_modeswitch_not_avail.
# MAVROS exposes the low 24 bits of PX4's FNV-1a event ID.
BATTERY_EMERGENCIES = {2186304, 3227715}  # commander_bat_emerg and commander_bat_emerg_act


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
        if stamp_ns > 0 and now - received_at <= SAMPLE_WINDOW_SEC:
            unique.setdefault(stamp_ns, (received_at, _range_reading(message)))
    return unique


def _sample_rate(samples: dict[int, tuple[float, float | None]]) -> float:
    if len(samples) < 2:
        return 0.0
    first, _ = next(iter(samples.values()))
    last, _ = next(reversed(samples.values()))
    return (len(samples) - 1) / (last - first) if last > first else 0.0


class Selfcheck(Node):
    def __init__(self, *, require_flow=False, require_vision=False) -> None:
        super().__init__("clover_selfcheck")
        self.require_flow = require_flow
        self.require_vision = require_vision
        self.received: set[str] = set()
        self.connected = False
        self.armed = False
        self.mode = ""
        self.battery_voltage: float | None = None
        self.camera_size: tuple[int, int] | None = None
        self.camera_frame = ""
        self.aruco_markers_count: int | None = None
        self.led_effect: str = ""
        self.range_samples: deque[tuple[float, Range]] = deque(maxlen=128)
        self.fcu_range = None
        self.rtt_samples: deque[tuple[float, float]] = deque(maxlen=64)
        self.local_pose: tuple[float, PoseStamped] | None = None
        self.local_velocity = None
        self.body_velocity = None
        self.vision_pose: tuple[float, PoseStamped | PoseWithCovarianceStamped] | None = None
        self.flow_samples = deque(maxlen=256)
        self.image_stamps = deque(maxlen=256)
        self.calibration = None
        self.board_samples = deque(maxlen=256)
        self.imu = None
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.mode_switch_rejected = False
        self.battery_emergency = None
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
        self.create_subscription(TwistStamped, "/mavros/local_position/velocity_local", self._local_velocity,
                                 qos_profile_sensor_data)
        self.create_subscription(TwistStamped, "/mavros/local_position/velocity_body", self._body_velocity,
                                 qos_profile_sensor_data)
        self.create_subscription(PoseStamped, VISION_POSE_TOPIC, self._vision_pose, qos_profile_sensor_data)
        self.create_subscription(PoseWithCovarianceStamped, VISION_COV_TOPIC, self._vision_pose, qos_profile_sensor_data)
        self.create_subscription(Range, RANGE_TOPIC, self._range, qos_profile_sensor_data)
        self.create_subscription(Range, FCU_RANGE_TOPIC, self._fcu_range, qos_profile_sensor_data)
        self.create_subscription(TimesyncStatus, "/mavros/timesync_status", self._timesync, qos_profile_sensor_data)
        self.create_subscription(StatusEvent, "/mavros/status_event", self._status_event, qos_profile_sensor_data)
        self.create_subscription(
            OpticalFlowRad, FLOW_TOPIC, lambda msg: self.flow_samples.append((time.monotonic(), msg)),
            qos_profile_sensor_data)
        self.create_subscription(CameraInfo, "/main_camera/camera_info", self._info, qos_profile_sensor_data)
        self.create_subscription(Imu, "/mavros/imu/data", self._imu, qos_profile_sensor_data)
        self.create_subscription(PoseWithCovarianceStamped, "/aruco_map/pose", self._board, qos_profile_sensor_data)
        self.create_subscription(Image, "/main_camera/image_raw", self._camera, qos_profile_sensor_data)
        self.create_subscription(LedState, "/led/state", self._led, latched_qos)
        self.create_subscription(MarkerArray, "/aruco_map/map", self._aruco_map, latched_qos)

    def _state(self, message: State) -> None:
        self.received.add("mavros")
        if self.connected and not message.connected:
            self.received.discard("pose")
            self.local_pose = None
            self.local_velocity = None
            self.body_velocity = None
            self.vision_pose = None
            self.fcu_range = None
            self.flow_samples.clear()
            self.board_samples.clear()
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

    def _fcu_range(self, message: Range) -> None:
        self.fcu_range = (time.monotonic(), _range_reading(message))

    def range_status(self, now: float) -> tuple[bool, str]:
        samples = _range_samples(self.range_samples, now)
        rate = _sample_rate(samples)
        detail = f"{RANGE_TOPIC} {rate:.2f} Hz"
        fresh_count = sum(now - received_at <= SAMPLE_WINDOW_SEC for received_at, _ in self.range_samples)
        stamps = list(samples)
        if fresh_count != len(samples) or any(b <= a for a, b in zip(stamps, stamps[1:])):
            return False, f"duplicate, missing or reversed measurement timestamp ({detail})"
        if not rate:
            return False, f"need two fresh stamped samples ({detail})"
        if any(value is None for _, value in samples.values()):
            return False, f"invalid reading ({detail})"
        values = [value for _, value in samples.values()]
        return True, (f"{values[-1]:.2f} m, {len(samples)} samples ({detail}), "
                      f"min {min(values):.2f}, max {max(values):.2f}, std {pstdev(values):.3f} m")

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
        if message.px4_id in BATTERY_EMERGENCIES and self.battery_emergency is None:
            self.battery_emergency = message.px4_id
            report(False, "PX4", f"EVENT {message.px4_id} emergency battery warning")
        elif message.px4_id == MODE_SWITCH_REJECTED and not self.mode_switch_rejected:
            self.mode_switch_rejected = True
            report(False, "PX4", "flight mode switch rejected. Check the position estimate and estimator inputs.",
                   warn_only=True)

    def _local_pose(self, message: PoseStamped) -> None:
        self.local_pose = (time.monotonic(), message)
        if stamp_ns(message) > 0 and finite_pose(message.pose):
            self.received.add("pose")
        else:
            self.received.discard("pose")

    def _vision_pose(self, message: PoseStamped | PoseWithCovarianceStamped) -> None:
        self.vision_pose = (time.monotonic(), message)

    def _local_velocity(self, message: TwistStamped) -> None:
        self.local_velocity = (time.monotonic(), message.twist.linear)

    def _body_velocity(self, message: TwistStamped) -> None:
        self.body_velocity = (time.monotonic(), message.twist.angular)

    def velocity_result(self, now):
        if (self.local_velocity is None or self.body_velocity is None or
                now - min(self.local_velocity[0], self.body_velocity[0]) > 1.0):
            return False, "missing fresh local or body velocity"
        return velocity_status(self.local_velocity[1], self.body_velocity[1])

    def _info(self, msg):
        self.calibration = msg

    def _imu(self, msg):
        valid = (stamp_ns(msg) > 0 and finite_orientation(msg.orientation) and
                 finite_vector(msg.angular_velocity) and finite_vector(msg.linear_acceleration))
        self.imu = (time.monotonic(), msg) if valid else None

    def _board(self, msg):
        self.board_samples.append((time.monotonic(), msg))

    def matched_board(self, now):
        if self.vision_pose is None or now - self.vision_pose[0] > POSE_PAIR_MAX_AGE:
            return None
        boards = (board for when, board in reversed(self.board_samples) if now - when <= POSE_PAIR_MAX_AGE)
        return board_for_vision(boards, self.vision_pose[1])

    def vision_enabled(self):
        # A force-init publisher can exist even when board localization is disabled.
        return self.require_vision or any(endpoint.node_name == "vpe_publisher" for endpoint in
                                          self.get_subscriptions_info_by_topic("/aruco_map/pose"))

    def flow_enabled(self):
        return self.require_flow or bool(self.count_publishers(FLOW_TOPIC))

    def flow_result(self, now):
        samples = [msg for when, msg in self.flow_samples if now - when <= SAMPLE_WINDOW_SEC]
        images = [stamp for when, stamp in self.image_stamps if now - when <= SAMPLE_WINDOW_SEC]
        # A force-init zero has no matching board measurement. The optional
        # pose_cov output does not trigger optical_flow's PoseStamped subscriber.
        suppressed = (bool(images) and self.vision_pose is not None and
                      isinstance(self.vision_pose[1], PoseStamped) and
                      flow_suppressed(images[-1], self.vision_pose[1], self.matched_board(now)) and
                      any(ep.node_name == "optical_flow" for ep in
                          self.get_subscriptions_info_by_topic(VISION_POSE_TOPIC)))
        return flow_status(samples, images, suppressed=suppressed, require_flow=self.require_flow,
                           last_age=now - self.flow_samples[-1][0] if self.flow_samples else math.inf,
                           min_quality=self.params.get("LPE_FLW_QMIN" if self.params.get(ESTIMATOR_GROUP) == 1
                                                       else "EKF2_OF_QMIN", math.nan))

    def vision_result(self, now):
        if self.local_pose is None or self.vision_pose is None:
            return False, "missing local or vision pose"
        if self.matched_board(now) is None:
            return False, "no fresh board observation matching the VPE stamp; show a mapped marker"
        local_at, local = self.local_pose
        vision_at, vision = self.vision_pose
        if (now - min(local_at, vision_at) > POSE_PAIR_MAX_AGE or
                abs(stamp_ns(local) - stamp_ns(vision)) > POSE_PAIR_MAX_AGE * 1e9):
            return False, "local and vision pose timestamps do not overlap"
        if not local.header.frame_id or local.header.frame_id != vision.header.frame_id:
            return False, f"frame mismatch ({local.header.frame_id!r} vs {vision.header.frame_id!r})"
        return pose_status(local.pose, vision.pose.pose if isinstance(vision, PoseWithCovarianceStamped) else vision.pose)

    def camera_result(self, now):
        info = self.calibration
        if not self.image_stamps or now - self.image_stamps[-1][0] > SAMPLE_WINDOW_SEC:
            return False, "no recent /main_camera/image_raw"
        if (info is None or not info.header.frame_id or info.header.frame_id != self.camera_frame or
                stamp_ns(info) <= 0 or (info.width, info.height) != self.camera_size or
                min(info.k[0], info.k[4]) <= 0 or not all(math.isfinite(x) for x in (*info.k, *info.d)) or
                stamp_ns(info) not in {s for t, s in self.image_stamps if now - t <= SAMPLE_WINDOW_SEC}):
            return False, "missing or inconsistent camera calibration"
        return True, f"{info.width}x{info.height} {info.distortion_model}"

    def tf_result(self, camera, ranging, vision):
        required = []
        if self.local_pose is None:
            return False, "no local pose for stamped TF lookup"
        pose = self.local_pose[1]
        required.extend([(pose.header.frame_id, child, pose) for child in ("base_link", "body")])
        if camera and self.calibration is not None:
            required.append(("base_link", self.calibration.header.frame_id, self.calibration))
        if ranging and self.range_samples:
            sample = self.range_samples[-1][1]
            required.append(("base_link", sample.header.frame_id, sample))
        if vision:
            board = self.matched_board(time.monotonic())
            if board is None:
                return False, "no stamped board pose for vision TF lookup"
            required.append(("aruco_map_detected", "base_link", board))
        missing = [f"{parent} <- {child}" for parent, child, sample in required
                   if not parent or not child or not self.tf.can_transform(parent, child, Time.from_msg(sample.header.stamp))]
        return not missing, ", ".join(missing) if missing else "all stamped transforms available"

    def missing_parameters(self):
        if ESTIMATOR_GROUP not in self.params:
            return (ESTIMATOR_GROUP,)
        names = {name for name, _, _ in estimator_checks(
            self.params, self.flow_enabled(), self.vision_enabled())}
        return tuple(sorted(names.difference(self.params)))

    def poll_parameters(self, now: float) -> None:
        # GetParameters reads the MAVROS cache. A forced ParamPull would add serial traffic.
        if not self.connected:
            return
        if self.param_future is not None and self.param_future.done():
            try:
                response = self.param_future.result()
                for name, value in zip(self.param_request, response.values):
                    number = parameter_value_to_python(value)
                    if type(number) in (int, float) and math.isfinite(number):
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
            # Optional estimator settings are diagnostic only. Fetch them with
            # required parameters without blocking preflight on an absent key.
            extra = ESTIMATOR_INFO.get(self.params.get(ESTIMATOR_GROUP), ())
            self.param_request = tuple(dict.fromkeys((*missing, *extra)))
            self.param_future = self.param_client.call_async(GetParameters.Request(names=list(self.param_request)))
            self.next_param_request = now + 2.0

    def _camera(self, message: Image) -> None:
        self.image_stamps.append((time.monotonic(), stamp_ns(message)))
        self.received.add("camera")
        self.camera_size = (int(message.width), int(message.height))
        self.camera_frame = message.header.frame_id

    def _led(self, message: LedState) -> None:
        self.received.add("led")
        self.led_effect = str(message.effect or "off")

    def _aruco_map(self, message: MarkerArray) -> None:
        self.aruco_markers_count = len(message.markers)


def _report_estimator(params, flow, vision):
    checks = list(estimator_checks(params, flow, vision))
    for name, ok, expectation in checks:
        report(ok, name, f"{params.get(name, 'unavailable')} (expected {expectation})")
    group = params.get(ESTIMATOR_GROUP)
    report(group in ESTIMATORS, "Estimator", ESTIMATORS.get(group, "unavailable"))
    for name in ESTIMATOR_INFO.get(group, ()):
        if name in params and not any(key == name for key, _, _ in checks):
            print(f"[INFO] {name}: {params[name]}", flush=True)
    return group in ESTIMATORS and all(ok for _, ok, _ in checks)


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
    parser.add_argument("--require-flow", action="store_true", help="require the outgoing optical flow stream")
    parser.add_argument("--require-vision", action="store_true", help="require board observations and VPE")
    parsed = parser.parse_args(args)
    if not math.isfinite(parsed.timeout) or parsed.timeout <= 0:
        parser.error("--timeout must be finite and positive")

    rclpy.init(args=[])
    node = Selfcheck(require_flow=parsed.require_flow, require_vision=parsed.require_vision)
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
            if node.imu is None or now - node.imu[0] > SAMPLE_WINDOW_SEC:
                continue
            if not node.velocity_result(now)[0] or not level_status(node.local_pose[1].pose)[0]:
                continue
            if node.missing_parameters() or not node.timesync_status(now)[0]:
                continue
            if not parsed.skip_rangefinder and not node.range_status(now)[0]:
                continue
            if not parsed.skip_camera and not node.camera_result(now)[0]:
                continue
            if node.flow_enabled() and not node.flow_result(now)[0]:
                continue
            if node.vision_enabled() and not node.vision_result(now)[0]:
                continue
            if not node.tf_result(not parsed.skip_camera, not parsed.skip_rangefinder, node.vision_enabled())[0]:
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
        flow = node.flow_enabled()
        vision = node.vision_enabled()
        estimator_ok = _report_estimator(node.params, flow, vision)
        timesync_ok, timesync_detail = node.timesync_status(now)
        report(timesync_ok, "Timesync", timesync_detail)
        if node.battery_voltage is not None:
            report(node.battery_voltage >= 10.5, "Battery", f"{node.battery_voltage:.2f} V", warn_only=True)
        cam_ok, cam_detail = node.camera_result(now)
        report(cam_ok, "Camera", cam_detail, warn_only=parsed.skip_camera)
        rng_ok, rng_detail = node.range_status(now)
        report(rng_ok, "Rangefinder", rng_detail, warn_only=parsed.skip_rangefinder)
        if not parsed.skip_rangefinder:
            # FCU telemetry uses id 0, independent of the Pi's id 1 input.
            distance = (node.fcu_range[1] if node.fcu_range is not None
                        and now - node.fcu_range[0] <= SAMPLE_WINDOW_SEC else None)
            report(distance is not None, "PX4 range (id 0)", f"{distance:.2f} m" if distance is not None
                   else f"no fresh valid {FCU_RANGE_TOPIC}", warn_only=True)
        led_ok = "led" in node.received
        report(led_ok, "LED", f"active ({node.led_effect})" if led_ok else "no /led/state", warn_only=parsed.skip_led)
        if node.aruco_markers_count is not None:
            report(node.aruco_markers_count > 0, "ArUco map", f"{node.aruco_markers_count} markers loaded", warn_only=True)
        imu_ok = node.imu is not None and now - node.imu[0] <= SAMPLE_WINDOW_SEC
        report(imu_ok, "IMU", "receiving" if imu_ok else "no recent finite /mavros/imu/data")
        checks = [("TF", node.tf_result(not parsed.skip_camera, not parsed.skip_rangefinder, vision)),
                  ("Velocity at rest", node.velocity_result(now))]
        if pose_ok:
            checks.append(("Level", level_status(node.local_pose[1].pose)))
        if flow:
            checks.append(("Optical flow", node.flow_result(now)))
        if vision:
            checks.append(("Board and VPE", node.vision_result(now)))
        for name, (ok, detail) in checks:
            report(ok, name, detail)
        _report_cpu_status()

        preflight_ok = all((fcu_ok, pose_ok, estimator_ok, timesync_ok, imu_ok, node.battery_emergency is None,
                            all(ok for _, (ok, _) in checks),
                            cam_ok or parsed.skip_camera, rng_ok or parsed.skip_rangefinder,
                            led_ok or parsed.skip_led))
        return 0 if preflight_ok else 1
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
