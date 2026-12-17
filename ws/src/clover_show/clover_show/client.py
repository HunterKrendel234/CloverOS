"""ROS 2 drone-side client speaking the original CopterExpress Show protocol."""

from __future__ import annotations

import logging
import math
import os
import re
import socket
import subprocess
import struct
import threading
import time
from collections.abc import Callable
from copy import copy
from dataclasses import replace
from pathlib import Path, PureWindowsPath
from typing import Any

import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import TransformStamped
from geographiclib.geodesic import Geodesic
from mavros_msgs.msg import Altitude, State
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import BatteryState
from std_msgs.msg import Bool, Float64
from tf2_ros import StaticTransformBroadcaster

from .animation import Animation, Frame
from .config import ShowConfig, atomic_write, config_spec
from .protocol import StreamDecoder, create_action_message, create_response, discovery_endpoint
from .ros_control import FCU_STATE_TIMEOUT, CloverControl, FrameCancelled, FrameServiceError


LOG = logging.getLogger("clover_show.client")
DEFAULT_CONFIG = "/home/clover/clever-show/client.ini"
MAV_STATE_NAMES = {
    0: "UNINIT", 1: "BOOT", 2: "CALIBRATING", 3: "STANDBY", 4: "ACTIVE",
    5: "CRITICAL", 6: "EMERGENCY", 7: "POWEROFF", 8: "TERMINATION",
}


def _config_directory() -> Path:
    try:
        return Path(get_package_share_directory("clover_show")) / "config"
    except LookupError:
        return Path(__file__).resolve().parents[1] / "config"


def _valid_position(telemetry: Any) -> bool:
    return bool(telemetry and telemetry.connected and all(
        math.isfinite(value) for value in (telemetry.x, telemetry.y, telemetry.z)))


def _require_service_success(response: Any, action: str) -> None:
    if response is None:
        raise RuntimeError(f"No service response ({action}), outcome unknown")
    if not response.success:
        raise RuntimeError(f"{response.message or 'Request rejected'} ({action})")


def _quaternion(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy)


class SequenceRunner:
    """Cancelable/pauseable absolute-time frame scheduler used by remote show commands."""

    def __init__(self, execute, *, condition: threading.Condition | None = None):
        self._execute = execute
        self._condition = condition if condition is not None else threading.Condition()
        self._thread: threading.Thread | None = None
        self._frames: list[Frame] = []
        self._next_at = 0.0
        self._stop_count = 0
        self._failure_count = 0
        self._cancelled = False
        self._paused = False
        self._closed = False
        self.height_session: str | None = None
        self.last_task = "No task"

    @property
    def stop_count(self) -> int:
        with self._condition:
            # A frame failure invalidates a Start already collecting telemetry.
            return self._stop_count + self._failure_count

    def start(self, frames: list[Frame] | Callable[[], list[Frame]], start_at: float, *, stop_count: int | None = None,
              preflight: Callable[[], str] | None = None) -> None:
        if not math.isfinite(start_at):
            raise ValueError("Animation start time must be finite")
        with self._condition:
            # Never stop a newer queue on behalf of an obsolete Start.
            if self._closed or (stop_count is not None and stop_count != self.stop_count):
                return
            self.stop()
            stops = self._stop_count
            thread = self._thread
        if stop_count is not None and thread and thread.is_alive():
            # A previous RPC can still be in flight. Its result (including
            # failure) must precede the next run, without blocking Stop.
            def replace_after_result():
                thread.join()
                self.start(frames, start_at, stop_count=stop_count + 1, preflight=preflight)

            threading.Thread(target=replace_after_result, daemon=True).start()
            return
        if thread and thread is not threading.current_thread():
            thread.join()
        with self._condition:
            if self._closed or self._stop_count != stops:
                return
            # Prepared launches must also survive the previous frame's result.
            # An immediate operator land has no preparation token.
            if stop_count is not None and self.stop_count != stop_count + 1:
                LOG.warning("Discarded a show start interrupted during preparation")
                return
            prepare = frames if callable(frames) else None
            self._frames = [] if prepare else list(frames)
            self._next_at = start_at
            self._cancelled = False
            self._paused = False
            self.last_task = "Checking height" if preflight else "No task"
            self._thread = threading.Thread(target=self._run, args=(preflight, prepare),
                                            name="clever-show-animation", daemon=True)
            self._thread.start()

    @property
    def cancelled(self) -> bool:
        with self._condition:
            return self._cancelled

    def stop(self, *, wait: bool = False, close: bool = False) -> None:
        with self._condition:
            self._stop_count += 1
            self._cancelled = True
            self._closed |= close
            self._condition.notify_all()
            thread = self._thread
        if wait and thread and thread is not threading.current_thread():
            thread.join()

    def pause(self) -> None:
        with self._condition:
            self._paused = True
            self._condition.notify_all()

    def resume(self, start_at: float | None = None) -> None:
        if start_at is not None and not math.isfinite(start_at):
            raise ValueError("Animation resume time must be finite")
        with self._condition:
            if self._paused:
                self._next_at = max(self._next_at, start_at or time.time())
            self._paused = False
            self._condition.notify_all()

    def _run(self, preflight: Callable[[], str] | None, prepare: Callable[[], list[Frame]] | None) -> None:
        failure = None
        frame = None
        try:
            # Keep the TCP reader free for Stop. Check before the absolute
            # schedule, outside the queue lock, without adding a CSV frame.
            if prepare and not self.cancelled:
                frames = prepare()
                with self._condition:
                    if self._cancelled:
                        return
                    self._frames = list(frames)
                    self._condition.notify_all()
            if preflight and not self.cancelled and any(
                    f.action not in ("stand", "led_off") for f in self._frames):
                self.height_session = preflight()
            for index, frame in enumerate(self._frames):
                with self._condition:
                    while not self._cancelled:
                        if self._paused:
                            self.last_task = "paused"
                            self._condition.wait()
                            continue
                        remaining = self._next_at - time.time()
                        if remaining <= 0:
                            break
                        self.last_task = f"{frame.action} in {remaining:.1f} s"
                        self._condition.wait(timeout=min(remaining, 0.2))
                    if self._cancelled:
                        return
                    self._next_at += frame.delay
                    # Preserve the absolute CSV clock. Never compress several
                    # overdue motion frames into one burst or omit a waypoint.
                    if (frame.action in ("fly", "arm", "reach_arm", "takeoff", "reach") and frame.delay > 0
                            and index + 1 < len(self._frames) and self._frames[index + 1].action in ("fly", "land")
                            and self._next_at <= time.time()):
                        raise FrameServiceError("Missed CSV motion deadline after delayed service response")
                    self.last_task = frame.action
                self._execute(frame)
        except FrameCancelled:
            return
        except Exception as exc:
            # A stop during discovery supersedes a failure before submission.
            # Preserve refusals and unknown outcomes of requests already sent.
            if (frame is None or isinstance(exc, FrameServiceError)) and self.cancelled:
                return
            action = "start" if frame is None else f"{frame.action} #{frame.number}"
            failure = f"Error {action}: {exc}"
            LOG.exception("Animation %s failed", action)
        finally:
            with self._condition:
                # The server polls last_task. Keep the failure visible until the next run.
                self._frames.clear()
                self.height_session = None
                if failure:
                    self._cancelled = True
                    self._failure_count += 1
                self.last_task = failure or "No task"


class CloverShowNode(Node):
    def __init__(self, config_path: str | None = None):
        super().__init__("clover_show_client")
        self.config_path = Path(config_path or os.environ.get("CLOVER_SHOW_CONFIG", DEFAULT_CONFIG))
        if not self.config_path.exists():
            atomic_write(self.config_path, (_config_directory() / "client.ini").read_bytes())
        self.config = ShowConfig(self.config_path)
        self.data_dir = self.config_path.parent
        self.animation_path = self.data_dir / "animation.csv"
        self._frame_condition = threading.Condition()
        self.control = CloverControl(self, frame_dispatch=self._dispatch_frame_request)
        self.fcu_state: State | None = None
        self._state_received = -math.inf
        self._offboard_seen = False
        self._landing = False
        self._emergency = False
        self.battery_state: BatteryState | None = None
        self._battery_received = -math.inf
        self._telemetry_lock = threading.Lock()
        self._sensor_session = 0
        self._next_sensor_check = 0.0
        self._calibration = "NO_INFO"
        self._battery_params = [None] * 3
        self.amsl_altitude = math.nan
        self._altitude_received = -math.inf
        self.compass_heading = math.nan
        self._compass_received = -math.inf
        self.git_version = self._git_version()
        self.static_broadcaster = StaticTransformBroadcaster(self)
        self.runner = SequenceRunner(self.execute_frame, condition=self._frame_condition)
        self.create_subscription(State, "/mavros/state", self._state_callback, qos_profile_sensor_data)
        self.create_subscription(Bool, "/emergency", self._emergency_callback, 10)
        self.create_subscription(BatteryState, "/mavros/battery", self._battery_callback, qos_profile_sensor_data)
        self.create_subscription(Altitude, "/mavros/altitude", self._altitude_callback,
                                 qos_profile_sensor_data)
        self.create_subscription(Float64, "/mavros/global_position/compass_hdg", self._compass_callback,
                                 qos_profile_sensor_data)
        self.network = ShowNetworkClient(self)
        self.create_timer(1.0, self._publish_gps_frame, callback_group=MutuallyExclusiveCallbackGroup())
        self.reload_animation()
        self.get_logger().info(f"Clever Show ROS 2 client ready; animation: {self.animation.state}")

    def reload_animation(self) -> None:
        self.animation = Animation(self.animation_path, self.config)
        if self.config.flight_frame_id == "floor":
            self._publish_floor_frame()

    def _state_callback(self, message: State) -> None:
        with self._frame_condition:
            now = time.monotonic()
            # A fresh heartbeat must not revive work prepared before a gap.
            gap = (self.fcu_state is not None and self.fcu_state.connected and
                   now - self._state_received > FCU_STATE_TIMEOUT)
            self.fcu_state = message
            self._state_received = now
            offboard = message.connected and message.armed and message.mode == "OFFBOARD"
            if gap or not message.connected:
                self.runner.stop()
            elif self._landing:
                # OFFBOARD may continue until AUTO.LAND, but returning to it after
                # another mode or a disarm must not resume a pending landing.
                if message.armed and message.mode != "AUTO.LAND" and not (self._offboard_seen and offboard):
                    self.runner.stop()
            elif self._offboard_seen and not offboard:
                self.runner.stop()
            self._offboard_seen = offboard

    def _emergency_callback(self, message: Bool) -> None:
        with self._frame_condition:
            self._emergency = message.data
            if self._emergency:
                self.runner.stop()

    def connected_state(self) -> State | None:
        state = self.fcu_state
        if state and state.connected and time.monotonic() - self._state_received <= FCU_STATE_TIMEOUT:
            return state
        return None

    def _battery_callback(self, message: BatteryState) -> None:
        self.battery_state = message
        self._battery_received = time.monotonic()

    def _altitude_callback(self, message: Altitude) -> None:
        self.amsl_altitude = float(message.amsl)
        self._altitude_received = time.monotonic()

    def _compass_callback(self, message: Float64) -> None:
        self.compass_heading = float(message.data)
        self._compass_received = time.monotonic()

    def _publish_floor_frame(self) -> None:
        translation = list(self.config.floor_frame_translation)
        rotation = [math.radians(float(value)) for value in self.config.floor_frame_rotation]
        if len(translation) != 3 or len(rotation) != 3:
            self.get_logger().error("FLOOR FRAME translation and rotation need three values")
            return
        message = TransformStamped()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = self.config.floor_frame_parent
        message.child_frame_id = self.config.flight_frame_id
        message.transform.translation.x, message.transform.translation.y, message.transform.translation.z = translation
        q = _quaternion(*rotation)
        message.transform.rotation.x, message.transform.rotation.y = q[0], q[1]
        message.transform.rotation.z, message.transform.rotation.w = q[2], q[3]
        self.static_broadcaster.sendTransform(message)

    def _publish_gps_frame(self) -> None:
        frame = self.config.flight_frame_id
        if (frame != "gps" and (frame != "floor" or self.config.floor_frame_parent != "gps")):
            return
        if time.monotonic() - min(self._altitude_received, self._compass_received) > FCU_STATE_TIMEOUT:
            return
        telemetry = self.control.get_telemetry("map")
        values = (self.amsl_altitude, self.compass_heading)
        if not _valid_position(telemetry) or not all(math.isfinite(value) for value in values):
            return
        coords = (telemetry.lat, telemetry.lon, telemetry.yaw)
        if not all(math.isfinite(value) for value in coords):
            return
        inverse = Geodesic.WGS84.Inverse(
            coords[0], coords[1], float(self.config.gps_frame_lat), float(self.config.gps_frame_lon))
        distance = inverse["s12"]
        azimuth = math.radians(inverse["azi1"])
        if not math.isfinite(distance) or not math.isfinite(azimuth):
            return
        dx, dy = distance * math.sin(azimuth), distance * math.cos(azimuth)
        z = 0.0
        if str(self.config.gps_frame_amsl) != "current":
            try:
                z = telemetry.z - self.amsl_altitude + float(self.config.gps_frame_amsl)
            except ValueError:
                self.get_logger().error("Wrong AMSL height in GPS FRAME config")
                return
        yaw = math.radians(self.compass_heading) + float(telemetry.yaw) - math.radians(
            float(self.config.gps_frame_yaw))
        message = TransformStamped()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = "map"
        message.child_frame_id = "gps"
        message.transform.translation.x = float(telemetry.x) + dx
        message.transform.translation.y = float(telemetry.y) + dy
        message.transform.translation.z = z
        q = _quaternion(0.0, 0.0, yaw)
        message.transform.rotation.x, message.transform.rotation.y = q[0], q[1]
        message.transform.rotation.z, message.transform.rotation.w = q[2], q[3]
        self.static_broadcaster.sendTransform(message)

    def telemetry(self) -> dict[str, Any]:
        # A requested snapshot and the periodic sampler share the sensor cache.
        # Do not expose a half-refreshed pair of calibration and battery parameters.
        with self._telemetry_lock:
            session = self.network.session
            if self._sensor_session != session:
                self._sensor_session = session
                self._next_sensor_check = 0.0
            return self._collect_telemetry()

    def _collect_telemetry(self) -> dict[str, Any]:
        state = self.connected_state()
        frame_id = self.config.flight_frame_id
        telemetry = self.control.get_telemetry(frame_id) if state else None
        position = "NO_POS"
        if _valid_position(telemetry):
            position = [round(value, 2) for value in (
                telemetry.x, telemetry.y, telemetry.z, math.degrees(telemetry.yaw))] + [frame_id]
        start_frame = self.animation.get_start_frame("fly")
        if start_frame:
            action = self.start_action(telemetry, state)
            start_position = [round(value, 2) for value in (
                start_frame.x, start_frame.y, start_frame.z, start_frame.yaw)] + [
                    action, round(self.animation.start_time, 2)]
        else:
            start_position = [math.nan, math.nan, math.nan, math.nan,
                              "error: can't get start pos in animation", math.nan]
        now = time.monotonic()
        if state and now >= self._next_sensor_check:
            calibration = self.calibration_status()
            battery_params = self.control.get_params("BAT_V_EMPTY", "BAT_V_CHARGED", "BAT_N_CELLS")
            self._calibration, self._battery_params = calibration, battery_params
            self._next_sensor_check = now + 5.0
        elif not state:
            self._next_sensor_check = 0.0
            self._battery_params = [None] * 3
        return {
            "git_version": self.git_version,
            "animation_info": [self.animation.id, self.animation.state],
            "battery": self.battery(telemetry) if state else (math.nan, math.nan),
            "armed": bool(state and state.armed),
            "fcu_status": MAV_STATE_NAMES.get(state.system_status, "NO_FCU") if state else "NO_FCU",
            "calibration_status": self._calibration if state else "NO_FCU",
            "mode": state.mode if state else "NO_FCU",
            "selfcheck": (self.selfcheck() or "OK") if state else ["NO_FCU"],
            "current_position": position,
            "start_position": start_position,
            "last_task": self.runner.last_task,
            "time_delta": time.time(),
            "config_version": f"{self.config.config_name} V{self.config.config_version}",
        }

    @staticmethod
    def _git_version() -> str:
        try:
            return subprocess.check_output(
                ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL, text=True, timeout=1).strip()
        except (OSError, subprocess.SubprocessError):
            try:
                return Path("/etc/clover-version").read_text(encoding="utf-8").strip() or "unknown"
            except OSError:
                return "unknown"

    def start_action(self, telemetry: Any, state: State | None) -> str:
        if not state or not _valid_position(telemetry):
            return "error: no telemetry data"
        return self.animation.get_start_action(
            telemetry.z, MAV_STATE_NAMES.get(state.system_status, "NO_FCU"))

    def battery(self, telemetry: Any) -> tuple[float, float]:
        voltage = telemetry.voltage if telemetry and telemetry.connected else math.nan
        percent = math.nan
        message = self.battery_state
        if message and time.monotonic() - self._battery_received <= 3.0:
            if not math.isfinite(voltage):
                voltage = message.voltage
            if 0 <= message.percentage <= 1:
                percent = message.percentage
        empty, charged, cells = self._battery_params
        if (not math.isfinite(percent) and math.isfinite(voltage) and
                None not in self._battery_params and cells > 0 and charged > empty):
            percent = max(0.0, min(1.0, (voltage / cells - empty) / (charged - empty)))
        return round(voltage, 2), round(percent, 2)

    def height_session(self) -> str:
        response = self.control.height_ready()
        if response is None:
            raise FrameServiceError("Height readiness unavailable")
        if not response.success:
            raise FrameServiceError(response.message or "Height reference is not ready")
        if not isinstance(response.message, str) or not response.message:
            raise FrameServiceError("Height session unavailable")
        return response.message

    def selfcheck(self) -> list[str]:
        service_names = (
            ("navigate", "/navigate"), ("set_position", "/set_position"),
            ("set_rates", "/set_rates"), ("set_mode", "/mavros/set_mode"),
            ("get_telemetry", "/get_telemetry"), ("arming", "/mavros/cmd/arming"),
            ("land", "/land"), ("param_get", "/mavros/param/get_parameters"),
        )
        failures = []
        for key, service_name in service_names:
            if not self.control.clients[key].service_is_ready():
                failures.append(f"[Ros services]: Err: ROS service {service_name} is not available!")
        if not self.connected_state():
            failures.append("[FCU connection]: Err: Flight controller is not connected!")
            return failures
        telemetry = self.control.get_telemetry("body")
        if telemetry is None or not telemetry.connected:
            return failures + ["[FCU connection]: Err: Flight telemetry is not available!"]
        try:
            self.height_session()
        except FrameServiceError as exc:
            failures.append(f"[Height]: Err: {exc}")
        for label, values, limit, prefix in (
            ("Linear velocity estimation", (telemetry.vx, telemetry.vy, telemetry.vz), 0.15,
             ("X", "Y", "Z")),
            ("Angular velocity estimation", (telemetry.pitch_rate, telemetry.roll_rate, telemetry.yaw_rate),
             0.05, ("Pitch", "Roll", "Yaw")),
        ):
            if any(not math.isfinite(value) for value in values):
                message = "Velocity estimation is not available" if label.startswith("Linear") else \
                    "Angular velocities estimation is not available"
                failures.append(f"[{label}]: Err: {message}")
            else:
                for axis, value in zip(prefix, values):
                    if abs(value) >= limit:
                        suffix = "m/s" if label.startswith("Linear") else "rad/s"
                        failures.append(f"[{label}]: Err: {axis} velocity estimation: {float(value):.3f} {suffix}")
        angles = (telemetry.pitch, telemetry.roll, telemetry.yaw)
        if any(not math.isfinite(value) for value in angles):
            failures.append("[Angles estimation]: Err: Attitude is not available")
        else:
            for axis, value in zip(("Pitch", "Roll"), angles[:2]):
                if abs(float(value)) >= math.radians(5.0):
                    failures.append(
                        f"[Angles estimation]: Err: {axis} estimation: {float(value):.3f} rad;"
                        f"{math.degrees(float(value)):.3f} degrees"
                    )
        return failures

    def calibration_status(self) -> str:
        names = ("CAL_GYRO0_ID", "CAL_MAG0_ID", "CAL_ACC0_ID")
        labels = ("gyro", "mag", "acc")
        responses = self.control.get_params(*names)
        uncalibrated = [f"{label}: uncalibrated" for label, response in zip(labels, responses)
                        if response == 0]
        return "; ".join(uncalibrated) or ("NO_INFO" if None in responses else "OK")

    def load_params(self) -> bool:
        state = self.connected_state()
        if not state or state.armed:
            return False
        path = self.data_dir / "temp.params"
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            self.get_logger().error(f"Could not read {path}: {exc}")
            return False
        result = True
        for row_number, line in enumerate(lines, start=1):
            if self.control.stopping.is_set() or not (state := self.connected_state()) or state.armed:
                return False
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            fields = line.split("\t")
            if len(fields) == 5 and "#" not in fields[0]:
                try:
                    name = fields[2]
                    kind = int(fields[4])
                    if kind not in (6, 9):
                        raise ValueError(f"Unsupported MAV_PARAM_TYPE {kind}")
                    value = int(fields[3]) if kind == 6 else float(fields[3])
                    if not math.isfinite(value):
                        raise ValueError("Nonfinite PX4 parameter")
                    response = self.control.set_param(
                        name, integer=value if kind == 6 else None,
                        real=value if kind != 6 else None)
                    if response is None or not response.success:
                        result = False
                        self.get_logger().warning(f"Could not set MAVROS parameter at line {row_number}")
                except ValueError:
                    result = False
                    self.get_logger().warning(f"Could not parse MAVROS parameter at line {row_number}")
            else:
                result = False
                self.get_logger().warning(f"Could not parse MAVROS parameter line {row_number}")
        return result

    def _dispatch_frame_request(self, key: str, send: Callable, request: Any, deadline: float) -> Any:
        # A scheduled Start may outlive a complete height loss and recovery.
        # Recheck once, after discovery, without holding the Stop lock.
        expected = self.runner.height_session
        if expected is not None and key in ("navigate", "set_position"):
            if self.runner.cancelled:
                raise FrameCancelled()
            if self.height_session() != expected:
                raise FrameServiceError("Height reference changed after Start")
        # Discovery can outlast the frame's FCU checks. Serialize only the
        # final check and submission with stop(), never the response wait.
        with self._frame_condition:
            if self.runner.cancelled or self._emergency:
                raise FrameCancelled()
            state = self.connected_state()
            if not state:
                raise FrameServiceError(f"No fresh FCU state before {key}")
            if (state.armed and state.mode != "OFFBOARD") or (key == "land" and not state.armed):
                raise FrameServiceError(f"FCU not ready for {key} (mode: {state.mode})")
            if time.monotonic() >= deadline:
                raise FrameServiceError(f"Service {key} timed out before submission")
            self.runner.height_session = None
            return send(request)

    def execute_frame(self, frame: Frame) -> None:
        if self.runner.cancelled or self._emergency:
            return
        frame_id = str(self.config.flight_frame_id)
        use_leds = bool(self.config.led_use)
        if frame.action in ("stand", "led_off"):
            if use_leds:
                self.control.set_led("fill", *frame.get_color())
            return
        state = self.connected_state()
        if not state:
            raise RuntimeError("No fresh FCU state")
        if frame.action == "land":
            self.land(use_leds=use_leds and self.config.led_land_indication)
            return
        if state.armed and state.mode != "OFFBOARD":
            raise RuntimeError("FCU left OFFBOARD")
        if frame.action == "takeoff":
            self.takeoff(self.config.flight_takeoff_height, frame_id)
            return
        if frame.action in ("reach", "reach_arm"):
            if (not self.reach_point(frame, frame_id, auto_arm=frame.action == "reach_arm") and
                    not self.runner.cancelled):
                raise RuntimeError("Clover did not reach the requested point")
        elif frame.action in ("fly", "arm"):
            if not frame.pose_is_valid():
                raise ValueError("Invalid animation pose")
            response = self.control.set_position(x=frame.x, y=frame.y, z=frame.z, yaw=frame.yaw,
                                                 frame_id=frame_id, auto_arm=frame.action == "arm")
            _require_service_success(response, "set_position")
        if use_leds and not self.runner.cancelled:
            self.control.set_led("fill", *frame.get_color())

    def takeoff(self, height: float, frame_id: str) -> None:
        start = self.control.get_telemetry(frame_id)
        if not _valid_position(start):
            raise RuntimeError("Takeoff requires a valid starting pose")
        use_leds = self.config.led_use and self.config.led_takeoff_indication
        if use_leds:
            self.control.set_led("wipe", 255, 0, 0)
        climbed = False
        try:
            if self.runner.cancelled:
                return
            response = self.control.navigate(z=height, frame_id="body", auto_arm=True)
            _require_service_success(response, "Takeoff navigate")
            climbed = self._wait_for_target(
                frame_id, self.config.flight_takeoff_time, lambda pose: pose.z - start.z >= height - 0.2,
                vertical_only=True)
            if not climbed and not self.runner.cancelled:
                raise RuntimeError("Takeoff climb was not confirmed")
        finally:
            if use_leds and not self.runner.cancelled:
                self.control.set_led("blink_fast" if climbed else "fill", 0, 255 if climbed else 0, 0)

    def reach_point(self, frame: Frame, frame_id: str, auto_arm: bool = False) -> bool:
        if not frame.pose_is_valid() or self.runner.cancelled:
            return False
        response = self.control.navigate(x=frame.x, y=frame.y, z=frame.z, yaw=frame.yaw,
                                         frame_id=frame_id, auto_arm=auto_arm)
        _require_service_success(response, "Waypoint navigate")
        timeout = self.config.flight_takeoff_time if auto_arm else self.config.flight_reach_first_point_time
        return self._wait_for_target(
            frame_id, timeout, lambda pose: math.dist((frame.x, frame.y, frame.z), (pose.x, pose.y, pose.z)) <= 0.2)

    def _wait_for_target(self, frame_id: str, timeout: float, reached: Callable[[Any], bool], *,
                         vertical_only: bool = False) -> bool:
        deadline = time.monotonic() + timeout
        while not self.runner.cancelled:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return False
            telemetry = self.control.get_telemetry(frame_id, timeout=min(2.0, remaining))
            if self.runner.cancelled or time.monotonic() >= deadline:
                return False
            state = self.connected_state()
            if not state or (telemetry is not None and not telemetry.connected):
                raise RuntimeError("FCU telemetry is disconnected or stale")
            if not state.armed or state.mode != "OFFBOARD":
                raise RuntimeError(f"FCU left armed OFFBOARD (mode: {state.mode})")
            if _valid_position(telemetry) and telemetry.armed and telemetry.mode == "OFFBOARD" and reached(telemetry):
                # A changed origin can satisfy a frame-space test without reaching the waypoint.
                # Confirm against the active goal. simple_offboard invalidates it on a reset.
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                error = self.control.get_telemetry("navigate_target", timeout=min(2.0, remaining))
                if self.runner.cancelled or time.monotonic() >= deadline:
                    return False
                if (not self.connected_state() or not _valid_position(error)
                        or not error.armed or error.mode != "OFFBOARD"):
                    raise RuntimeError("Active navigation target is unavailable")
                distance = abs(error.z) if vertical_only else math.hypot(error.x, error.y, error.z)
                if distance <= 0.2:
                    return True
            time.sleep(min(0.025, max(0.0, deadline - time.monotonic())))
        return False

    def land(self, use_leds: bool = True) -> None:
        self._landing = True
        try:
            if use_leds:
                self.control.set_led("blink_fast", 255, 0, 0)
            state = self.connected_state()
            if self.runner.cancelled:
                return
            if not state:
                raise RuntimeError("FCU telemetry is disconnected or stale before landing")
            if not state.armed:
                return
            landing_seen = state.mode == "AUTO.LAND"
            if not landing_seen:
                if state.mode != "OFFBOARD":
                    raise RuntimeError(f"FCU left OFFBOARD before landing (mode: {state.mode})")
                response = self.control.trigger("land")
                _require_service_success(response, "/land")
            deadline = time.monotonic() + self.config.flight_land_timeout
            while not self.runner.cancelled:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise RuntimeError("PX4 landing has not been confirmed")
                state = self.connected_state()
                if not state:
                    raise RuntimeError("FCU telemetry is disconnected or stale during landing")
                if not state.armed:
                    return
                if state.mode == "AUTO.LAND":
                    landing_seen = True
                elif landing_seen or state.mode != "OFFBOARD":
                    raise RuntimeError(f"FCU left AUTO.LAND while armed (mode: {state.mode})")
                time.sleep(min(0.1, remaining))
        finally:
            self._landing = False
            if use_leds and not self.runner.cancelled:
                self.control.set_led("fill", 0, 0, 0)


class ShowNetworkClient:
    """TCP command/telemetry connection and UDP server auto-discovery."""

    def __init__(self, node: CloverShowNode):
        self.node = node
        self.config = node.config
        self.connected = False
        self.server_socket: socket.socket | None = None
        self.client_id = self.config.client_id()
        self._discovered: tuple[str, int] | None = None
        self._discovery_event = threading.Event()
        self._stop_event = threading.Event()
        self._connection = threading.Condition()
        self._send_lock = threading.Lock()
        self.session = 0
        self._revision = 0
        self._thread: threading.Thread | None = None
        self._discovery_thread: threading.Thread | None = None
        self._telemetry_thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="clever-show-network", daemon=True)
        self._thread.start()
        self._discovery_thread = threading.Thread(target=self._discover, name="clever-show-discovery", daemon=True)
        self._discovery_thread.start()
        self._telemetry_thread = threading.Thread(
            target=self._transmit_telemetry, name="clever-show-telemetry", daemon=True)
        self._telemetry_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._discovery_event.set()
        self._close_socket()
        for thread in (self._thread, self._discovery_thread, self._telemetry_thread):
            if thread and thread is not threading.current_thread() and thread.is_alive():
                thread.join()

    def _running(self) -> bool:
        return not self._stop_event.is_set() and rclpy.ok()

    def _discover(self) -> None:
        while self._running():
            if self.config.broadcast_use:
                self._listen_for_discovery(self.config.broadcast_port)
            self._stop_event.wait(0.5)

    def _listen_for_discovery(self, port: int) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if hasattr(socket, "SO_REUSEPORT"):
                try:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
                except OSError:
                    pass
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            sock.bind(("", port))
            sock.settimeout(0.5)
            while self._running() and self.config.broadcast_use and self.config.broadcast_port == port:
                try:
                    packet, _address = sock.recvfrom(65535)
                except socket.timeout:
                    continue
                except OSError:
                    break
                if not self._running():
                    break
                endpoint = discovery_endpoint(packet)
                if endpoint is None or endpoint == self._discovered or self.connected:
                    continue
                self._discovered = endpoint
                self._discovery_event.set()
                self.node.get_logger().info(f"Discovered Clever Show server at {endpoint[0]}:{endpoint[1]}")
        except OSError as exc:
            if self._running():
                self.node.get_logger().warning(f"UDP discovery listener unavailable: {exc}")
        finally:
            sock.close()

    def _connect(self) -> socket.socket | None:
        configured = (self.config.server_host, self.config.server_port)
        endpoint = (self._discovered if self.config.broadcast_use else None) or configured
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(2.0)
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            if hasattr(socket, "TCP_KEEPIDLE"):
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 1)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 3)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 5)
            sock.connect(endpoint)
            if not self._running():
                sock.close()
                return None
            sock.settimeout(0.25)
            if endpoint != configured:
                try:
                    self.config.merge({"SERVER": {"host": endpoint[0], "port": endpoint[1]}}, write=True)
                except OSError as exc:
                    self.node.get_logger().warning(f"Could not save discovered server: {exc}")
                self._repair_chrony(endpoint[0])
            self.node.get_logger().info(f"Connected to Clever Show server {endpoint[0]}:{endpoint[1]}")
            return sock
        except (OSError, UnicodeError, ValueError) as exc:
            if self._running():
                self.node.get_logger().debug(f"Clever Show server {endpoint[0]}:{endpoint[1]} is unavailable: {exc}")
            sock.close()
            return None

    def _run(self) -> None:
        while self._running():
            self._discovery_event.clear()
            sock = self._connect()
            if sock is None:
                self._discovery_event.wait(2.0)
                continue
            with self._connection:
                if not self._running():
                    sock.close()
                    break
                self.session += 1
                self.server_socket = sock
                self.connected = True
                self._connection.notify_all()
            decoder = StreamDecoder()
            try:
                while self._running():
                    try:
                        data = sock.recv(max(1024, int(self.config.server_buffer_size)))
                    except socket.timeout:
                        continue
                    if not data or not self._running():
                        break
                    for header, content in decoder.feed(data):
                        # A send failure can invalidate a stream while decoded
                        # requests are still buffered. Recheck before dispatch.
                        with self._connection:
                            if sock is not self.server_socket or not self._running():
                                break
                            session = self.session
                        try:
                            self._process_message(header, content, session=session)
                        except Exception as exc:
                            if self._running():
                                self.node.get_logger().error(f"Clever Show message handling failed: {exc}")
            except (OSError, ValueError) as exc:
                if self._running():
                    self.node.get_logger().warning(f"Clever Show connection reset: {exc}")
            finally:
                self._close_socket(sock)

    def _close_socket(self, expected: socket.socket | None = None) -> None:
        with self._connection:
            if expected is not None and self.server_socket is not expected:
                return
            sock, self.server_socket = self.server_socket, None
            self.connected = False
            self._connection.notify_all()
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()

    def _transmit_telemetry(self) -> None:
        last_session, last_frequency, due = 0, 0.0, 0.0
        while self._running():
            with self._connection:
                sock = self.server_socket
                frequency = float(self.config.telemetry_frequency)
                if not self._running():
                    return
                if self._revision % 2:
                    self._connection.wait(0.25)
                    continue
                if sock is None or not self.config.telemetry_transmit or frequency <= 0.0:
                    last_frequency = 0.0
                    self._connection.wait(0.25)
                    continue
                now = time.monotonic()
                if last_session == self.session and last_frequency == frequency and now < due:
                    self._connection.wait(min(due - now, 0.25))
                    continue
                # One sample at a time. Never accumulate missed periods or queue stale packets.
                last_session, last_frequency = self.session, frequency
                revision = self._revision
                due = now + 1.0 / frequency
            try:
                config, animation = self.config.data, self.node.animation
                snapshot = self.node.telemetry()
                if config is self.config.data and animation is self.node.animation:
                    packet = create_action_message("telemetry", kwargs={"value": snapshot})
                    self._send(packet, expected=sock, revision=revision)
            except Exception as exc:
                if self._running():
                    self.node.get_logger().warning(f"Could not collect Clever Show telemetry: {exc}")
                    self._stop_event.wait(0.25)

    def _send(self, packet: bytes, *, expected: socket.socket | None = None,
              revision: int | None = None) -> None:
        # Serialize complete frames. Closing a blocked socket must not require this lock.
        with self._send_lock:
            with self._connection:
                sock = self.server_socket
                if sock is None or not self._running() or (expected is not None and sock is not expected):
                    return
                if revision is not None and (self._revision != revision or not self.config.telemetry_transmit):
                    return
            try:
                sock.sendall(packet)
            except OSError as exc:
                if self._running():
                    self.node.get_logger().warning(f"Could not send to Clever Show server: {exc}")
                self._close_socket(sock)

    def _process_message(self, header: dict[str, Any], content: Any,
                         *, session: int | None = None) -> None:
        kind = header.get("message-type")
        # A single reader handles requests and configuration. An odd revision
        # suppresses sampling across a reload or an explicit telemetry reply.
        # Pending background frames are checked again under the write lock.
        updating = (
            kind == "message" and header.get("action") in (
                "config", "filetransfer", "id", "update_animation", "move_start",
                "reset_start", "set_z_to_ground", "reset_z_offset")
        ) or (
            kind == "request" and isinstance(content, dict)
            and (content.get("requested_value") == "telemetry"
                 or (content.get("requested_value") == "id" and (content.get("kwargs") or {}).get("new_id") is not None))
        )
        if not updating:
            self._dispatch_message(header, content)
            return
        with self._send_lock, self._connection:
            if session is not None and (session != self.session or not self.connected or not self._running()):
                return
            self._revision += 1
        try:
            self._dispatch_message(header, content)
        finally:
            with self._connection:
                self._revision += 1
                self._connection.notify_all()

    def _dispatch_message(self, header: dict[str, Any], content: Any) -> None:
        kind = header.get("message-type")
        if kind == "request":
            self._request(header, content)
        elif kind == "message":
            action = header.get("action")
            if action == "filetransfer":
                self._receive_file(header, content)
            else:
                self._action(str(action), content.get("kwargs", {}) if isinstance(content, dict) else {})

    def _request(self, header: dict[str, Any], content: dict[str, Any]) -> None:
        request_name = str(content.get("requested_value", ""))
        request_id = content.get("request_id", 0)
        kwargs = content.get("kwargs", {}) or {}
        value: Any = None
        binary = request_name == "filetransfer"
        if binary:
            try:
                value = self._read_file(kwargs["filepath"])
            except (KeyError, OSError):
                return
        elif request_name == "id":
            self._set_id(kwargs.get("new_id"))
            value = self.client_id
        elif request_name == "clover_dir":
            value = "/home/clover/clover_ws"
        elif request_name == "config":
            value = {"config": self.config.full_dict()}
            if kwargs.get("send_configspec"):
                value["configspec"] = config_spec()
        elif request_name == "time":
            try:
                value = self._ntp_time() if self.config.ntp_use else time.time()
            except OSError as exc:
                self.node.get_logger().warning(f"Configured NTP server is unavailable: {exc}")
                value = time.time()
        elif request_name == "telemetry":
            value = self.node.telemetry()
        elif request_name == "anim_id":
            value = self.node.animation.id
        elif request_name == "selfcheck":
            value = (self.node.selfcheck() or "OK") if self.node.connected_state() else "NOT_CONNECTED_TO_FCU"
        elif request_name == "batt_voltage":
            telemetry = self.node.control.get_telemetry("body")
            value = float(telemetry.voltage) if telemetry and telemetry.connected else math.nan
        elif request_name == "cell_voltage":
            telemetry = self.node.control.get_telemetry("body")
            value = float(telemetry.cell_voltage) if telemetry and telemetry.connected else math.nan
        elif request_name == "sys_status":
            state = self.node.connected_state()
            value = MAV_STATE_NAMES.get(state.system_status, "NO_FCU") if state else "NO_FCU"
        elif request_name == "cal_status":
            value = self.node.calibration_status() if self.node.connected_state() \
                else "NOT_CONNECTED_TO_FCU"
        elif request_name == "position":
            telemetry = self.node.control.get_telemetry(str(self.config.flight_frame_id))
            value = ("{:.2f} {:.2f} {:.2f} {:.1f} {}".format(
                telemetry.x, telemetry.y, telemetry.z, math.degrees(telemetry.yaw), self.config.flight_frame_id)
                if _valid_position(telemetry) else "NO_POS")
        elif request_name in ("calibrate_gyro", "calibrate_level"):
            params = [0.0] * 7
            params[0 if request_name == "calibrate_gyro" else 4] = 1.0 if request_name == "calibrate_gyro" else 2.0
            state = self.node.connected_state()
            response = (self.node.control.command_long(241, tuple(params))
                        if state and not state.armed and state.system_status <= 3 else None)
            value = self.node.calibration_status() if response and response.success else "CALIBRATION_COMMAND_FAILED"
        elif request_name == "load_params":
            value = self.node.load_params()
        else:
            self.node.get_logger().warning(f"Unknown Clever Show request {request_name}")
            return
        self._send(create_response(request_name, request_id, value, filetransfer=binary))

    def _ntp_time(self) -> float:
        packet = b"\x1b" + 47 * b"\0"
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as ntp_socket:
            ntp_socket.settimeout(2.0)
            ntp_socket.sendto(packet, (str(self.config.ntp_host), int(self.config.ntp_port)))
            response, _address = ntp_socket.recvfrom(1024)
        if len(response) < 48:
            raise OSError("Short NTP reply")
        seconds, fraction = struct.unpack("!II", response[40:48])
        return seconds + fraction / 2**32 - 2208988800

    def _data_file(self, filepath: str) -> Path:
        name = PureWindowsPath(filepath).name
        if name not in {"animation.csv", "client.ini", "temp.params"}:
            raise OSError("Clever Show file request is outside allowed config directory")
        return self.node.config_path if name == "client.ini" else self.node.data_dir / name

    def _read_file(self, filepath: str) -> bytes:
        candidate = self._data_file(filepath)
        resolved = candidate.resolve()
        if resolved.parent != self.node.data_dir.resolve() and not (
                candidate == self.node.config_path and resolved == (_config_directory() / "client.ini").resolve()):
            raise OSError("Clever Show file request is outside allowed config directory")
        return resolved.read_bytes()

    def _receive_file(self, header: dict[str, Any], content: bytes) -> None:
        target = self._data_file(str(header.get("filepath", "")))
        if target == self.node.config_path:
            data = self.config.parse(content)
            self.node.runner.stop(wait=True)
            atomic_write(target, content)
            self.config.data = data
            self._config_changed()
        else:
            atomic_write(target, content)
            if target == self.node.animation_path:
                self.node.reload_animation()

    def _config_changed(self) -> None:
        self._discovered = None
        self.client_id = self.config.client_id()
        self.node.reload_animation()

    def _set_id(self, new_id: Any) -> None:
        if new_id is not None:
            self.config.set("", "id", str(new_id), write=True)
            self.client_id = self.config.client_id()

    def _action(self, action: str, kwargs: dict[str, Any]) -> None:
        try:
            if action == "config":
                mode = kwargs.get("mode", "modify")
                if mode not in {"modify", "rewrite"}:
                    raise ValueError(f"Unknown config mode {mode}")
                candidate = copy(self.config)
                candidate.merge(kwargs["config"], replace=mode == "rewrite", write=True)
                self.node.runner.stop(wait=True)
                self.config.data = candidate.data
                self._config_changed()
            elif action == "id":
                self._set_id(kwargs.get("new_id"))
            elif action == "execute":
                command = kwargs.get("command")
                if command:
                    subprocess.Popen(str(command), shell=True, cwd=self.node.data_dir,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            elif action == "update_animation":
                self.node.reload_animation()
            elif action == "move_start":
                self._move_animation_start()
            elif action == "reset_start":
                current = list(self.config.animation_private_offset)
                self._animation_offset([0.0, 0.0, current[2]])
            elif action == "set_z_to_ground":
                telemetry = self.node.control.get_telemetry(str(self.config.flight_frame_id))
                if _valid_position(telemetry):
                    offset = list(self.config.animation_private_offset)
                    offset[2] = float(telemetry.z)
                    self._animation_offset(offset)
            elif action == "reset_z_offset":
                offset = list(self.config.animation_private_offset)
                offset[2] = 0.0
                self._animation_offset(offset)
            elif action == "service_restart":
                self._restart_service(str(kwargs["name"]))
            elif action == "repair_chrony":
                self._repair_chrony(str(self.config.server_host))
            elif action == "led_test":
                self.node.control.set_led("flash", 255, 255, 255)
            elif action == "led_fill":
                self.node.control.set_led("fill", kwargs.get("red", 0), kwargs.get("green", 0), kwargs.get("blue", 0))
            elif action == "takeoff":
                self._queue_takeoff(Frame(0, 0, 0, self.config.flight_takeoff_height, math.nan,
                                          0, 255, 0, 0, "takeoff"), self.node.runner.stop_count)
            elif action == "takeoff_z":
                self._takeoff_z(float(kwargs["z"]))
            elif action == "land":
                self.node.runner.start([Frame(0, 0, 0, 0, math.nan, 255, 0, 0, 0, "land")], time.time())
            elif action == "emergency_land":
                self.node.runner.stop()
                response = self.node.control.trigger("emergency_land")
                if response:
                    self.node.get_logger().info(f"Emergency landing request: {response.message}")
            elif action == "disarm":
                self.node.runner.stop(wait=True)
                response = self.node.control.set_armed(False)
                if response and response.success:
                    self.node.control.trigger("release")
            elif action == "stop":
                self.node.runner.stop()
            elif action == "pause":
                self.node.runner.pause()
            elif action == "resume":
                self.node.runner.resume(float(kwargs.get("time", 0)))
            elif action == "start":
                self._start_animation(float(kwargs["time"]))
            elif action == "flip":
                self.node.get_logger().warning("Flip is unavailable in Clover Show on Jazzy")
            elif action == "test":
                self.node.get_logger().info("Clever Show protocol test command received")
            elif action == "update_repo":
                self._run_background(["git", "-C", str(self.node.data_dir), "fetch"])
                self._run_background(["git", "-C", str(self.node.data_dir), "pull", "--rebase"])
            elif action == "reboot_fcu":
                self._reboot_fcu()
            elif action == "reboot_all":
                self._reboot_fcu()
                self._run_background(["sudo", "-n", "systemctl", "reboot"])
            else:
                self.node.get_logger().warning(f"Unknown Clever Show action {action}")
        except (AttributeError, KeyError, OSError, TypeError, ValueError) as exc:
            self.node.get_logger().error(f"Invalid {action} command: {exc}")

    def _start_animation(self, start_time: float) -> None:
        stop_count = self.node.runner.stop_count
        if self.node.animation.state != "OK":
            self.node.get_logger().error(f"start: bad animation state: {self.node.animation.state}")
            return
        state = self.node.connected_state()
        if not state or self.node._emergency or (state.armed and state.mode != "OFFBOARD"):
            self.node.get_logger().warning("Animation start requires a connected FCU ready for OFFBOARD")
            return
        animation = self.node.animation

        def prepare():
            telemetry = self.node.control.get_telemetry(self.config.flight_frame_id)
            if animation is not self.node.animation:
                raise FrameServiceError("Animation replaced during Start")
            action = self.node.start_action(telemetry, self.node.connected_state())
            frames = animation.get_output_frames(action)
            if action.startswith("error") or not frames:
                raise FrameServiceError(f"No playable frames: {action}")
            if self.config.led_use:
                frames = [*frames, replace(frames[-1], red=0, green=0, blue=0, delay=0, action="led_off")]
            return frames

        self._queue_flight(prepare, start_time, stop_count)

    def _takeoff_z(self, z: float) -> None:
        stop_count = self.node.runner.stop_count
        def prepare():
            telemetry = self.node.control.get_telemetry(str(self.config.flight_frame_id))
            if not _valid_position(telemetry) or not math.isfinite(z):
                raise FrameServiceError("Takeoff requires a valid pose and height")
            return [Frame(0, telemetry.x, telemetry.y, z, math.nan, 0, 255, 0, 0, "reach_arm")]

        self._queue_flight(prepare, time.time(), stop_count)

    def _queue_takeoff(self, frame: Frame, stop_count: int) -> None:
        self._queue_flight([frame], time.time(), stop_count)

    def _queue_flight(self, frames: list[Frame] | Callable[[], list[Frame]],
                      start_time: float, stop_count: int) -> None:
        state = self.node.connected_state()
        if state and not self.node._emergency and (not state.armed or state.mode == "OFFBOARD"):
            # The OFFBOARD service rechecks when the motion frame runs.
            self.node.runner.start(frames, start_time, stop_count=stop_count,
                                   preflight=self.node.height_session)

    def _move_animation_start(self) -> None:
        telemetry = self.node.control.get_telemetry(str(self.config.flight_frame_id))
        action = self.node.start_action(telemetry, self.node.connected_state())
        start_frame = self.node.animation.get_start_frame(action)
        if start_frame and _valid_position(telemetry):
            offset = list(self.config.animation_private_offset)
            offset[0] += float(telemetry.x) - start_frame.x
            offset[1] += float(telemetry.y) - start_frame.y
            self._animation_offset(offset)

    def _animation_offset(self, offset: list[float]) -> None:
        self.config.set("ANIMATION", "private_offset", offset, write=True)
        self.node.reload_animation()

    @staticmethod
    def _run_background(command: list[str]) -> None:
        try:
            subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as exc:
            LOG.warning("Could not start command %s: %s", command[0], exc)

    def _restart_service(self, name: str) -> None:
        aliases = {
            "clover": "clover.service",
            "clever": "clover.service",
            "clever-show": "clover-show.service",
            "clover-show": "clover-show.service",
        }
        service = aliases.get(name, name)
        if not re.fullmatch(r"[A-Za-z0-9_.@-]+\.service", service):
            self.node.get_logger().warning(f"Ignoring invalid service name {name!r}")
            return
        self._run_background(["sudo", "-n", "systemctl", "restart", service])

    def _reboot_fcu(self) -> None:
        result = self.node.control.command_long(246, (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        if not result or not result.success:
            self.node.get_logger().warning("MAVROS did not accept the FCU reboot command")

    def _repair_chrony(self, host: str) -> None:
        if not self.config.ntp_use:
            return
        try:
            subprocess.run(["sudo", "-n", "chronyc", "add", "server", host, "iburst"],
                           check=True, capture_output=True, text=True, timeout=2)
        except (OSError, subprocess.SubprocessError):
            self.node.get_logger().debug("chrony server update was not available")


def main(args=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    rclpy.init(args=args)
    from .failsafe import FailsafeNode
    client = failsafe = None
    executor = MultiThreadedExecutor(num_threads=4)
    try:
        client = CloverShowNode()
        failsafe = FailsafeNode(config=client.config)
        executor.add_node(client)
        executor.add_node(failsafe)
        client.network.start()
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if client:
            client.runner.stop(close=True)
            client.control.stopping.set()
            client.network.stop()
            client.runner.stop(wait=True)
        executor.shutdown()
        if client:
            client.destroy_node()
        if failsafe:
            failsafe.destroy_node()
        rclpy.try_shutdown()
