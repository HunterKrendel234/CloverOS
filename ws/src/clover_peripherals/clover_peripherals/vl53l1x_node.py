#!/usr/bin/env python3
"""Publish fresh VL53L1X time-of-flight readings as ROS 2 Range messages."""

from __future__ import annotations

import ctypes as ct
import json
import math
import time
from copy import copy
from threading import Event, Lock, Thread
from typing import Any

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.impl.implementation_singleton import rclpy_implementation
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Range
from std_msgs.msg import String


class _RangingMeasurement(ct.Structure):
    """VL53L1_RangingMeasurementData_t from the ST API bundled by Pimoroni."""

    _fields_ = [
        ("timestamp", ct.c_uint32),
        ("stream_count", ct.c_uint8),
        ("quality", ct.c_uint8),
        ("signal_mcps", ct.c_uint32),
        ("ambient_mcps", ct.c_uint32),
        ("effective_spads", ct.c_uint16),
        ("sigma_mm", ct.c_uint32),
        ("distance_mm", ct.c_int16),
        ("fractional_mm", ct.c_uint8),
        ("range_status", ct.c_uint8),
    ]


class _STApi:
    """Read the unfiltered ST result, including status 7 discarded by get_distance()."""

    def __init__(self, library: ct.CDLL) -> None:
        # Older Pimoroni wrappers leave ctypes' default int return type on
        # initialise(), which would truncate the device pointer on arm64.
        # The wrapper determines the argument count for its library build.
        library.initialise.restype = ct.c_void_p
        library.stopRanging.argtypes = [ct.c_void_p]
        library.stopRanging.restype = None
        for name, argument_types in (
            ("SetPresetMode", [ct.c_uint8]),
            ("SetDistanceMode", [ct.c_uint8]),
            ("SetMeasurementTimingBudgetMicroSeconds", [ct.c_uint32]),
            ("SetInterMeasurementPeriodMilliSeconds", [ct.c_uint32]),
            ("SetLimitCheckValue", [ct.c_uint16, ct.c_uint32]),
            ("StartMeasurement", []),
            ("GetMeasurementDataReady", [ct.POINTER(ct.c_uint8)]),
            ("GetRangingMeasurementData", [ct.POINTER(_RangingMeasurement)]),
            ("ClearInterruptAndStartMeasurement", []),
        ):
            function = getattr(library, f"VL53L1_{name}")
            function.argtypes = [ct.c_void_p, *argument_types]
            function.restype = ct.c_int8
            setattr(self, name, function)

    @staticmethod
    def _check(status: int, operation: str) -> None:
        if status != 0:
            raise OSError(f"{operation} failed with ST status {status}")

    def start(self, device: int, mode: int, budget_ms: int, min_signal: float) -> int:
        self._check(self.SetPresetMode(device, 3), "SetPresetMode (autonomous)")
        if mode:
            self._check(self.SetDistanceMode(device, mode), "SetDistanceMode")
        self._check(self.SetMeasurementTimingBudgetMicroSeconds(device, budget_ms * 1000), "SetTimingBudget")
        self._check(self.SetLimitCheckValue(device, 1, int(min_signal * 65536)), "SetSignalRateLimit")

        # ST can demand a slightly longer period for the actual oscillator.
        for period_ms in range(budget_ms + 4, budget_ms + 104):
            self._check(self.SetInterMeasurementPeriodMilliSeconds(device, period_ms), "SetInterMeasurementPeriod")
            status = self.StartMeasurement(device)
            if status != -4:  # VL53L1_ERROR_INVALID_PARAMS
                break
        self._check(status, "StartMeasurement")
        return period_ms

    def read(self, device: int) -> _RangingMeasurement | None:
        ready = ct.c_uint8()
        self._check(self.GetMeasurementDataReady(device, ct.byref(ready)), "GetMeasurementDataReady")
        if not ready.value:
            return None
        sample = _RangingMeasurement()
        status = self.GetRangingMeasurementData(device, ct.byref(sample))
        self._check(self.ClearInterruptAndStartMeasurement(device), "ClearInterruptAndStartMeasurement")
        self._check(status, "GetRangingMeasurementData")
        return sample


class VL53L1XNode(Node):
    def __init__(self) -> None:
        super().__init__("vl53l1x_node")
        self._bus = int(self.declare_parameter("i2c_bus", 1).value)
        self._address = int(self.declare_parameter("i2c_address", 0x29).value)
        self._mode = int(self.declare_parameter("ranging_mode", 3).value)
        hardware_enabled = bool(self.declare_parameter("hardware_enabled", True).value)
        self._frame_id = str(self.declare_parameter("frame_id", "rangefinder").value)
        topic = str(self.declare_parameter("topic", "/rangefinder/range").value)
        self._budget_ms = int(self.declare_parameter("timing_budget_ms", 100).value)
        self._min_signal = float(self.declare_parameter("min_signal", 0.4).value)
        self._pass_statuses = set(self.declare_parameter("pass_statuses", [0, 6, 11]).value)
        self._min_range = float(self.declare_parameter("min_range", 0.0).value)
        self._min_valid_range = max(self._min_range, 0.05)
        self._max_range = float(self.declare_parameter("max_range", 4.0).value)
        self._fov = float(self.declare_parameter("field_of_view", 0.471239).value)
        if not 20 <= self._budget_ms <= 1000:
            raise ValueError("timing_budget_ms must be between 20 and 1000")
        if not 0.0 <= self._min_signal < 65536.0:
            raise ValueError("min_signal must be a nonnegative ST 16.16 value")
        if not 0.0 <= self._min_range <= self._min_valid_range < self._max_range <= 655.35:
            raise ValueError("range limits must fit in the MAVLink centimetre fields")
        if not 0.0 < self._fov <= math.pi:
            raise ValueError("field_of_view must be positive and no greater than pi")

        self._sensor: Any | None = None
        self._last_error_log = 0.0
        self._measurement_period_ms = self._budget_ms + 4
        self._read_timeout = (self._budget_ms + 104) * 0.003
        self._stop = Event()
        self._sample_lock = Lock()
        self._pending_sample = None
        self._not_ready_polls = 0
        self._last_low: float | None = None
        self._worker: Thread | None = None
        self._publisher = self.create_publisher(Range, topic, qos_profile_sensor_data)
        self._ground_publisher = self.create_publisher(Range, topic.rstrip("/") + "/ground", qos_profile_sensor_data)
        self._ekf_publisher = None
        if self.declare_parameter("near_takeoff", False).value:
            self._ekf_publisher = self.create_publisher(
                Range, topic.rstrip("/") + "/ekf", qos_profile_sensor_data)
        self._sample_ready = self.create_guard_condition(self._publish_sample)
        self._diagnostics = None
        if self.declare_parameter("publish_diagnostics", False).value:
            self._diagnostics = self.create_publisher(
                String, topic.rstrip("/") + "/diagnostics", qos_profile_sensor_data)
            self._sequence = 0
            # A rejected reading must never evict a pending Range.
            self._rejected = None
            self._rejected_ready = self.create_guard_condition(self._publish_rejected)

        if not hardware_enabled:
            self.get_logger().warning("VL53L1X hardware is disabled")
            return
        try:
            import VL53L1X
        except (ImportError, OSError) as exc:
            self.get_logger().warning(f"VL53L1X library unavailable ({exc})")
            return
        library = getattr(VL53L1X, "_TOF_LIBRARY", None)
        api = None
        if library is not None:
            try:
                api = _STApi(library)
            except (AttributeError, OSError) as exc:
                self.get_logger().warning(f"VL53L1X native ST API unavailable ({exc}). Using the Pimoroni wrapper.")
        self._worker = Thread(
            target=self._read_loop, args=(VL53L1X.VL53L1X, api), name="vl53l1x-i2c", daemon=True
        )
        self._worker.start()

    def _open_sensor(self, factory: Any, api: _STApi | None) -> None:
        try:
            self._sensor = factory(i2c_bus=self._bus, i2c_address=self._address)
            sensor = self._sensor
            sensor.open()
            if api is not None:
                if not sensor._dev:
                    raise OSError("Pimoroni returned a null device")
                self._measurement_period_ms = api.start(
                    sensor._dev, self._mode, self._budget_ms, self._min_signal
                )
            else:
                if not hasattr(sensor, "get_range_status"):
                    raise OSError("VL53L1X library does not expose measurement status")
                self.get_logger().warning("Using VL53L1X wrapper status and signal defaults")
                mode = self._mode
                if mode and hasattr(sensor, "set_distance_mode"):
                    sensor.set_distance_mode(mode)
                    mode = 0
                self._measurement_period_ms = self._budget_ms + 4
                sensor.set_timing(self._budget_ms * 1000, self._measurement_period_ms)
                sensor.start_ranging(mode)
            if not self._stop.is_set() and rclpy.ok():
                self.get_logger().info(f"VL53L1X ready on I2C bus {self._bus}, address 0x{self._address:02x}")
        except Exception as exc:  # hardware can appear after node startup
            self._close_sensor()
            detail = str(exc).replace("adddress", "address")
            self._log_error(f"VL53L1X on bus {self._bus}, address 0x{self._address:02x}: {detail}")

    def _log_error(self, message: str) -> None:
        if self._stop.is_set() or not rclpy.ok():
            return
        now = time.monotonic()
        if self._last_error_log == 0.0:
            self.get_logger().error(message)
            self._last_error_log = now
        elif now - self._last_error_log >= 300.0:
            self.get_logger().warning(message)
            self._last_error_log = now

    def _read_measurement(self, api: _STApi | None) -> tuple[float, int, _RangingMeasurement | int] | None:
        sensor = self._sensor
        if api is not None:
            polled_at = time.monotonic()
            sample = api.read(sensor._dev)
            if sample is None:
                self._last_low = polled_at
                self._not_ready_polls += 1
                return None
            # Timed autonomous ranging can report the same StreamCount on
            # every measurement. Record the observed low-to-high ready edge
            # instead. Consume it even for failed status or slow results.
            sample.not_ready_polls = self._not_ready_polls
            sample.last_low = self._last_low
            self._last_low = None
            self._not_ready_polls = 0
            return sample.distance_mm / 1000.0, sample.range_status, sample
        distance = sensor.get_distance()
        if hasattr(sensor, "get_status") and sensor.get_status() != 0:
            raise OSError("VL53L1X measurement API failed")
        return distance / 1000.0, sensor.get_range_status(), distance

    def _read_loop(self, factory: Any, api: _STApi | None) -> None:
        last_ready = time.monotonic()
        try:
            while not self._stop.is_set() and rclpy.ok():
                if self._sensor is None:
                    self._open_sensor(factory, api)
                    if self._sensor is None:
                        self._stop.wait(3.0)
                        continue
                    last_ready = time.monotonic()
                try:
                    read_started = time.monotonic()
                    sample = self._read_measurement(api)
                    sampled_at = time.monotonic()
                    if sample is None and sampled_at - last_ready > self._read_timeout:
                        raise TimeoutError("VL53L1X measurement did not become ready")
                except (OSError, RuntimeError, ValueError) as exc:
                    self._log_error(f"VL53L1X read failed: {exc}")
                    self._close_sensor()
                    self._stop.wait(1.0)
                    continue
                if sample is not None:
                    # A stuck-high line must not cause periodic automatic reopening.
                    last_ready = sampled_at
                    # A blocked I²C read can return an old result. Do not give it a
                    # fresh ROS stamp on either the flight or the ground channel.
                    elapsed = sampled_at - read_started
                    if elapsed > self._read_timeout:
                        self._log_error(f"VL53L1X sample skipped: read took {elapsed:.3f} s")
                    else:
                        self._queue_sample(sampled_at, *sample)
                self._stop.wait(0.01)
        finally:
            self._close_sensor()

    def _queue_sample(self, sampled_at: float, distance: float, range_status: int,
                      raw: _RangingMeasurement | int | None = None) -> None:
        # Only wrap-checked valid or explicitly near-clipped results confirm ground.
        on_ground = range_status in {0, 3} and 0.0 < distance < min(self._min_valid_range, 0.05)
        flight_valid = (range_status != 7 and range_status in self._pass_statuses and
                        self._min_valid_range <= distance <= self._max_range)
        # Keep acknowledging hardware interrupts so polling can recover.
        # If the ready pin was continuously asserted (or its low state was
        # missed), we cannot prove this is a new sample. Never re-stamp it.
        last_low = getattr(raw, "last_low", None)
        if isinstance(raw, _RangingMeasurement):
            # Bound total age from the last poll known to precede completion.
            # This also covers a stalled worker between two short I2C calls.
            if last_low is None or not 0 <= sampled_at - last_low <= self._measurement_period_ms / 1000.0 + 0.01:
                on_ground = flight_valid = False
            else:
                sampled_at = last_low
        trace = raw is not None and self._diagnostics is not None
        if not (flight_valid or on_ground or trace):
            return
        with self._sample_lock:
            if self._stop.is_set() or not rclpy.ok():
                return
            stamp = self.get_clock().now().to_msg()
            detail = None
            if trace:
                self._sequence += 1
                detail = (self._sequence, raw, range_status)
            if flight_valid or on_ground:
                # The optional EKF input also carries raw, out-of-range observations.
                # Require a fresh ST cycle above the configured signal threshold.
                # A clipped observation (status 3) remains local to /ground.
                send_ekf = (
                    self._ekf_publisher is not None and isinstance(raw, _RangingMeasurement)
                    and raw.signal_mcps > 0 and raw.signal_mcps >= int(self._min_signal * 65536)
                    and range_status in self._pass_statuses
                    and (range_status == 0 if on_ground else range_status in (0, 6, 11))
                )
                self._pending_sample = (sampled_at, distance, stamp, on_ground, detail, send_ekf)
                ready = self._sample_ready
            else:
                self._rejected = (sampled_at, stamp, detail)
                ready = self._rejected_ready
            try:
                ready.trigger()
            except rclpy_implementation.RCLError:
                if rclpy.ok():
                    raise

    def _publish_sample(self) -> None:
        with self._sample_lock:
            sample, self._pending_sample = self._pending_sample, None
        if sample is None or not rclpy.ok():
            return
        sampled_at, distance, stamp, on_ground, detail, send_ekf = sample
        max_age = self._measurement_period_ms / 1000.0 + 0.01  # One polling interval.
        if time.monotonic() - sampled_at > max_age:
            return
        message = Range()
        message.header.stamp = stamp
        message.header.frame_id = self._frame_id
        message.radiation_type = Range.INFRARED
        message.field_of_view = self._fov
        message.min_range = 0.0 if on_ground else self._min_range
        message.max_range = 0.05 if on_ground else self._max_range
        message.range = distance
        try:
            (self._ground_publisher if on_ground else self._publisher).publish(message)
            if send_ekf and self._ekf_publisher is not None:
                # Keep the original value and timestamp, even below the declared
                # minimum. Neither the primary nor /ground changes its limits.
                observation = copy(message)
                observation.min_range = self._min_valid_range
                observation.max_range = self._max_range
                if time.monotonic() - sampled_at <= max_age:
                    self._ekf_publisher.publish(observation)
        except rclpy_implementation.RCLError:
            if rclpy.ok():
                raise
        else:
            if detail is not None:
                self._report(stamp, detail, "ground" if on_ground else "primary")

    def _publish_rejected(self) -> None:
        with self._sample_lock:
            rejected, self._rejected = self._rejected, None
        if rejected is not None and rclpy.ok():
            sampled_at, stamp, detail = rejected
            if time.monotonic() - sampled_at <= self._measurement_period_ms / 1000.0 + 0.01:
                self._report(stamp, detail, "suppressed")

    def _report(self, stamp: Any, detail: tuple, channel: str) -> None:
        # Executor only, after any Range publication. Never poll the device here.
        sequence, raw, status = detail
        native = isinstance(raw, _RangingMeasurement)
        polls = getattr(raw, "not_ready_polls", None)
        last_low = getattr(raw, "last_low", None)
        reason = "accepted"
        if channel == "ground":
            reason = "near_clipped" if status == 3 else "near"
        elif channel == "suppressed":
            if polls == 0:
                reason = "unconfirmed_ready_edge"
            elif native and last_low is not None and time.monotonic() - last_low > self._measurement_period_ms / 1000.0 + 0.01:
                reason = "stale_ready_edge"
            elif status == 7:
                reason = "wrap_failure"
            elif status not in self._pass_statuses:
                reason = "signal_failure" if status == 2 else "excluded_status"
            else:
                reason = "outside_limits"
        record = dict(
            stamp_ns=stamp.sec * 10**9 + stamp.nanosec, sequence=sequence,
            source="st" if native else "wrapper", channel=channel, reason=reason,
            range_status=status, distance_mm=raw.distance_mm if native else raw,
            stream_count=raw.stream_count if native else None,
            not_ready_polls=polls, ready_edge=bool(polls) if polls is not None else None,
            low_age_ms=(time.monotonic() - last_low) * 1000 if last_low is not None else None,
            quality=raw.quality if native else None,
            signal_mcps=raw.signal_mcps / 65536 if native else None,
            low_signal=raw.signal_mcps < int(self._min_signal * 65536) if native else None,
            ambient_mcps=raw.ambient_mcps / 65536 if native else None,
            sigma_mm=raw.sigma_mm / 65536 if native else None,
        )
        try:
            self._diagnostics.publish(String(data=json.dumps(record, allow_nan=False)))
        except (rclpy_implementation.RCLError, TypeError, ValueError) as exc:
            self._log_error(f"VL53L1X diagnostic publication failed: {exc}")

    def _close_sensor(self) -> None:
        sensor, self._sensor = self._sensor, None
        if sensor is None:
            return
        self._not_ready_polls = 0
        self._last_low = None
        try:
            sensor.stop_ranging()
        except Exception:
            pass
        try:
            sensor.close()
        except Exception:
            pass

    def destroy_node(self) -> bool:
        with self._sample_lock:
            self._stop.set()
        if self._worker is not None:
            self._worker.join(timeout=3.0)
        return super().destroy_node()


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = VL53L1XNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
