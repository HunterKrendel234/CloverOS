#!/usr/bin/env python3
"""WS281x driver and Clover-compatible LED effects service."""

from __future__ import annotations

import math
import time
from typing import Any

import rclpy
from clover_msgs.msg import LedState
from clover_msgs.srv import SetLEDEffect
from mavros_msgs.msg import RCIn, State, StatusText
from rclpy.executors import ExternalShutdownException
from rclpy.impl.implementation_singleton import rclpy_implementation
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import BatteryState


Color = tuple[int, int, int]
BLACK: Color = (0, 0, 0)
RC_TIMEOUT_SEC = 2.0
ERROR_FLASH_COOLDOWN_SEC = 5.0
MAV_SEVERITY_ERROR = 3
MODE_COLORS: dict[str, Color] = {
    "ACRO": (245, 155, 0),
    "STABILIZED": (30, 180, 50),
    "ALTCTL": (255, 255, 40),
    "POSCTL": (50, 100, 220),
    "OFFBOARD": (220, 20, 250),
}
AUTO_RETURN_MODES = ("AUTO.LAND", "AUTO.RTL", "AUTO.MISSION")
OPTIONAL_MODES = (*AUTO_RETURN_MODES, "RATTITUDE")
AUTO_MODES = {"OFFBOARD", *AUTO_RETURN_MODES}
EFFECTS = {
    "fill",
    "blink",
    "blink_fast",
    "fade",
    "wipe",
    "flash",
    "rainbow",
    "rainbow_fill",
}


class LedNode(Node):
    def __init__(self) -> None:
        super().__init__("led_node")
        self._count = int(self.declare_parameter("led_count", 72).value)
        self._pin = int(self.declare_parameter("gpio_pin", 21).value)
        self._brightness = int(self.declare_parameter("brightness", 64).value)
        self._hardware_enabled = bool(
            self.declare_parameter("hardware_enabled", True).value
        )
        self._blink_rate = float(self.declare_parameter("blink_rate", 2.0).value)
        self._blink_fast_rate = float(
            self.declare_parameter("blink_fast_rate", self._blink_rate * 2.0).value
        )
        self._fade_period = float(self.declare_parameter("fade_period", 0.5).value)
        self._wipe_period = float(self.declare_parameter("wipe_period", 0.5).value)
        self._flash_delay = float(self.declare_parameter("flash_delay", 0.1).value)
        self._rainbow_period = float(
            self.declare_parameter("rainbow_period", 5.0).value
        )
        self._topic = str(self.declare_parameter("state_topic", "/led/state").value)
        self._service_name = str(
            self.declare_parameter("set_effect_service", "/led/set_effect").value
        )
        self._effect = self.declare_parameter("startup_effect", "fill").value.strip().lower()
        startup_rgb = self.declare_parameter("startup_rgb", [255, 255, 255]).value
        if self._effect not in EFFECTS:
            raise ValueError(f"Unknown startup_effect: {self._effect!r}")
        if len(startup_rgb) != 3 or any(not 0 <= channel <= 255 for channel in startup_rgb):
            raise ValueError("startup_rgb must contain three integers in [0, 255]")
        self._color: Color = (startup_rgb[0], startup_rgb[1], startup_rgb[2])
        if self._count <= 0:
            raise ValueError("led_count must be positive")
        if not (0 <= self._brightness <= 255):
            raise ValueError("brightness must be between 0 and 255")
        for name, value in (
            ("blink_rate", self._blink_rate),
            ("blink_fast_rate", self._blink_fast_rate),
            ("fade_period", self._fade_period),
            ("wipe_period", self._wipe_period),
            ("flash_delay", self._flash_delay),
            ("rainbow_period", self._rainbow_period),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")

        self._driver: Any | None = None
        self._ws281x: Any | None = None
        if self._hardware_enabled:
            self._initialize_strip()
        else:
            self.get_logger().warning(
                "WS281x hardware output is disabled; effects and /led/state remain active"
            )

        self._pixels: list[Color] = [BLACK] * self._count
        self._pixel_rgb = BLACK
        self._pixels_active = False
        self._effect_started = time.monotonic()
        self._fade_from: list[Color] = list(self._pixels)
        self._flash_restore: tuple[str, Color, list[Color], bool, float] | None = None
        self._effect_complete = False
        self._user_effect_active = False
        self._last_state: tuple[str, int, int, int, bool] | None = None
        self._state_publisher = self.create_publisher(
            LedState,
            self._topic,
            QoSProfile(
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            ),
        )
        self._service = self.create_service(
            SetLEDEffect, self._service_name, self._set_effect
        )
        self._animation_timer = self.create_timer(0.066, self._animate, autostart=False)
        self._heartbeat_timer = self.create_timer(0.5, self._publish_state)
        if self.declare_parameter("led_notify", True).value:
            self._mode_colors = {}
            for mode in (*MODE_COLORS, *OPTIONAL_MODES):
                parameter = f"mode_colors.{mode.lower().replace('.', '_')}"
                default = MODE_COLORS.get(mode, (-1, -1, -1))
                rgb = tuple(self.declare_parameter(parameter, list(default)).value)
                if mode in OPTIONAL_MODES and rgb == default:
                    continue
                if len(rgb) != 3 or any(not 0 <= channel <= 255 for channel in rgb):
                    raise ValueError(f"{parameter} must contain three integers in [0, 255]")
                self._mode_colors[mode] = (rgb[0], rgb[1], rgb[2])
            self._low_battery_threshold = self.declare_parameter("low_battery_cell_voltage", 3.6).value
            self._battery_cell_count = self.declare_parameter("battery_cell_count", 3).value
            if not 0 < self._low_battery_threshold < math.inf or self._battery_cell_count < 1:
                raise ValueError("Battery notification needs a positive voltage threshold and cell count")
            self._connected = self._armed = self._rc_active = self._low_battery = False
            self._mode = ""
            self._pre_auto_mode: str = ""
            self._rc_received_at: float | None = None
            self._next_error_flash = 0.0
            self._flight_effect = (self._effect, self._color)
            self.create_subscription(State, "/mavros/state", self._on_fcu_state, qos_profile_sensor_data)
            self.create_subscription(RCIn, "/mavros/rc/in", self._on_rc, qos_profile_sensor_data)
            self.create_subscription(BatteryState, "/mavros/battery", self._on_battery, qos_profile_sensor_data)
            self.create_subscription(
                StatusText, "/mavros/statustext/recv", self._on_fcu_status, qos_profile_sensor_data
            )
            self._rc_timer = self.create_timer(RC_TIMEOUT_SEC, self._check_rc, autostart=False)
        self._animate(force=True)
        if not self._effect_complete:
            self._animation_timer.reset()
        self.get_logger().info(
            f"LED node ready: {self._count} LEDs, service {self._service_name}"
        )

    def _initialize_strip(self) -> None:
        try:
            import rpi_ws281x
        except ImportError as exc:
            self._hardware_enabled = False
            self.get_logger().warning(
                "Optional rpi_ws281x library is unavailable; using software-only LED state. "
                f"Install ws/src/clover_peripherals/requirements-hardware.txt on the Pi ({exc})"
            )
            return

        try:
            self._ws281x = rpi_ws281x
            self._driver = rpi_ws281x.PixelStrip(
                self._count,
                self._pin,
                freq_hz=800000,
                dma=10,
                invert=False,
                brightness=self._brightness,
                channel=0,
                strip_type=rpi_ws281x.WS2811_STRIP_GRB,
            )
            self._driver.begin()
        except Exception as exc:
            self._driver = None
            self._ws281x = None
            self._hardware_enabled = False
            self.get_logger().warning(
                "Could not initialize the RPi WS281x strip; using software-only LED state. "
                f"Check GPIO/DMA permissions on the Pi ({exc})"
            )

    def _on_fcu_state(self, message: State) -> None:
        was_connected, previous_mode = self._connected, self._mode
        self._connected = message.connected
        self._armed = message.armed
        mode = message.mode.strip().upper()
        if previous_mode and previous_mode not in AUTO_MODES:
            self._pre_auto_mode = previous_mode
        self._mode = f"AUTO.{mode}" if mode in {"LAND", "RTL", "MISSION"} else mode
        if self._connected and not was_connected:
            if not self._user_effect_active:
                self._notify_flight_mode(self._rc_active and self._mode in self._mode_colors)
        elif self._connected and self._mode != previous_mode:
            if self._user_effect_active:
                # On disarm PX4 can return to the unchanged RC switch position.
                if self._mode in AUTO_MODES or (
                    not self._armed
                    and previous_mode in AUTO_RETURN_MODES
                    and self._mode == self._pre_auto_mode
                ):
                    return
                self._user_effect_active = False
            self._notify_flight_mode(True)
        elif was_connected and not self._connected:
            self._user_effect_active = False
            self._rc_received_at = None
            self._rc_active = self._low_battery = False
            self._rc_timer.cancel()
            self._apply_effect("blink", (255, 50, 50))

    def _on_rc(self, message: RCIn) -> None:
        if sum(800 <= channel <= 2200 for channel in message.channels) >= 4:
            self._rc_received_at = time.monotonic()
            if not self._rc_active:
                self._check_rc()

    def _check_rc(self) -> None:
        remaining = (
            self._rc_received_at + RC_TIMEOUT_SEC - time.monotonic()
            if self._rc_received_at is not None else 0.0
        )
        active = remaining > 0.0
        if active:
            self._rc_timer.timer_period_ns = max(1, round(remaining * 1e9))
            self._rc_timer.reset()
        else:
            self._rc_timer.cancel()
        if active == self._rc_active:
            return
        self._rc_active = active
        if self._user_effect_active:
            return
        if self._connected and (active or (not self._armed and self._mode != "OFFBOARD")):
            self._notify_flight_mode(active)

    def _notify_flight_mode(self, show_mode: bool) -> None:
        if show_mode:
            color = self._mode_colors.get(self._mode)
            if color is None:
                return
            self._flight_effect = ("fill", color)
        else:
            self._flight_effect = ("rainbow", BLACK)
        self._apply_notification()

    def _apply_notification(self) -> None:
        if self._low_battery:
            self._apply_effect("blink_fast", (255, 0, 0))
        else:
            self._apply_effect(*self._flight_effect)

    def _on_battery(self, message: BatteryState) -> None:
        if not self._connected:
            return
        cells = [voltage for voltage in message.cell_voltage if math.isfinite(voltage) and voltage > 2.0]
        if cells:
            cell_voltage = min(cells)
        elif math.isfinite(message.voltage) and message.voltage > 0:
            cell_voltage = message.voltage / self._battery_cell_count
        else:
            return
        if cell_voltage <= 2.0:
            return
        low = cell_voltage < self._low_battery_threshold
        if low != self._low_battery:
            self._low_battery = low
            self._apply_notification()

    def _on_fcu_status(self, message: StatusText) -> None:
        if message.severity > MAV_SEVERITY_ERROR or "[lpe] vision position timeout" in message.text.lower():
            return
        now = time.monotonic()
        if now >= self._next_error_flash and self._effect != "flash":
            self._next_error_flash = now + ERROR_FLASH_COOLDOWN_SEC
            self._apply_effect("flash", (255, 0, 0))

    @staticmethod
    def _rainbow(position: int) -> Color:
        value = position % 255
        third = 255 // 3
        if value < third:
            return value * 3, 255 - value * 3, 0
        if value < third * 2:
            value -= third
            return 255 - value * 3, 0, value * 3
        value -= third * 2
        return 0, value * 3, 255 - value * 3

    def _set_effect(self, request: SetLEDEffect.Request, response: SetLEDEffect.Response):
        effect = request.effect.strip().lower() or "fill"
        color = (int(request.r), int(request.g), int(request.b))
        if effect not in EFFECTS:
            response.success = False
            response.message = (
                "Unknown effect. Available effects: " + ", ".join(sorted(EFFECTS))
            )
            return response
        self._user_effect_active = True
        changed = self._apply_effect(effect, color)
        response.success = True
        response.message = f"LED effect set to {effect}" if changed else "Effect already set"
        return response

    def _apply_effect(self, effect: str, color: Color) -> bool:
        if effect != "flash" and effect == self._effect and color == self._color:
            return False
        now = time.monotonic()
        previous_effect = self._effect
        if effect == "flash" and self._effect != "flash":
            self._flash_restore = (
                self._effect, self._color, self._pixels, self._effect_complete, now - self._effect_started
            )
        elif effect != "flash":
            self._flash_restore = None
        self._effect = effect
        self._color = color
        self._effect_started = now
        self._effect_complete = False
        if effect == "fade":
            self._fade_from = list(self._pixels)
        self._animate()
        if not self._effect_complete:
            self._animation_timer.reset()
        if previous_effect != effect:
            self.get_logger().info(f"LED effect changed: {previous_effect} -> {effect}")
        return True

    def _animate(self, force: bool = False) -> None:
        if self._effect_complete and not force:
            return
        elapsed = max(0.0, time.monotonic() - self._effect_started)
        if self._effect == "fill":
            pixels = [self._color] * self._count
            self._effect_complete = True
        elif self._effect in {"blink", "blink_fast"}:
            rate = self._blink_rate if self._effect == "blink" else self._blink_fast_rate
            half_period = 0.5 / rate
            visible = int(elapsed / half_period) % 2 == 0
            pixels = [self._color if visible else BLACK] * self._count
        elif self._effect == "fade":
            passed = min(elapsed / self._fade_period, 1.0)
            pixels = [
                tuple(
                    round(start[channel] * (1.0 - passed) + self._color[channel] * passed)
                    for channel in range(3)
                )
                for start in self._fade_from
            ]
            if passed >= 1.0:
                self._effect_complete = True
        elif self._effect == "wipe":
            count = min(self._count, max(1, int(elapsed / self._wipe_period * self._count) + 1))
            pixels = [self._color if index < count else BLACK for index in range(self._count)]
            if count >= self._count:
                self._effect_complete = True
        elif self._effect == "rainbow_fill":
            position = int(elapsed / self._rainbow_period * 255) % 255
            color = self._rainbow(position)
            pixels = [color] * self._count
        elif self._effect == "rainbow":
            offset = int(elapsed / self._rainbow_period * 255)
            pixels = [
                self._rainbow(round(offset + 255.0 * index / self._count))
                for index in range(self._count)
            ]
        elif self._effect == "flash":
            phase = int(elapsed / self._flash_delay)
            if phase >= 5:
                self._restore_flash_effect()
                return
            visible = phase % 2 == 1
            pixels = [self._color if visible else BLACK] * self._count
        else:
            return
        self._write_pixels(pixels, force=force)
        if self._effect_complete:
            self._animation_timer.cancel()

    def _restore_flash_effect(self) -> None:
        restore = self._flash_restore
        self._flash_restore = None
        if restore is None:
            self._effect = "fill"
            self._color = BLACK
            self._effect_complete = True
            pixels = [BLACK] * self._count
        else:
            self._effect, self._color, pixels, self._effect_complete, elapsed = restore
            self._effect_started = time.monotonic() - elapsed
        self._write_pixels(pixels)
        if self._effect_complete:
            self._animation_timer.cancel()

    def _write_pixels(self, pixels: list[Color], force: bool = False) -> None:
        if len(pixels) != self._count:
            raise ValueError("pixel buffer length must match led_count")
        if force or pixels != self._pixels:
            if self._driver is not None and self._ws281x is not None:
                for index, (previous, color) in enumerate(zip(self._pixels, pixels)):
                    if force or previous != color:
                        self._driver.setPixelColor(index, self._ws281x.Color(*color))
                self._driver.show()
            self._pixels = pixels
            self._pixel_rgb = tuple(
                round(sum(pixel[channel] for pixel in pixels) / self._count) for channel in range(3)
            )
            self._pixels_active = any(pixel != BLACK for pixel in pixels)
        self._publish_state(only_if_changed=True)

    def _publish_state(self, *, only_if_changed: bool = False) -> None:
        if not rclpy.ok():
            return
        state = (self._effect, *self._pixel_rgb, self._pixels_active)
        if only_if_changed and state == self._last_state:
            return
        message = LedState()
        message.effect = state[0]
        message.r, message.g, message.b = state[1], state[2], state[3]
        message.active = state[4]
        try:
            self._state_publisher.publish(message)
        except rclpy_implementation.RCLError:
            if not rclpy.ok():
                return
            raise
        self._last_state = state

    def destroy_node(self) -> bool:
        try:
            self._write_pixels([BLACK] * self._count, force=True)
        except Exception as exc:
            if rclpy.ok():
                self.get_logger().warning(f"Could not clear the LED strip: {exc}")
        return super().destroy_node()


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = LedNode()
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
