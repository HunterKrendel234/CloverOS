"""ROS 2 adapters for the Clover and MAVROS services used by Clever Show."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from typing import Any

from clover_msgs.srv import (
    GetTelemetry,
    Navigate,
    NavigateGlobal,
    SetAttitude,
    SetLEDEffect,
    SetPosition,
    SetRates,
    SetVelocity,
)
from mavros_msgs.srv import CommandBool, CommandLong, ParamSetV2, SetMode
from rcl_interfaces.msg import ParameterType
from rcl_interfaces.srv import GetParameters
from rclpy.node import Node
from std_srvs.srv import Trigger


FCU_STATE_TIMEOUT = 3.0
MAV_CMD_COMPONENT_ARM_DISARM = 400


class FrameServiceError(RuntimeError):
    """The show node rejected a motion request before submission."""


class FrameCancelled(FrameServiceError):
    """The sequence was stopped during service discovery."""


class CloverControl:
    """Thin synchronous facade; callbacks are serviced by a separate executor thread."""

    def __init__(self, node: Node, *, frame_dispatch: Callable | None = None):
        self.node = node
        self.stopping = threading.Event()
        self._frame_dispatch = frame_dispatch
        self.clients = {
            "navigate": node.create_client(Navigate, "/navigate"),
            "navigate_global": node.create_client(NavigateGlobal, "/navigate_global"),
            "set_position": node.create_client(SetPosition, "/set_position"),
            "set_velocity": node.create_client(SetVelocity, "/set_velocity"),
            "set_attitude": node.create_client(SetAttitude, "/set_attitude"),
            "set_rates": node.create_client(SetRates, "/set_rates"),
            "get_telemetry": node.create_client(GetTelemetry, "/get_telemetry"),
            "height_ready": node.create_client(Trigger, "/simple_offboard/height_ready"),
            "land": node.create_client(Trigger, "/land"),
            "release": node.create_client(Trigger, "/simple_offboard/release"),
            "emergency_land": node.create_client(Trigger, "/emergency_land"),
            "led": node.create_client(SetLEDEffect, "/led/set_effect"),
            "set_mode": node.create_client(SetMode, "/mavros/set_mode"),
            "arming": node.create_client(CommandBool, "/mavros/cmd/arming"),
            "command_long": node.create_client(CommandLong, "/mavros/cmd/command"),
            "param_get": node.create_client(GetParameters, "/mavros/param/get_parameters"),
            "param_set": node.create_client(ParamSetV2, "/mavros/param/set"),
        }

    def call(self, key: str, request: Any, timeout: float = 5.0) -> Any | None:
        # Only simple_offboard revalidates the height source at the arm transition.
        if ((key == "arming" and request.value) or
                (key == "command_long" and request.command == MAV_CMD_COMPONENT_ARM_DISARM and request.param1)):
            raise FrameServiceError("Show arming requires a guarded auto_arm request")
        dispatch = self._frame_dispatch if key in ("navigate", "set_position", "land") else None

        def stopped_before_send() -> None:
            if dispatch:
                raise FrameCancelled()
            return None

        if self.stopping.is_set():
            return stopped_before_send()
        deadline = time.monotonic() + timeout
        client = self.clients[key]
        try:
            discovery_deadline = min(deadline, time.monotonic() + 0.5)
            while not client.service_is_ready():
                remaining = discovery_deadline - time.monotonic()
                if remaining <= 0.0:
                    if dispatch:
                        raise FrameServiceError(f"Service {key} unavailable, request not sent")
                    self.node.get_logger().warning(f"Service {key} is unavailable")
                    return None
                if self.stopping.wait(min(remaining, 0.05)):
                    return stopped_before_send()
            if self.stopping.is_set():
                return stopped_before_send()
            if time.monotonic() >= deadline:
                if dispatch:
                    raise FrameServiceError(f"Service {key} timed out before submission")
                self.node.get_logger().warning(f"Service {key} timed out")
                return None
            if dispatch:
                future = dispatch(key, client.call_async, request, deadline)
            else:
                future = client.call_async(request)
            try:
                finished = threading.Event()
                future.add_done_callback(lambda _future: finished.set())
                while True:
                    done = future.done()
                    if self.stopping.is_set():
                        return None
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        self.node.get_logger().warning(f"Service {key} timed out after submission, outcome unknown")
                        return None
                    if done:
                        return future.result()
                    finished.wait(min(remaining, 0.1))
            finally:
                if not future.done():
                    # This stops local waiting only. ROS may already have processed the request.
                    client.remove_pending_request(future)
                    future.cancel()
        except FrameServiceError:
            raise
        except Exception as exc:  # ROS reports transport/service exceptions through the future.
            self.node.get_logger().warning(f"Service {key} failed: {exc}")
            return None

    def get_telemetry(self, frame_id: str = "map", *, timeout: float = 2.0) -> Any | None:
        request = GetTelemetry.Request()
        request.frame_id = frame_id
        return self.call("get_telemetry", request, timeout=timeout)

    def height_ready(self) -> Any | None:
        if not self.clients["height_ready"].service_is_ready():
            return None
        return self.call("height_ready", Trigger.Request(), timeout=0.5)

    def navigate(self, *, x: float = math.nan, y: float = math.nan, z: float = math.nan,
                 yaw: float = math.nan, speed: float = 1.0, frame_id: str = "map",
                 auto_arm: bool = False) -> Any | None:
        request = Navigate.Request()
        request.x, request.y, request.z, request.yaw = map(float, (x, y, z, yaw))
        request.speed = float(speed)
        request.frame_id = frame_id
        request.auto_arm = bool(auto_arm)
        return self.call("navigate", request, timeout=15.0 if auto_arm else 5.0)

    def set_position(self, *, x: float = math.nan, y: float = math.nan, z: float = math.nan,
                     yaw: float = math.nan, frame_id: str = "map", auto_arm: bool = False) -> Any | None:
        request = SetPosition.Request()
        request.x, request.y, request.z, request.yaw = map(float, (x, y, z, yaw))
        request.frame_id = frame_id
        request.auto_arm = bool(auto_arm)
        return self.call("set_position", request, timeout=15.0 if auto_arm else 5.0)

    def set_velocity(self, *, vx: float = math.nan, vy: float = math.nan, vz: float = math.nan,
                     yaw: float = math.nan, frame_id: str = "map", auto_arm: bool = False) -> Any | None:
        request = SetVelocity.Request()
        request.vx, request.vy, request.vz, request.yaw = map(float, (vx, vy, vz, yaw))
        request.frame_id = frame_id
        request.auto_arm = bool(auto_arm)
        return self.call("set_velocity", request)

    def set_rates(self, *, roll_rate: float = math.nan, pitch_rate: float = math.nan,
                  yaw_rate: float = math.nan, thrust: float = math.nan,
                  auto_arm: bool = False) -> Any | None:
        request = SetRates.Request()
        request.roll_rate = float(roll_rate)
        request.pitch_rate = float(pitch_rate)
        request.yaw_rate = float(yaw_rate)
        request.thrust = float(thrust)
        request.auto_arm = bool(auto_arm)
        return self.call("set_rates", request)

    def set_attitude(self, *, roll: float = math.nan, pitch: float = math.nan,
                     yaw: float = math.nan, thrust: float = math.nan,
                     frame_id: str = "body", auto_arm: bool = False) -> Any | None:
        request = SetAttitude.Request()
        request.roll, request.pitch, request.yaw, request.thrust = map(float, (roll, pitch, yaw, thrust))
        request.frame_id = frame_id
        request.auto_arm = bool(auto_arm)
        return self.call("set_attitude", request)

    def set_led(self, effect: str = "", r: int = 0, g: int = 0, b: int = 0) -> Any | None:
        if not self.clients["led"].service_is_ready():
            return None
        request = SetLEDEffect.Request()
        request.effect = effect
        request.r, request.g, request.b = (max(0, min(255, int(value))) for value in (r, g, b))
        return self.call("led", request, timeout=2.0)

    def trigger(self, key: str) -> Any | None:
        return self.call(key, Trigger.Request(), timeout=7.0 if key == "land" else 5.0)

    def set_armed(self, armed: bool) -> Any | None:
        request = CommandBool.Request()
        request.value = bool(armed)
        return self.call("arming", request, timeout=6.0)

    def set_mode(self, mode: str) -> Any | None:
        request = SetMode.Request()
        request.base_mode = 0
        request.custom_mode = mode
        return self.call("set_mode", request)

    def command_long(self, command: int, params: tuple[float, ...]) -> Any | None:
        request = CommandLong.Request()
        request.broadcast = False
        request.command = int(command)
        request.confirmation = 0
        padded = tuple(params[:7]) + (0.0,) * max(0, 7 - len(params))
        for index, value in enumerate(padded[:7], start=1):
            setattr(request, f"param{index}", float(value))
        return self.call("command_long", request, timeout=6.0)

    def get_params(self, *names: str) -> list[int | float | None]:
        request = GetParameters.Request(names=list(names))
        response = self.call("param_get", request, timeout=1.0)
        if response is None or len(response.values) != len(names):
            return [None] * len(names)
        return [value.integer_value if value.type == ParameterType.PARAMETER_INTEGER
                else value.double_value if value.type == ParameterType.PARAMETER_DOUBLE
                else None for value in response.values]

    def set_param(self, name: str, *, integer: int | None = None,
                  real: float | None = None) -> Any | None:
        request = ParamSetV2.Request(param_id=name)
        if integer is not None:
            request.value.type = ParameterType.PARAMETER_INTEGER
            request.value.integer_value = int(integer)
        elif real is not None:
            request.value.type = ParameterType.PARAMETER_DOUBLE
            request.value.double_value = float(real)
        else:
            raise ValueError("A parameter value is required")
        return self.call("param_set", request)
