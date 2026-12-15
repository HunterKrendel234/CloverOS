"""Ergonomic ROS 2 Jazzy Python helper mirroring the original Clover flight API."""

from __future__ import annotations

import math
import time
from collections.abc import Iterator
from typing import Any

from clover_msgs.srv import (
    GetTelemetry,
    Navigate,
    NavigateGlobal,
    SetAltitude,
    SetAttitude,
    SetLEDEffect,
    SetPosition,
    SetRates,
    SetVelocity,
    SetYaw,
    SetYawRate,
)
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_srvs.srv import Trigger


class CloverClient(Node):
    """Synchronous-style ROS 2 client for Clover services."""

    def __init__(self, node_name: str = "clover_client") -> None:
        super().__init__(node_name)
        self._service_clients: dict[str, Any] = {}

    def _call(self, service_name: str, service_type: Any, request: Any, timeout_sec: float = 5.0) -> Any:
        if not math.isfinite(timeout_sec) or timeout_sec <= 0.0:
            raise ValueError("Service timeout must be finite and positive")
        deadline = time.monotonic() + timeout_sec
        client = self._service_clients.get(service_name)
        if client is None:
            client = self.create_client(service_type, service_name)
            self._service_clients[service_name] = client
        while not client.service_is_ready():
            if not rclpy.ok():
                raise ExternalShutdownException()
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise TimeoutError(f"ROS 2 service '{service_name}' is not available")
            time.sleep(min(0.05, remaining))
        if not rclpy.ok():
            raise ExternalShutdownException()
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out before calling '{service_name}'")
        future = client.call_async(request)
        try:
            while not future.done():
                if not rclpy.ok():
                    raise ExternalShutdownException()
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise TimeoutError(f"Timed out waiting for response from '{service_name}'")
                rclpy.spin_once(self, timeout_sec=min(0.05, remaining))
            return future.result()
        finally:
            if not future.done():
                client.remove_pending_request(future)
                future.cancel()

    def _wait_telemetry(
        self, frame_id: str, timeout_sec: float, timeout_message: str,
    ) -> Iterator[GetTelemetry.Response]:
        deadline = time.monotonic() + timeout_sec
        while rclpy.ok():
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                break
            telemetry = self.get_telemetry(frame_id=frame_id, timeout_sec=min(5.0, remaining))
            if time.monotonic() >= deadline:
                break
            if not telemetry.connected:
                raise RuntimeError("FCU telemetry is disconnected or stale")
            yield telemetry
            time.sleep(min(0.2, max(0.0, deadline - time.monotonic())))
        if not rclpy.ok():
            raise ExternalShutdownException()
        raise TimeoutError(timeout_message)

    def get_telemetry(self, frame_id: str = "map", timeout_sec: float = 5.0) -> GetTelemetry.Response:
        req = GetTelemetry.Request()
        req.frame_id = frame_id
        return self._call("/get_telemetry", GetTelemetry, req, timeout_sec=timeout_sec)

    def navigate(
        self,
        x: float = 0.0,
        y: float = 0.0,
        z: float = 0.0,
        yaw: float = float("nan"),
        speed: float = 0.5,
        frame_id: str = "",
        auto_arm: bool = False,
        timeout_sec: float = 10.0,
    ) -> Navigate.Response:
        req = Navigate.Request()
        req.x, req.y, req.z, req.yaw, req.speed = float(x), float(y), float(z), float(yaw), float(speed)
        req.frame_id = frame_id
        req.auto_arm = bool(auto_arm)
        return self._call("/navigate", Navigate, req, timeout_sec=timeout_sec)

    def navigate_wait(
        self,
        x: float = 0.0,
        y: float = 0.0,
        z: float = 0.0,
        yaw: float = float("nan"),
        speed: float = 0.5,
        frame_id: str = "body",
        auto_arm: bool = False,
        tolerance: float = 0.2,
        *,
        timeout_sec: float = 60.0,
    ) -> Navigate.Response:
        if not math.isfinite(timeout_sec) or timeout_sec <= 0.0:
            raise ValueError("Arrival timeout must be finite and positive")
        if not math.isfinite(tolerance) or tolerance <= 0.0:
            raise ValueError("Arrival tolerance must be finite and positive")
        res = self.navigate(x=x, y=y, z=z, yaw=yaw, speed=speed, frame_id=frame_id, auto_arm=auto_arm)
        if not res.success:
            raise RuntimeError(res.message or "navigate failed")
        for telem in self._wait_telemetry(
            "navigate_target", timeout_sec, f"Timed out reaching the waypoint in '{frame_id or 'map'}'",
        ):
            if not telem.armed:
                raise RuntimeError("Vehicle disarmed while navigating")
            if telem.mode != "OFFBOARD":
                raise RuntimeError(f"Vehicle left OFFBOARD while navigating (mode: {telem.mode})")
            if not all(math.isfinite(value) for value in (telem.x, telem.y, telem.z)):
                raise RuntimeError("Navigation target telemetry is unavailable")
            if math.hypot(telem.x, telem.y, telem.z) < tolerance:
                return res

    def navigate_global(
        self,
        lat: float,
        lon: float,
        z: float = 0.0,
        yaw: float = float("nan"),
        speed: float = 0.5,
        frame_id: str = "map",
        auto_arm: bool = False,
        timeout_sec: float = 10.0,
    ) -> NavigateGlobal.Response:
        req = NavigateGlobal.Request()
        req.lat, req.lon, req.z, req.yaw, req.speed = float(lat), float(lon), float(z), float(yaw), float(speed)
        req.frame_id = frame_id
        req.auto_arm = bool(auto_arm)
        return self._call("/navigate_global", NavigateGlobal, req, timeout_sec=timeout_sec)

    def set_position(
        self,
        x: float = 0.0,
        y: float = 0.0,
        z: float = 0.0,
        yaw: float = float("nan"),
        frame_id: str = "",
        auto_arm: bool = False,
    ) -> SetPosition.Response:
        req = SetPosition.Request()
        req.x, req.y, req.z, req.yaw = float(x), float(y), float(z), float(yaw)
        req.frame_id = frame_id
        req.auto_arm = bool(auto_arm)
        return self._call("/set_position", SetPosition, req)

    def set_velocity(
        self,
        vx: float = 0.0,
        vy: float = 0.0,
        vz: float = 0.0,
        yaw: float = float("nan"),
        frame_id: str = "",
        auto_arm: bool = False,
    ) -> SetVelocity.Response:
        req = SetVelocity.Request()
        req.vx, req.vy, req.vz, req.yaw = float(vx), float(vy), float(vz), float(yaw)
        req.frame_id = frame_id
        req.auto_arm = bool(auto_arm)
        return self._call("/set_velocity", SetVelocity, req)

    def set_attitude(
        self,
        roll: float = 0.0,
        pitch: float = 0.0,
        yaw: float = 0.0,
        thrust: float = 0.5,
        frame_id: str = "body",
        auto_arm: bool = False,
    ) -> SetAttitude.Response:
        req = SetAttitude.Request()
        req.roll, req.pitch, req.yaw, req.thrust = float(roll), float(pitch), float(yaw), float(thrust)
        req.frame_id = frame_id
        req.auto_arm = bool(auto_arm)
        return self._call("/set_attitude", SetAttitude, req)

    def set_rates(
        self,
        roll_rate: float = 0.0,
        pitch_rate: float = 0.0,
        yaw_rate: float = 0.0,
        thrust: float = 0.5,
        auto_arm: bool = False,
    ) -> SetRates.Response:
        req = SetRates.Request()
        req.roll_rate, req.pitch_rate, req.yaw_rate, req.thrust = (
            float(roll_rate), float(pitch_rate), float(yaw_rate), float(thrust)
        )
        req.auto_arm = bool(auto_arm)
        return self._call("/set_rates", SetRates, req)

    def set_altitude(self, z: float, frame_id: str = "map") -> SetAltitude.Response:
        req = SetAltitude.Request()
        req.z = float(z)
        req.frame_id = frame_id
        return self._call("/set_altitude", SetAltitude, req)

    def set_yaw(self, yaw: float, frame_id: str = "map") -> SetYaw.Response:
        req = SetYaw.Request()
        req.yaw = float(yaw)
        req.frame_id = frame_id
        return self._call("/set_yaw", SetYaw, req)

    def set_yaw_rate(self, yaw_rate: float) -> SetYawRate.Response:
        req = SetYawRate.Request()
        req.yaw_rate = float(yaw_rate)
        return self._call("/set_yaw_rate", SetYawRate, req)

    def land(self, timeout_sec: float = 5.0) -> Trigger.Response:
        return self._call("/land", Trigger, Trigger.Request(), timeout_sec=timeout_sec)

    def land_wait(self, *, timeout_sec: float = 30.0) -> Trigger.Response:
        if not math.isfinite(timeout_sec) or timeout_sec <= 0.0:
            raise ValueError("Landing timeout must be finite and positive")
        res = self.land()
        if not res.success:
            raise RuntimeError(res.message or "land failed")
        for telem in self._wait_telemetry("map", timeout_sec, "Timed out waiting for disarm after land"):
            if not telem.armed:
                return res
            if telem.mode != "AUTO.LAND":
                raise RuntimeError(f"Vehicle left AUTO.LAND while armed (mode: {telem.mode})")

    def release(self) -> Trigger.Response:
        return self._call("/simple_offboard/release", Trigger, Trigger.Request())

    def set_effect(
        self,
        effect: str = "fill",
        r: int = 0,
        g: int = 0,
        b: int = 0,
        timeout_sec: float = 5.0,
    ) -> SetLEDEffect.Response:
        req = SetLEDEffect.Request()
        req.effect = str(effect)
        req.r = max(0, min(255, int(r)))
        req.g = max(0, min(255, int(g)))
        req.b = max(0, min(255, int(b)))
        return self._call("/led/set_effect", SetLEDEffect, req, timeout_sec=timeout_sec)
