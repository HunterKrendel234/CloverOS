"""Bounded flight helpers for scripts using the rospy compatibility layer."""

from __future__ import annotations

import math
import time
from collections.abc import Iterator

import rospy
from std_srvs.srv import Trigger

from .srv import GetTelemetry, Navigate


def _telemetry_until(
    frame_id: str, timeout_sec: float, timeout_message: str,
) -> Iterator[GetTelemetry.Response]:
    deadline = time.monotonic() + timeout_sec
    proxy = rospy.ServiceProxy("get_telemetry", GetTelemetry)
    try:
        while not rospy.is_shutdown():
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                break
            telemetry = proxy.call_with_timeout(min(5.0, remaining), frame_id=frame_id)
            if time.monotonic() >= deadline:
                break
            if not telemetry.connected:
                raise RuntimeError("FCU telemetry is disconnected or stale")
            yield telemetry
            rospy.sleep(min(0.2, max(0.0, deadline - time.monotonic())))
    finally:
        proxy.close()
    if rospy.is_shutdown():
        raise rospy.ROSInterruptException("ROS shutdown while waiting for telemetry")
    raise TimeoutError(timeout_message)


def navigate_wait(
    x: float = 0.0, y: float = 0.0, z: float = 0.0, yaw: float = math.nan,
    speed: float = 0.5, frame_id: str = "", auto_arm: bool = False,
    tolerance: float = 0.2, *, timeout_sec: float = 60.0,
) -> Navigate.Response:
    """Request a waypoint and wait for arrival in armed OFFBOARD."""
    if not math.isfinite(timeout_sec) or timeout_sec <= 0.0:
        raise ValueError("Arrival timeout must be finite and positive")
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("Arrival tolerance must be finite and positive")
    proxy = rospy.ServiceProxy("navigate", Navigate)
    try:
        response = proxy(x=x, y=y, z=z, yaw=yaw, speed=speed, frame_id=frame_id, auto_arm=auto_arm)
    finally:
        proxy.close()
    if not response.success:
        raise RuntimeError(response.message or "navigate failed")

    for telemetry in _telemetry_until(
        "navigate_target", timeout_sec, f"Timed out reaching the waypoint in '{frame_id or 'map'}'",
    ):
        if not telemetry.armed:
            raise RuntimeError("Vehicle disarmed while navigating")
        if telemetry.mode != "OFFBOARD":
            raise RuntimeError(f"Vehicle left OFFBOARD while navigating (mode: {telemetry.mode})")
        distance = math.hypot(telemetry.x, telemetry.y, telemetry.z)
        if not math.isfinite(distance):
            raise RuntimeError("Navigation target telemetry is unavailable")
        if distance < tolerance:
            return response


def land_wait(*, timeout_sec: float = 30.0) -> Trigger.Response:
    """Request landing and wait for a fresh FCU state confirming disarm."""
    if not math.isfinite(timeout_sec) or timeout_sec <= 0.0:
        raise ValueError("Landing timeout must be finite and positive")
    proxy = rospy.ServiceProxy("land", Trigger)
    try:
        response = proxy()
    finally:
        proxy.close()
    if not response.success:
        raise RuntimeError(response.message or "land failed")

    for telemetry in _telemetry_until("map", timeout_sec, "Timed out waiting for disarm after land"):
        if not telemetry.armed:
            return response
        if telemetry.mode != "AUTO.LAND":
            raise RuntimeError(f"Vehicle left AUTO.LAND while armed (mode: {telemetry.mode})")
