#!/usr/bin/env python3
"""Fly in aruco_map after enabling ArUco and verifying the map position."""

from __future__ import annotations

import math
import time

from clover_peripherals.clover_client import CloverClient
import rclpy
from rclpy.executors import ExternalShutdownException


def main() -> None:
    rclpy.init()
    clover = CloverClient("example_aruco_flight")
    try:
        pose = clover.get_telemetry(frame_id="aruco_map")
        if not pose.connected:
            raise RuntimeError("FCU telemetry is disconnected or stale")
        if pose.frame_id != "aruco_map" or not all(math.isfinite(v) for v in (pose.x, pose.y, pose.z, pose.yaw)):
            raise RuntimeError("No current pose in aruco_map, check the map and marker visibility")
        print("Taking off...")
        clover.navigate_wait(x=0.0, y=0.0, z=1.0, frame_id="body", auto_arm=True)
        print("Flying to aruco_map (1.0, 1.0, 1.0)...")
        clover.navigate_wait(x=1.0, y=1.0, z=1.0, frame_id="aruco_map")
        time.sleep(2.0)
        print("Returning to aruco_map (0.0, 0.0, 1.0)...")
        clover.navigate_wait(x=0.0, y=0.0, z=1.0, frame_id="aruco_map")
        time.sleep(1.0)
        print("Landing...")
        clover.land_wait()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        clover.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
