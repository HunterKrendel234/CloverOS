"""CloverClient and example missions with no FCU or running services."""

import math
from pathlib import Path
import runpy
import unittest
from unittest.mock import Mock, patch

import rclpy
from clover_msgs.srv import GetTelemetry, Navigate
from rclpy.executors import ExternalShutdownException
from std_srvs.srv import Trigger

from clover_peripherals.clover_client import CloverClient


class FlightApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def setUp(self):
        self.client = CloverClient("test_flight_api")
        self.addCleanup(self.client.destroy_node)

    def test_jazzy_client_registry_and_reuse(self):
        # Exercise Node.create_client, without ever sending a request.
        with patch.object(rclpy, "ok", return_value=False):
            for _ in range(2):
                with self.assertRaises(ExternalShutdownException):
                    self.client.get_telemetry()
        self.assertEqual(len(list(self.client.clients)), 1)

    def test_invalid_budget_or_tolerance_sends_nothing(self):
        with patch.object(self.client, "create_client", side_effect=AssertionError("unexpected service")) as create:
            for invalid in (math.inf, math.nan, 0.0, -0.5):
                with self.subTest(tolerance=invalid), self.assertRaises(ValueError):
                    self.client.navigate_wait(auto_arm=True, tolerance=invalid)
                with self.subTest(timeout=invalid), self.assertRaises(ValueError):
                    self.client.get_telemetry(timeout_sec=invalid)
            create.assert_not_called()

    def test_failure_does_not_consume_previous_goal(self):
        with patch.object(self.client, "_call", return_value=Navigate.Response(message="Busy")) as call:
            with self.assertRaisesRegex(RuntimeError, "Busy"):
                self.client.navigate_wait(frame_id="aruco_4")
        call.assert_called_once()
        self.assertEqual(call.call_args.args[0], "/navigate")

    def test_landing_requires_disarm_or_reports_pilot_takeover(self):
        accepted = Trigger.Response(success=True)
        landing = GetTelemetry.Response(connected=True, armed=True, mode="AUTO.LAND")
        for final, error in (
            (GetTelemetry.Response(connected=True, armed=False), None),
            (GetTelemetry.Response(connected=True, armed=True, mode="POSCTL"), "POSCTL"),
            (GetTelemetry.Response(connected=False, armed=False), "disconnected"),
        ):
            with (
                self.subTest(error=error),
                patch.object(self.client, "_call", side_effect=[accepted, landing, final]) as call,
                patch("clover_peripherals.clover_client.time.sleep"),
            ):
                if error:
                    with self.assertRaisesRegex(RuntimeError, error):
                        self.client.land_wait()
                else:
                    self.assertIs(self.client.land_wait(), accepted)
                self.assertEqual([c.args[0] for c in call.call_args_list],
                                 ["/land", "/get_telemetry", "/get_telemetry"])


class ArucoExampleTests(unittest.TestCase):
    def run_example(self, telemetry):
        example = Path(__file__).resolve().parents[2] / "clover_bringup/examples/aruco_flight.py"
        self.client = Mock()
        self.client.get_telemetry.return_value = telemetry
        with (
            patch("clover_peripherals.clover_client.CloverClient", return_value=self.client),
            patch.object(rclpy, "init"),
            patch.object(rclpy, "shutdown"),
            patch("time.sleep"),
            patch("builtins.print"),
        ):
            runpy.run_path(str(example))["main"]()

    def test_no_takeoff_without_connected_map_pose(self):
        for connected, x in ((True, math.nan), (False, 0.0)):
            with self.subTest(connected=connected):
                with self.assertRaisesRegex(RuntimeError, "aruco_map|FCU"):
                    self.run_example(GetTelemetry.Response(frame_id="aruco_map", connected=connected, x=x))
                self.client.navigate_wait.assert_not_called()
                self.client.land_wait.assert_not_called()
                self.client.destroy_node.assert_called_once()

    def test_map_check_precedes_body_takeoff_and_map_commands(self):
        self.run_example(GetTelemetry.Response(frame_id="aruco_map", connected=True))
        self.assertEqual(self.client.method_calls[0][0], "get_telemetry")
        self.client.get_telemetry.assert_called_once_with(frame_id="aruco_map")
        nav = self.client.navigate_wait.call_args_list
        self.assertEqual([c.kwargs["frame_id"] for c in nav], ["body", "aruco_map", "aruco_map"])
        self.assertEqual([c.kwargs.get("auto_arm", False) for c in nav], [True, False, False])
        self.client.land_wait.assert_called_once()
