"""Verify MAVROS launch settings and Wi-Fi startup without ROS or hardware."""

import importlib.util
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml


BRINGUP = Path(__file__).resolve().parents[1]


class LaunchTests(unittest.TestCase):
    def setUp(self):
        packages = SimpleNamespace(get_package_share_directory=lambda _package: str(BRINGUP))

        def capture(*args, **kwargs):
            return SimpleNamespace(args=args, **kwargs)

        launch_actions = SimpleNamespace(
            DeclareLaunchArgument=capture, RegisterEventHandler=capture,
            LogInfo=capture, OpaqueFunction=capture, SetEnvironmentVariable=capture,
        )
        modules = {
            "ament_index_python": SimpleNamespace(packages=packages),
            "ament_index_python.packages": packages,
            "launch": SimpleNamespace(LaunchDescription=capture),
            "launch.actions": launch_actions,
            "launch.event_handlers": SimpleNamespace(OnShutdown=capture),
            "launch.substitutions": SimpleNamespace(
                LaunchConfiguration=lambda name: SimpleNamespace(perform=lambda context: context[name]),
            ),
            "launch_ros": SimpleNamespace(),
            "launch_ros.actions": SimpleNamespace(ComposableNodeContainer=capture, Node=capture),
            "launch_ros.descriptions": SimpleNamespace(ComposableNode=capture),
        }
        with patch.dict(sys.modules, modules):
            self.launch = runpy.run_path(str(BRINGUP / "launch/clover.launch.py"))["_launch_camera"]

    def flight_actions(self, settings, range_topic="/rangefinder/range", offboard=None):
        with TemporaryDirectory() as directory:
            config = Path(directory) / "clover.yaml"
            config.write_text(yaml.safe_dump({
                "features": {"camera": False, "web": False},
                "mavros": settings,
                "rangefinder": {"topic": range_topic},
                "simple_offboard": offboard or {},
            }), encoding="utf-8")
            return self.launch({"config_file": str(config), "led_mode": "inline"})

    def mavros_node(self, settings):
        return self.flight_actions(settings)[0]

    def test_shipped_config_defaults_to_tcp(self):
        shipped = yaml.safe_load((BRINGUP / "config/clover.yaml").read_text(encoding="utf-8"))
        self.assertEqual(shipped["mavros"]["gcs_bridge"], "tcp")
        mavros = self.mavros_node(shipped["mavros"])
        self.assertEqual(mavros.parameters[0]["gcs_url"], "tcp-l://0.0.0.0:5760")

    def test_mavros_launch(self):
        mavros = self.mavros_node({"tgt_system": "3", "tgt_component": "4"})
        self.assertEqual((mavros.package, mavros.executable), ("mavros", "mavros_node"))
        self.assertEqual(mavros.namespace, "/mavros")
        self.assertEqual(mavros.ros_arguments, ["-r", "mavros:__ns:=/"])
        self.assertTrue(mavros.respawn)
        params, plugins, config = mavros.parameters
        self.assertEqual((params["tgt_system"], params["tgt_component"]), (3, 4))
        self.assertEqual(Path(plugins), BRINGUP / "config/mavros_plugins.yaml")
        self.assertEqual(Path(config), BRINGUP / "config/mavros_px4.yaml")
        parameters = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
        sensors = yaml.safe_load(parameters["/**/distance_sensor"]["ros__parameters"]["config"])
        self.assertTrue(sensors["/rangefinder/range"]["subscriber"])

    def test_bridge_modes_and_explicit_override(self):
        for settings, expected in (
            ({}, "udp-pb://0.0.0.0:14555@:14550"),
            ({"gcs_bridge": "udp-pb"}, "udp-pb://0.0.0.0:14555@:14550"),
            ({"gcs_bridge": "udp-b"}, "udp-b://0.0.0.0:14555@:14550"),
            ({"gcs_bridge": "udp"}, "udp://0.0.0.0:14550@"),
            ({"gcs_bridge": "tcp"}, "tcp-l://0.0.0.0:5760"),
            ({"gcs_bridge": False}, ""),
            ({"gcs_url": ""}, ""),
            ({"gcs_url": "false"}, ""),
            ({"gcs_url": "udp://@:14600", "gcs_bridge": "tcp"}, "udp://@:14600"),
        ):
            with self.subTest(settings=settings):
                mavros = self.mavros_node(settings)
                self.assertEqual(mavros.parameters[0]["gcs_url"], expected)

    def test_custom_rangefinder_topic_is_configured_on_mavros_plugin_and_offboard(self):
        for override in (None, {"range_topic": "/other/range"}):
            with self.subTest(override=override):
                cleanup, mavros, *_, offboard = self.flight_actions({}, "/custom/range", override)
                path = Path(mavros.parameters[-1])
                self.addCleanup(path.unlink, missing_ok=True)
                parameters = yaml.safe_load(path.read_text(encoding="utf-8"))
                sensors = yaml.safe_load(parameters["/**/distance_sensor"]["ros__parameters"]["config"])
                self.assertNotIn("/rangefinder/range", sensors)
                self.assertTrue(sensors["/custom/range"]["subscriber"])
                self.assertEqual(sensors["/custom/range"]["id"], 1)
                self.assertEqual(sensors["/mavros/distance_sensor/rangefinder"]["id"], 0)
                self.assertEqual(offboard.parameters[0]["range_topic"],
                                 override["range_topic"] if override else "/custom/range")
                cleanup.args[0].on_shutdown[0].function(None)
                self.assertFalse(path.exists())


class WifiManagerTests(unittest.TestCase):
    def setUp(self):
        path = BRINGUP.parents[2] / "system/clover-wifi-manager.py"
        spec = importlib.util.spec_from_file_location("clover_wifi_manager", path)
        assert spec and spec.loader
        self.wifi = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.wifi)

    def test_client_hostname_from_wifi_config(self):
        wifi = self.wifi
        for setting, expected in (
            ("", "clover"),
            ("client_hostname=\n", "clover"),
            ("client_hostname=  7-Rover  \n", "7-rover"),
            ("client_hostname=rover.local\n", "clover"),
            ("client_hostname=-rover\n", "clover"),
            (f"client_hostname={'a' * 64}\n", "clover"),
        ):
            with (
                self.subTest(setting=setting),
                TemporaryDirectory() as directory,
                patch.object(wifi, "run"),
                patch.object(wifi, "wifi_interface", return_value="wlan0"),
                patch.object(wifi, "start_client", return_value=True) as start_client,
                patch.object(wifi, "apply_client_hostname") as apply_hostname,
            ):
                config = Path(directory) / "clover-wifi.ini"
                config.write_text(f"[wifi]\nssid=router\npsk=abcdefgh\n{setting}", encoding="utf-8")
                self.assertEqual(wifi.main(["--config", str(config), "--boot-config", str(config)]), 0)
                start_client.assert_called_once_with("wlan0", "router", "abcdefgh", expected)
                apply_hostname.assert_called_once_with(expected)

    def test_client_dhcp_uses_default_or_custom_hostname(self):
        wifi = self.wifi

        def run(command, **_kwargs):
            stdout = f"{wifi.CLIENT_PROFILE}:wlan0\n" if "--active" in command else ""
            return subprocess.CompletedProcess(command, 0, stdout, "")

        for args, expected in (((), "clover"), (("rover-7",), "rover-7")):
            with self.subTest(args=args), patch.object(subprocess, "run", side_effect=run) as commands:
                self.assertTrue(wifi.start_client("wlan0", "router", "abcdefgh", *args))
                profile = ["nmcli", "connection", "modify", wifi.CLIENT_PROFILE]
                modification = next(call.args[0] for call in commands.call_args_list if call.args[0][:4] == profile)
                settings = dict(zip(modification[4::2], modification[5::2]))
                for family in ("ipv4", "ipv6"):
                    self.assertEqual(settings[f"{family}.dhcp-hostname"], expected)
                    self.assertEqual(settings[f"{family}.dhcp-send-hostname"], "yes")

    def test_wifi_starts_when_optional_settings_are_rejected(self):
        wifi = self.wifi

        route = ["ip", "route", "replace", "255.255.255.255/32", "dev", "wlan0"]
        isolation = ["nmcli", "connection", "modify", wifi.AP_PROFILE, "802-11-wireless.ap-isolation", "no"]
        for profile in (wifi.AP_PROFILE, wifi.CLIENT_PROFILE):
            def run(command, **_kwargs):
                if command == route or "ipv4.routes" in command:
                    return subprocess.CompletedProcess(command, 2, "", "broadcast route rejected")
                if "802-11-wireless.ap-isolation" in command:
                    return subprocess.CompletedProcess(command, 2, "", "isolation property unsupported")
                stdout = f"{profile}:wlan0\n" if "--active" in command else ""
                return subprocess.CompletedProcess(command, 0, stdout, "")

            with (
                self.subTest(profile=profile),
                patch.object(wifi, "serial_suffix", return_value="AB12"),
                patch.object(subprocess, "run", side_effect=run) as commands,
                self.assertLogs(wifi.LOG, level="WARNING") as logs,
            ):
                if profile == wifi.AP_PROFILE:
                    wifi.start_ap("wlan0")
                else:
                    self.assertTrue(wifi.start_client("wlan0", "router", "abcdefgh"))

                calls = [call.args[0] for call in commands.call_args_list]
                wait = "20" if profile == wifi.AP_PROFILE else "30"
                up = calls.index(["nmcli", "--wait", wait, "connection", "up", profile, "ifname", "wlan0"])
                self.assertLess(up, calls.index(route))
                self.assertIn("broadcast route rejected", "\n".join(logs.output))
                if profile == wifi.AP_PROFILE:
                    self.assertLess(calls.index(isolation), up)
                    self.assertIn("isolation property unsupported", "\n".join(logs.output))


if __name__ == "__main__":
    unittest.main()
