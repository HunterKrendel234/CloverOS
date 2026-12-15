"""Verify MAVROS launch settings and Wi-Fi startup without ROS or hardware."""

import importlib.util
import math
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
            DeclareLaunchArgument=capture, IncludeLaunchDescription=capture, RegisterEventHandler=capture,
            LogInfo=capture, OpaqueFunction=capture, SetEnvironmentVariable=capture,
        )
        modules = {
            "ament_index_python": SimpleNamespace(packages=packages),
            "ament_index_python.packages": packages,
            "launch": SimpleNamespace(LaunchDescription=capture),
            "launch.actions": launch_actions,
            "launch.event_handlers": SimpleNamespace(OnShutdown=capture),
            "launch.launch_description_sources": SimpleNamespace(AnyLaunchDescriptionSource=capture),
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

    def mavros_arguments(self, settings):
        return self.flight_actions(settings)[0]

    def test_shipped_config_defaults_to_tcp(self):
        shipped = yaml.safe_load((BRINGUP / "config/clover.yaml").read_text(encoding="utf-8"))
        self.assertEqual(shipped["mavros"]["gcs_bridge"], "tcp")
        include = self.mavros_arguments(shipped["mavros"])
        self.assertTrue(include.args[0].args[0].endswith("node.launch"))
        self.assertEqual(dict(include.launch_arguments)["gcs_url"], "tcp-l://0.0.0.0:5760")

    def test_mavros_respawn_is_enabled(self):
        include = self.mavros_arguments({})
        self.assertEqual(dict(include.launch_arguments)["respawn_mavros"], "true")

    def test_mavros_jazzy_plugin_parameters(self):
        config = BRINGUP / "config"
        plugins = yaml.safe_load((config / "mavros_plugins.yaml").read_text(encoding="utf-8"))
        self.assertCountEqual(plugins["/**"]["ros__parameters"]["plugin_allowlist"], [
            "altitude", "command", "distance_sensor", "ftp", "global_position", "imu",
            "local_position", "manual_control", "param", "px4flow", "rc_io", "setpoint_attitude",
            "setpoint_position", "setpoint_raw", "setpoint_velocity", "sys_status", "sys_time",
            "vision_pose",
        ])
        params = yaml.safe_load((config / "mavros_px4.yaml").read_text(encoding="utf-8"))

        def plugin(name):
            return params[f"/**/{name}"]["ros__parameters"]

        self.assertEqual(plugin("sys"), {"heartbeat_rate": 1.0, "conn_timeout": 10.0})
        self.assertEqual(plugin("time"), {
            "time_ref_source": "fcu", "timesync_mode": "MAVLINK", "timesync_rate": 10.0,
            "convergence_window": 500, "max_rtt_sample": 10, "system_time_rate": 1.0,
        })
        self.assertFalse(plugin("global_position")["tf.send"])
        self.assertEqual(plugin("local_position"), {
            "frame_id": "map", "tf.send": True, "tf.frame_id": "map", "tf.child_frame_id": "base_link",
        })
        self.assertEqual(plugin("imu")["frame_id"], "base_link")
        self.assertAlmostEqual(plugin("imu")["angular_velocity_stdev"], math.radians(0.02))
        self.assertEqual(plugin("setpoint_attitude"), {"use_quaternion": True, "reverse_thrust": False})
        self.assertEqual(plugin("setpoint_raw")["thrust_scaling"], 1.0)
        for name in ("setpoint_position", "setpoint_velocity"):
            self.assertEqual(plugin(name)["mav_frame"], "LOCAL_NED")
        self.assertEqual(plugin("vision_pose"), {"tf/listen": False})
        self.assertEqual(plugin("px4flow")["frame_id"], "px4flow")
        self.assertAlmostEqual(plugin("px4flow")["ranger_fov"], math.radians(6.8))
        self.assertEqual(yaml.safe_load(plugin("distance_sensor")["config"]), {
            "/rangefinder/range": {
                "subscriber": True, "id": 1, "orientation": "PITCH_270", "covariance": 1,
            },
            "/mavros/distance_sensor/rangefinder": {
                "id": 0, "frame_id": "rangefinder", "field_of_view": 0.5, "orientation": "PITCH_270",
            },
        })

    def test_flight_launch_frames_and_feature_switches(self):
        config = yaml.safe_load((BRINGUP / "config/clover.yaml").read_text(encoding="utf-8"))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "clover.yaml"

            def graph():
                path.write_text(yaml.safe_dump(config), encoding="utf-8")
                actions = self.launch({"config_file": str(path), "led_mode": "external"})
                nodes = {a.name: a for a in actions if hasattr(a, "name")}
                components = nodes["clover_camera_container"].composable_node_descriptions
                return nodes, {c.name: c for c in components}

            nodes, components = graph()
            self.assertEqual(nodes["main_camera_frame"].arguments, [
                "--x", "0.05", "--y", "0.0", "--z", "-0.07", "--roll", "3.1415926",
                "--pitch", "0.0", "--yaw", "-1.5707963", "--frame-id", "base_link",
                "--child-frame-id", "main_camera_optical"])
            self.assertEqual(nodes["rangefinder_frame"].arguments, [
                "--x", "0.0", "--y", "0.0", "--z", "-0.05", "--roll", "0.0",
                "--pitch", "1.5707963268", "--yaw", "0.0", "--frame-id", "base_link",
                "--child-frame-id", "rangefinder"])
            self.assertNotIn("aruco_detect", components)
            self.assertTrue(components["optical_flow"].parameters[0]["disable_on_vpe"])
            self.assertEqual(components["vpe_publisher"].parameters[0]["frame_id"], "")
            self.assertEqual(config["rangefinder"]["pass_statuses"], [0, 6, 7, 11])
            self.assertEqual(components["camera"].parameters[0]["FrameDurationLimits"], [25000, 25000])
            config["features"].update(aruco=True, aruco_map=True, aruco_vpe=True)
            _, components = graph()
            self.assertEqual(components["aruco_detect"].parameters[0]["corner_refinement_method"], 2)
            self.assertTrue(components["aruco_detect"].parameters[0]["use_map_markers"])
            self.assertEqual(components["aruco_map"].parameters[0]["frame_id"], "aruco_map_detected")
            vpe = components["vpe_publisher"]
            self.assertEqual(vpe.parameters[0]["frame_id"], "aruco_map_detected")
            self.assertEqual(vpe.parameters[0]["offset_frame_id"], "aruco_map")
            self.assertIn(("/vpe_publisher/pose_cov", "/aruco_map/pose"), vpe.remappings)
            config["aruco"]["placement"] = "ceiling"
            self.assertTrue(graph()[1]["aruco_map"].parameters[0]["flip_vertical"])
            config["aruco"]["placement"] = "unknown"
            self.assertEqual(graph()[1]["aruco_map"].parameters[0]["known_vertical"], "")

    def test_calibrations_scale_v024_full_field_coefficients(self):
        for path in (BRINGUP / "camera_info").glob("fisheye_cam_*.yaml"):
            info = yaml.safe_load(path.read_text(encoding="utf-8"))
            with self.subTest(path=path):
                scale = info["image_width"] / 640
                self.assertEqual(info["image_height"], scale * 480)
                self.assertEqual(info["distortion_model"], "plumb_bob")
                self.assertEqual(info["distortion_coefficients"]["data"],
                                 [0.215356885, -0.117472846, -0.000306197672, -0.000109444025,
                                  -0.00453657258, 0.573090623, -0.127574577, -0.0286125589])
                for key, indices, values in [
                    ("camera_matrix", (0, 2, 4, 5), (332.47884746146343, 320, 333.1761847948052, 240)),
                    ("projection_matrix", (0, 2, 5, 6),
                     (332.47884746146343, 324.38022493658536, 333.1761847948052, 219.6445547142857)),
                ]:
                    for index, value in zip(indices, values):
                        self.assertAlmostEqual(info[key]["data"][index], value * scale, places=9)

    def test_bridge_modes_and_explicit_override(self):
        for settings, expected in (
            ({}, "tcp-l://0.0.0.0:5760"),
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
                include = self.mavros_arguments(settings)
                self.assertEqual(dict(include.launch_arguments)["gcs_url"], expected)

    def test_custom_rangefinder_topic_is_configured_on_mavros_plugin_and_offboard(self):
        for override in (None, {"range_topic": "/other/range"}):
            with self.subTest(override=override):
                cleanup, mavros, *_, offboard = self.flight_actions({}, "/custom/range", override)
                path = Path(dict(mavros.launch_arguments)["config_yaml"])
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
