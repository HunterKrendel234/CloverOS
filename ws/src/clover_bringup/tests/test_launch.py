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
            normal = runpy.run_path(str(BRINGUP / "launch/clover.launch.py"))
            self.launch = normal["_launch_camera"]
            self.defaults = {a.args[0]: a.default_value
                             for a in normal["generate_launch_description"]().args[0]
                             if hasattr(a, "default_value")}
            entry = runpy.run_path(str(BRINGUP / "launch/pixracer_test.launch.py"))
            include, = entry["generate_launch_description"]().args[0]
            self.assertEqual(Path(include.args[0].args[0]), BRINGUP / "launch/clover.launch.py")
            self.test_args = dict(include.launch_arguments)
            self.test_profile = self.test_args["profile"]

    def profile_actions(self, profile=None, config=None):
        context = dict(self.defaults)
        if profile:
            context.update(self.test_args, profile=profile)
        if config is not None:
            temp = TemporaryDirectory()
            self.addCleanup(temp.cleanup)
            path = Path(temp.name) / "config.yaml"
            path.write_text(yaml.safe_dump(config), encoding="utf-8")
            context["config_file"] = str(path)
        actions = self.launch(context)
        nodes = {a.name: a.parameters[0] for a in actions
                 if getattr(a, "name", "") in ("simple_offboard", "vl53l1x_node")}
        mavros, = [dict(a.launch_arguments) for a in actions if hasattr(a, "launch_arguments")]
        path = Path(mavros["config_yaml"])
        if path != BRINGUP / "config/mavros_px4.yaml":
            self.addCleanup(path.unlink, missing_ok=True)
        params = yaml.safe_load(path.read_text(encoding="utf-8"))
        links = yaml.safe_load(params["/**/distance_sensor"]["ros__parameters"]["config"])
        plugins = yaml.safe_load(Path(mavros["pluginlists_yaml"]).read_text(encoding="utf-8"))
        self.assertTrue({"distance_sensor", "setpoint_raw"}.issubset(
            plugins["/**"]["ros__parameters"]["plugin_allowlist"]))
        return nodes["vl53l1x_node"], nodes["simple_offboard"], links

    def check_route(self, plan, enabled, topic="/rangefinder/range"):
        driver, offboard, links = plan
        self.assertIs(driver["near_takeoff"], enabled)
        self.assertIs(offboard["near_takeoff"], enabled)
        self.assertEqual(driver["topic"], topic)
        self.assertEqual(offboard["range_topic"], topic)
        self.assertEqual(offboard["terrain_frame_mode"], "range")
        inbound = topic + "/ekf" if enabled else topic
        self.assertEqual([k for k, v in links.items() if v.get("subscriber")], [inbound])
        self.assertEqual(links[inbound], dict(subscriber=True, id=1, orientation="PITCH_270", covariance=1))
        self.assertEqual(links["/mavros/distance_sensor/rangefinder"]["id"], 0)

    def test_installed_profile_defaults_and_single_switch(self):
        self.assertEqual(self.defaults["profile"], "production")
        self.assertEqual(self.test_profile, "pixracer_ekf2_vl53l1x")
        self.check_route(self.profile_actions(), False)
        self.check_route(self.profile_actions(self.test_profile), True)
        config = yaml.safe_load(Path(self.defaults["config_file"]).read_text(encoding="utf-8"))
        config["rangefinder"]["topic"] = "/custom/range"
        self.check_route(self.profile_actions(self.test_profile, config), True, "/custom/range")
        config["test_profiles"][self.test_profile]["near_takeoff"] = False
        self.check_route(self.profile_actions(self.test_profile, config), False, "/custom/range")
        del config["test_profiles"]
        self.check_route(self.profile_actions(self.test_profile, config), False, "/custom/range")

    def test_pixracer_preserves_led_service_and_has_no_automatic_uart_fallback(self):
        context = dict(self.defaults, **self.test_args)
        self.assertEqual(context["led_mode"], "external")
        with patch.object(Path, "exists", return_value=False):
            actions = self.launch(context)
        self.assertFalse(any(getattr(a, "name", "") == "led_node" for a in actions))
        mavros, = [dict(a.launch_arguments) for a in actions if hasattr(a, "launch_arguments")]
        path = Path(mavros["config_yaml"])
        self.assertNotEqual(path, BRINGUP / "config/mavros_px4.yaml")
        self.addCleanup(path.unlink, missing_ok=True)
        self.assertEqual(mavros["fcu_url"], "serial:///dev/ttyACM0:921600")

    def test_inconsistent_near_takeoff_configuration_fails_before_launch(self):
        for section, key, value in (
            ("simple_offboard", "near_takeoff", True), ("rangefinder", "near_takeoff", False),
            ("features", "rangefinder", False), ("features", "mavros", False),
            ("simple_offboard", "range_topic", "/wrong"), ("rangefinder", "frame_id", "wrong"),
            ("rangefinder", "max_range", 3.), ("rangefinder", "min_range", .1),
            ("rangefinder", "pass_statuses", [3]), ("rangefinder", "topic", "/bad/"),
            ("mavros", "tgt_system", "2"), ("mavros", "tgt_component", "2"),
            ("simple_offboard", "mavros", "other"),
        ):
            config = yaml.safe_load(Path(self.defaults["config_file"]).read_text(encoding="utf-8"))
            config[section][key] = value
            with self.subTest(section=section, key=key), self.assertRaises(ValueError):
                self.profile_actions(self.test_profile, config)
        config = yaml.safe_load(Path(self.defaults["config_file"]).read_text(encoding="utf-8"))
        config["test_profiles"][self.test_profile]["near_takeoff"] = "false"
        with self.assertRaisesRegex(ValueError, "boolean"):
            self.profile_actions(self.test_profile, config)

    def flight_actions(self, settings, range_topic="/rangefinder/range", offboard=None):
        with TemporaryDirectory() as directory:
            config = Path(directory) / "clover.yaml"
            config.write_text(yaml.safe_dump({
                "features": {"camera": False, "web": False},
                "mavros": settings,
                "rangefinder": {"topic": range_topic},
                "simple_offboard": offboard or {},
            }), encoding="utf-8")
            return self.launch({"config_file": str(config), "led_mode": "inline", "profile": "production"})

    def mavros_arguments(self, settings):
        return self.flight_actions(settings)[0]

    def test_camera_profiles_and_map_frames(self):
        config = yaml.safe_load((BRINGUP / "config/clover.yaml").read_text(encoding="utf-8"))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "clover.yaml"

            def components():
                path.write_text(yaml.safe_dump(config), encoding="utf-8")
                actions = self.launch({"config_file": str(path), "led_mode": "external", "profile": "production"})
                container, = [a for a in actions if hasattr(a, "composable_node_descriptions")]
                nodes = container.composable_node_descriptions
                self.assertEqual(sum(n.plugin == "camera::CameraNode" for n in nodes), 1)
                self.assertTrue(all(n.extra_arguments == [{"use_intra_process_comms": True}] for n in nodes))
                return {n.name: n for n in nodes}

            nodes = components()
            self.assertNotIn("aruco_detect", nodes)
            self.assertNotIn("aruco_map", nodes)
            camera = nodes["camera"].parameters[0]
            self.assertEqual((camera["width"], camera["height"], camera["sensor_mode"]), (960, 720, "1296:972"))
            self.assertEqual(camera["FrameDurationLimits"], [33333, 33333])
            self.assertFalse(camera["use_node_time"])
            self.assertEqual(camera["camera_info_url"], (BRINGUP / "camera_info/fisheye_cam_960x720.yaml").as_uri())
            split = nodes["camera_splitter_node"].parameters[0]
            self.assertEqual((split["output_width"], split["output_height"]), (320, 240))
            self.assertEqual((split["output_fps"], split["throttled_fps"]), (35, 5))
            bootstrap = nodes["vpe_publisher"].parameters[0]
            self.assertTrue(bootstrap["force_init"])
            self.assertEqual((bootstrap["frame_id"], bootstrap["offset_frame_id"]), ("", ""))
            self.assertFalse(nodes["optical_flow"].parameters[0]["disable_on_vpe"])

            config["features"].update(aruco=True, aruco_detect=True, aruco_map=True, aruco_vpe=True)
            nodes = components()
            board = nodes["aruco_map"].parameters[0]
            vpe = nodes["vpe_publisher"]
            self.assertEqual(Path(board["map"]), BRINGUP / "maps/map.txt")
            self.assertEqual(board["frame_id"], "aruco_map_detected")
            self.assertEqual(board["markers_parent_frame"], "aruco_map")
            self.assertEqual(vpe.parameters[0]["frame_id"], board["frame_id"])
            self.assertEqual(vpe.parameters[0]["offset_frame_id"], "aruco_map")
            self.assertIn(("/vpe_publisher/pose_cov", "/aruco_map/pose"), vpe.remappings)
            self.assertTrue(nodes["aruco_detect"].parameters[0]["use_map_markers"])
            self.assertFalse(nodes["optical_flow"].parameters[0]["disable_on_vpe"])

    def test_fcu_auto_detection_and_explicit_override(self):
        for usb, forced, expected in ((True, "auto", "ttyACM0"), (False, "auto", "ttyAMA0"),
                                      (True, "uart", "ttyAMA0"), (False, "usb", "ttyACM0")):
            with self.subTest(usb=usb, forced=forced), patch.object(Path, "exists", return_value=usb):
                include = self.mavros_arguments({"fcu_conn": forced})
                self.assertEqual(dict(include.launch_arguments)["fcu_url"], f"serial:///dev/{expected}:921600")
        url = "udp://127.0.0.1:14550@127.0.0.1:14551"
        include = self.mavros_arguments({"fcu_conn": "usb", "fcu_url": url})
        self.assertEqual(dict(include.launch_arguments)["fcu_url"], url)

    def test_shipped_config_defaults_to_tcp(self):
        shipped = yaml.safe_load((BRINGUP / "config/clover.yaml").read_text(encoding="utf-8"))
        self.assertEqual(shipped["mavros"]["gcs_bridge"], "tcp")
        include = self.mavros_arguments(shipped["mavros"])
        self.assertTrue(include.args[0].args[0].endswith("node.launch"))
        self.assertEqual(dict(include.launch_arguments)["gcs_url"], "tcp-l://0.0.0.0:5760")

    def test_mavros_respawn_is_enabled(self):
        include = self.mavros_arguments({})
        self.assertEqual(dict(include.launch_arguments)["respawn_mavros"], "true")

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
