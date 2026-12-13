from __future__ import annotations

import importlib.util
import math
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from clover_show.animation import Animation
from clover_show.config import ShowConfig, config_spec
from clover_show.failsafe_logic import distance3d, evaluate_watchdog
from clover_show.protocol import (
    StreamDecoder,
    create_action_message,
    create_request,
    create_response,
    decode_datagram,
    discovery_endpoint,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
WIFI_MANAGER_PATH = REPOSITORY_ROOT / "system" / "clover-wifi-manager.py"
WIFI_SPEC = importlib.util.spec_from_file_location("clover_wifi_manager", WIFI_MANAGER_PATH)
assert WIFI_SPEC and WIFI_SPEC.loader
wifi_manager = importlib.util.module_from_spec(WIFI_SPEC)
WIFI_SPEC.loader.exec_module(wifi_manager)


class ConfigTests(unittest.TestCase):
    def test_copter_id_tracks_hostname_unless_overridden(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = ShowConfig(Path(temporary) / "client.ini")
            with patch("clover_show.config.socket.gethostname", return_value="clover-test"):
                self.assertEqual(config.client_id(), "clover-test")
                config.set("", "id", "custom-drone")
                self.assertEqual(config.client_id(), "custom-drone")

    def test_bom_quoted_values_section_comments_and_lists(self):
        data = ShowConfig.parse(
            b'\xef\xbb\xbfid = "Drone #2; east" ; trailing comment\n'
            b'[ANIMATION] # settings\nratio = "1", 2, 3,\n[[OUTPUT]] # phases\nland = "False"\n'
        )
        self.assertEqual(data[""]["id"], "Drone #2; east")
        self.assertEqual(data["ANIMATION"]["ratio"], [1.0, 2.0, 3.0])
        self.assertFalse(data["ANIMATION"]["OUTPUT"]["land"])

    def test_server_configobj_payload_roundtrips_and_preserves_nested_defaults(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "client.ini"
            config = ShowConfig(path)
            config.merge({"id": {"__value__": "drone #2"}, "ANIMATION": {
                "ratio": {"__value__": [2, 3, 4]}, "OUTPUT": {
                    "route": {"__value__": False}, "land": {"__value__": False, "unchanged": True},
                },
            }}, write=True)
            written = ShowConfig(path)
            response = written.full_dict()
            self.assertEqual(response["id"], {"__value__": "drone #2"})
            self.assertEqual(response["ANIMATION"]["ratio"]["__value__"], [2.0, 3.0, 4.0])
            self.assertFalse(written.animation_output_route)
            self.assertTrue(written.animation_output_land)
            self.assertTrue(config_spec()["ANIMATION"]["OUTPUT"]["route"].startswith("boolean("))
            config.merge(response, replace=True)
            self.assertEqual(config.full_dict(), response)

    def test_invalid_config_changes_leave_disk_and_memory_intact(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "client.ini"
            path.write_bytes(b"[SERVER]\nport = 25000\n")
            config = ShowConfig(path)
            for update in ({"SERVER": {"port": 65536}}, {"ANIMATION": {"ratio": [1, 2]}},
                           {"TELEMETRY": {"frequency": "nan"}}, {"id": "bad\nvalue"}):
                with self.subTest(update=update), self.assertRaises(ValueError):
                    config.merge(update, write=True)
            self.assertEqual(path.read_bytes(), b"[SERVER]\nport = 25000\n")
            self.assertEqual(config.server_port, 25000)
            self.assertEqual(config.id, "/hostname")

    def test_loads_client_ini_and_nested_output_flags(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "client.ini"
            path.write_text(
                "id = /hostname\n[SERVER]\nhost = 10.1.2.3\nport = 25100\n"
                "[ANIMATION]\nratio = 2, 3, 4\n[[OUTPUT]]\nroute = false\n",
                encoding="utf-8",
            )
            config = ShowConfig(path)
            self.assertEqual(config.server_host, "10.1.2.3")
            self.assertEqual(config.server_port, 25100)
            self.assertEqual(config.animation_ratio, [2.0, 3.0, 4.0])
            self.assertFalse(config.animation_output_route)
            self.assertTrue(config.animation_output_takeoff)

    def test_missing_config_uses_compatible_defaults(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = ShowConfig(Path(temporary) / "absent.ini")
            self.assertEqual(config.server_port, 25000)
            self.assertEqual(config.broadcast_port, 8181)
            self.assertTrue(config.broadcast_use)
            self.assertEqual(config.flight_frame_id, "map")


class ProtocolTests(unittest.TestCase):
    def test_invalid_header_shapes_and_encodings_are_handled(self):
        for header in (b"[]", b"null", b'{"content-length": 2, "content-type": "json", '
                       b'"content-encoding": "bogus", "byteorder": "little", "message-type": "message"}'):
            packet = struct.pack(">H", len(header)) + header + b"{}"
            with self.subTest(header=header):
                self.assertIsNone(decode_datagram(packet))
                with self.assertRaises(ValueError):
                    StreamDecoder().feed(packet)

    def test_action_frame_round_trip_and_exact_header_contract(self):
        packet = create_action_message("server_ip", kwargs={"host": "10.0.0.5", "port": "25000", "id": "show"})
        decoded = decode_datagram(packet)
        self.assertIsNotNone(decoded)
        header, content = decoded
        self.assertEqual(header["message-type"], "message")
        self.assertEqual(header["action"], "server_ip")
        self.assertEqual(header["content-type"], "json")
        self.assertEqual(content["kwargs"]["host"], "10.0.0.5")

    def test_discovery_rejects_non_server_ip_and_extracts_server(self):
        self.assertEqual(
            discovery_endpoint(create_action_message("server_ip", kwargs={"host": "192.168.1.3", "port": "25000"})),
            ("192.168.1.3", 25000),
        )
        self.assertIsNone(discovery_endpoint(create_action_message("telemetry", kwargs={})))

    def test_tcp_decoder_handles_fragmented_and_concatenated_messages(self):
        first = create_response("time", 4, 123.5)
        second = create_action_message("pause")
        decoder = StreamDecoder()
        self.assertEqual(decoder.feed(first[:7]), [])
        parsed = decoder.feed(first[7:] + second)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0][1]["value"], 123.5)
        self.assertEqual(parsed[1][0]["action"], "pause")

    def test_request_frame_serialization(self):
        request = create_request("telemetry", 12, kwargs={"detail": True})
        header, content = decode_datagram(request)
        self.assertEqual(header["message-type"], "request")
        self.assertEqual(content["requested_value"], "telemetry")
        self.assertEqual(content["request_id"], 12)
        self.assertTrue(content["kwargs"]["detail"])


class AnimationTests(unittest.TestCase):
    def test_motion_phases_use_csv_before_scaling_and_static_frames_are_unique(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "animation.csv"
            config = ShowConfig(path.with_suffix(".ini"))
            config.set("ANIMATION", "ratio", [0.001, 1.0, 1.0])
            path.write_text("demo\n0,0,0,0,0,0,0,0\n1,1,0,0,0,0,0,0\n", encoding="utf-8")
            animation = Animation(path, config)
            self.assertEqual(animation.takeoff_index, 0)
            path.write_text("demo\n0,0,0,0,0,0,0,0\n1,0,0,0,0,0,0,0\n", encoding="utf-8")
            animation.load()
            self.assertEqual([frame.number for frame in animation.output_frames], [0, 1])
            self.assertTrue(all(frame.action == "stand" for frame in animation.output_frames))

    def test_invalid_geometry_and_delay_are_rejected_but_nan_yaw_is_supported(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "animation.csv"
            config = ShowConfig(path.with_suffix(".ini"))
            for row, valid in (("0,1,2,3,nan,0,0,0", True), ("0,nan,2,3,0,0,0,0", False),
                               ("delay,inf\n0,1,2,3,0,0,0,0", False)):
                path.write_text(f"demo\n{row}\n", encoding="utf-8")
                self.assertEqual(Animation(path, config).state == "OK", valid)

    def test_csv_frames_delay_records_and_transform(self):
        with tempfile.TemporaryDirectory() as temporary:
            config_path = Path(temporary) / "client.ini"
            config_path.write_text(
                "[ANIMATION]\nratio = 2, 1, 1\nprivate_offset = 1, 0, 0\n"
                "common_offset = 0, 0, 0\nyaw = animation\nframe_delay = 0.25\n",
                encoding="utf-8",
            )
            config = ShowConfig(config_path)
            animation_path = Path(temporary) / "animation.csv"
            animation_path.write_text(
                "demo_show\n0,0,0,0,0,0,0,0\n1,1,0,0,0.5,255,20,30\n0,0.5\n"
                "2,2,0,0.5,1.0,1,2,3\n",
                encoding="utf-8",
            )
            animation = Animation(animation_path, config)
            self.assertEqual(animation.state, "OK")
            self.assertEqual(animation.id, "demo_show")
            self.assertEqual(len(animation.original_frames), 3)
            self.assertEqual(animation.original_frames[2].delay, 0.5)
            self.assertEqual(animation.transformed_frames[1].x, 3.0)
            self.assertEqual(animation.transformed_frames[2].z, 0.5)
            self.assertGreaterEqual(animation.start_time, 0.0)

    def test_animation_reports_bad_csv(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bad.csv"
            path.write_text("id\nwrong,columns\n", encoding="utf-8")
            animation = Animation(path, ShowConfig(Path(temporary) / "client.ini"))
            self.assertNotEqual(animation.state, "OK")


class FailsafeTests(unittest.TestCase):
    def test_position_delta_and_enabled_thresholds(self):
        self.assertAlmostEqual(distance3d((0, 0, 0), (1, 2, 2)), 3.0)
        decision = evaluate_watchdog(
            enabled=True, mode="OFFBOARD", armed=True, arm_age=4.0,
            visual_age=0.2, visual_timeout=1.0, position_delta=4.0,
            position_delta_max=3.0, action="emergency_land",
        )
        self.assertEqual(decision.action, "emergency_land")

    def test_zero_threshold_disables_watchdog_check(self):
        decision = evaluate_watchdog(
            enabled=True, mode="OFFBOARD", armed=True, arm_age=4.0,
            visual_age=99.0, visual_timeout=0.0, position_delta=99.0,
            position_delta_max=0.0, action="land",
        )
        self.assertIsNone(decision.action)


class WifiConfigTests(unittest.TestCase):
    def test_client_hostname_defaults_and_validates_a_single_dns_label(self):
        for value, expected in (("", "clover"), ("  ", "clover"), (" Clover-TEST ", "clover-test"),
                                ("7-drone", "7-drone"), ("a", "a"), ("a" * 63, "a" * 63)):
            with self.subTest(value=value):
                self.assertEqual(wifi_manager.client_hostname(value), expected)
        for value in ("a" * 64, "-drone", "drone-", "bad_name", "drone.local", "two names", "дрoн",
                      "localhost", "127", "0x7f000001", "name\n127.0.0.1 other"):
            with self.subTest(value=value), self.assertLogs(wifi_manager.LOG, level="WARNING"):
                self.assertEqual(wifi_manager.client_hostname(value), "clover")

    def test_hosts_mapping_preserves_other_names_and_reverts(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "hosts"
            original = "127.0.0.1 localhost\n127.0.1.1\tclover local-alias # managed\n::1 localhost\n"
            path.write_text(original, encoding="utf-8")
            wifi_manager.update_hosts(path, "clover-test")
            self.assertEqual(path.read_text(encoding="utf-8"), original.replace("clover ", "clover-test "))
            wifi_manager.update_hosts(path, "clover")
            self.assertEqual(path.read_text(encoding="utf-8"), original)
            path.write_text("127.0.0.1 localhost", encoding="utf-8")
            wifi_manager.update_hosts(path, "clover")
            self.assertEqual(path.read_text(encoding="utf-8"), "127.0.0.1 localhost\n127.0.1.1 clover\n")

    def test_client_profile_sends_hostname_in_dhcp(self):
        active = type("CommandResult", (), {"stdout": "clover-client:wlan0\n"})()
        with patch.object(wifi_manager, "profile_exists", return_value=True), \
                patch.object(wifi_manager, "configure_broadcast_route"), \
                patch.object(wifi_manager, "run", return_value=active) as run:
            self.assertTrue(wifi_manager.start_client("wlan0", "router", "abcdefgh", "clover-test"))
        profile, *_ = [call.args[0] for call in run.call_args_list]
        for family in ("ipv4", "ipv6"):
            key = f"{family}.dhcp-hostname"
            self.assertEqual(profile[profile.index(key) + 1], "clover-test")
            key = f"{family}.dhcp-send-hostname"
            self.assertEqual(profile[profile.index(key) + 1], "yes")

    def test_optional_ap_psk_parsing_and_default(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "wifi.ini"
            path.write_text("[wifi]\nssid=network\npsk=secretpass\nap_psk=custompass\n", encoding="utf-8")
            self.assertEqual(wifi_manager.read_wifi_config(path), ("network", "secretpass", "custompass"))
            path.write_text("[wifi]\nssid=\npsk=\n", encoding="utf-8")
            self.assertEqual(wifi_manager.read_wifi_config(path), ("", "", "cloverwifi"))

    def test_missing_profile_requires_ssid_at_creation(self):
        with patch.object(wifi_manager, "profile_exists", return_value=False), \
                patch.object(wifi_manager, "run") as run:
            wifi_manager.ensure_ap_profile("wlan0", "ap")
        add, modify = [call.args[0] for call in run.call_args_list]
        self.assertIn("add", add)
        self.assertEqual(add[add.index("ssid") + 1], "clover-ap")
        self.assertIn("shared", modify)
        self.assertIn("192.168.11.1/24", modify)

    def test_empty_client_and_fallback_configuration(self):
        for ini, client_ok, expected in (
            ("", False, None),
            ("[wifi]\nssid=router\npsk=abcdefgh\n", True, "clover"),
            ("[wifi]\nssid=router\npsk=abcdefgh\nclient_hostname=Clover-Test\n", True, "clover-test"),
            ("[wifi]\nssid=router\npsk=abcdefgh\nclient_hostname=bad_name\n", True, "clover"),
            ("[wifi]\nssid=router\npsk=abcdefgh\nclient_hostname=clover-test\n", False, "clover-test"),
            ("[wifi]\nssid=router\nclient_hostname=clover-test\n", False, None),
            ("[wifi]\nclient_hostname=clover-test\n", False, None),
        ):
            with self.subTest(ini=ini, client_ok=client_ok), tempfile.TemporaryDirectory() as temporary:
                boot = Path(temporary) / "wifi.ini"
                boot.write_text(ini, encoding="utf-8")
                with patch.object(wifi_manager, "wifi_interface", return_value="wlan0"), \
                        patch.object(wifi_manager, "run") as run, \
                        patch.object(wifi_manager, "start_client", return_value=client_ok) as client, \
                        patch.object(wifi_manager, "apply_client_hostname") as apply_hostname, \
                        patch.object(wifi_manager, "start_ap") as ap:
                    result = wifi_manager.main(["--boot-config", str(boot),
                                                "--config", str(boot)])
                self.assertEqual(result, 0)
                self.assertEqual(run.call_args_list[0].args[0], ["rfkill", "unblock", "wifi"])
                if expected is not None:
                    client.assert_called_once_with("wlan0", "router", "abcdefgh", expected)
                else:
                    client.assert_not_called()
                if client_ok:
                    apply_hostname.assert_called_once_with(expected)
                    ap.assert_not_called()
                else:
                    apply_hostname.assert_not_called()
                    ap.assert_called_once_with("wlan0", "cloverwifi")

    def test_ap_profile_uses_configured_password(self):
        calls = []
        with patch.object(wifi_manager, "profile_exists", return_value=True), \
                patch.object(wifi_manager, "run", side_effect=lambda command, **_kwargs: calls.append(command)):
            wifi_manager.ensure_ap_profile("wlan0", "AB12", "custompass")
        modification = next(command for command in calls if "wifi-sec.psk" in command)
        self.assertEqual(modification[modification.index("wifi-sec.psk") + 1], "custompass")
        with self.assertRaises(ValueError):
            wifi_manager.ensure_ap_profile("wlan0", "AB12", "short")


if __name__ == "__main__":
    unittest.main()
