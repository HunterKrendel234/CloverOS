"""Use synthetic receipt times. No device, service or running executor is needed."""

from collections import deque
import math
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from geometry_msgs.msg import PoseStamped
from mavros_msgs.msg import State, TimesyncStatus
from sensor_msgs.msg import BatteryState, Image

from clover_peripherals.selfcheck import Selfcheck


def reply(received, rtt, stamp=None):
    msg = TimesyncStatus(round_trip_time_ms=float(rtt))
    ns = round((received if stamp is None else stamp) * 1e9)
    msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(ns, 10**9)
    return received, msg


class SelfcheckTests(unittest.TestCase):
    def test_battery_drops_invalid_voltage_and_expires_on_either_clock(self):
        check = SimpleNamespace(connected=True, last_seen={}, battery_voltage=None)
        msg = BatteryState()
        msg.header.stamp.sec = 10
        with patch("time.monotonic", return_value=20):
            for value in (0.0, -1.0, math.nan, math.inf):
                with self.subTest(value=value):
                    msg.voltage = 12.0
                    Selfcheck._battery(check, msg)
                    msg.voltage = value
                    Selfcheck._battery(check, msg)
                    self.assertIsNone(check.battery_voltage)
                    ok, detail = Selfcheck.stream_status(check, "battery", 20, 10_000_000_000)
                    self.assertFalse(ok)
                    self.assertIn("invalid voltage", detail)
                    self.assertIn("/mavros/battery", detail)
                    self.assertIn("age", detail)
            for value, expected in ((10.0, False), (10.5, True), (12.0, True)):
                msg.voltage = value
                Selfcheck._battery(check, msg)
                ok, detail = Selfcheck.stream_status(check, "battery", 20, 10_000_000_000)
                self.assertEqual(ok, expected, detail)
        self.assertTrue(Selfcheck.stream_status(check, "battery", 22.01, 12_010_000_000)[0])
        for now, stamp_now in ((23, 10), (20, 13), (20, 9)):
            ok, detail = Selfcheck.stream_status(check, "battery", now, stamp_now * 10**9)
            self.assertFalse(ok, detail)
            self.assertIn("stale", detail)

    def test_battery_cache_does_not_cross_a_disconnect(self):
        check = SimpleNamespace(connected=True, last_seen={}, received=set(), rtt_samples=deque(),
                                params={}, param_future=None, battery_voltage=None)
        msg = BatteryState(voltage=12.0)
        msg.header.stamp.sec = 10
        with patch("time.monotonic", return_value=20):
            Selfcheck._battery(check, msg)
            self.assertEqual(check.battery_voltage, 12.0)
            Selfcheck._state(check, State(connected=False))
            self.assertIsNone(check.battery_voltage)
            Selfcheck._battery(check, msg)
            Selfcheck._state(check, State(connected=True))
            self.assertFalse(Selfcheck.stream_status(check, "battery", 20, 10_000_000_000)[0])
            Selfcheck._battery(check, msg)
            self.assertTrue(Selfcheck.stream_status(check, "battery", 20, 10_000_000_000)[0])

    def test_timesync_requires_distinct_recent_responses(self):
        for stamps, expected in (((970, 980, 990), True), ((970, 970, 970), False),
                                 ((970, 990, 980), False), ((1, 2, 3), False),
                                 ((0, 0, 0), False), ((1100, 1110, 1120), False)):
            with self.subTest(stamps=stamps):
                check = SimpleNamespace(connected=True, rtt_samples=deque())
                for i, stamp in enumerate(stamps):
                    received, msg = reply(9.7 + 0.1 * i, 2, stamp / 100)
                    with patch("time.monotonic", return_value=received):
                        Selfcheck._timesync(check, msg)
                ok, detail = Selfcheck.timesync_status(check, 10, 10_000_000_000)
                self.assertEqual(ok, expected, detail)

    def test_timesync_drops_disconnected_series_and_recovers_after_clock_reset(self):
        check = SimpleNamespace(connected=False, rtt_samples=deque())
        Selfcheck._timesync(check, reply(10, 2)[1])
        self.assertFalse(check.rtt_samples)
        check.rtt_samples.extend(reply(t, 2, t + 90) for t in (9.5, 9.6, 9.7))
        check.rtt_samples.extend(reply(t, 2) for t in (9.8, 9.9))
        self.assertFalse(Selfcheck.timesync_status(check, 10, 10_000_000_000)[0])
        check.rtt_samples.extend(reply(t, 2) for t in (10, 10.1))
        self.assertTrue(Selfcheck.timesync_status(check, 10.1, 10_100_000_000)[0])

    def test_camera_requires_complete_rows_after_a_valid_frame(self):
        check = SimpleNamespace(last_seen={}, received=set())
        for step, length, expected in ((8, 16, True), (0, 0, False), (6, 11, False),
                                       (5, 10, False), (6, 12, True)):
            with self.subTest(step=step, length=length):
                msg = Image(width=2, height=2, encoding="bgr8", step=step, data=bytes(length))
                msg.header.stamp.sec = 10
                with patch("time.monotonic", return_value=10):
                    Selfcheck._camera(check, msg)
                ok, detail = Selfcheck.stream_status(check, "camera", 10, 10_000_000_000)
                self.assertEqual(ok, expected, detail)
                self.assertEqual("camera" in check.received, expected)

    def test_outgoing_flow_needs_a_recent_series_not_one_quality_peak(self):
        check = Mock(params={"SYS_MC_EST_GROUP": 1, "LPE_FLW_QMIN": 10}, flow_samples=[])
        check.count_publishers.return_value = 0
        self.assertIsNone(Selfcheck.flow_status(check, 10, 10_000_000_000))
        check.count_publishers.return_value = 1
        for quality, expected in (([40] * 6, True), ([40, 10, 5, 40, 50], True),
                                  ([1, 1, 1, 255, 1], False), ([10], False), ([], False)):
            check.flow_samples = []
            for i, value in enumerate(quality):
                ns = 1_000_000_000 - (len(quality) - i) * 33_333_000
                msg = SimpleNamespace(
                    header=SimpleNamespace(stamp=SimpleNamespace(sec=9, nanosec=ns)),
                    quality=value, integration_time_us=33333, integrated_x=0.0, integrated_y=0.0,
                    integrated_xgyro=0.0, integrated_ygyro=0.0, integrated_zgyro=0.0,
                )
                check.flow_samples.append((9 + ns / 1e9, msg))
            ok, detail = Selfcheck.flow_status(check, 10, 10_000_000_000)
            self.assertEqual(ok, expected)
            self.assertIn("/mavros/px4flow/raw/send", detail)
            self.assertIn("age", detail)
            if expected:
                self.assertFalse(Selfcheck.flow_status(check, 11, 11_000_000_000)[0])
                self.assertFalse(Selfcheck.flow_status(check, 10, 11_000_000_000)[0])
                check.flow_samples[0][1].header.stamp.sec = 1
                self.assertFalse(Selfcheck.flow_status(check, 10, 10_000_000_000)[0])
                check.flow_samples[0][1].header.stamp.sec = 9
                msg.integrated_xgyro = math.nan
                self.assertFalse(Selfcheck.flow_status(check, 10, 10_000_000_000)[0])

    def test_timesync_window(self):
        for values, expected in (
            ([2, 3, 1, 4], True),
            ([2, 35, 1, 4], True),
            ([2, 20, 1, 30, 2, 10], False),
            ([2, math.nan, 3, math.nan, 4, math.nan], False),
            ([math.nan, math.inf, -1], False),
        ):
            with self.subTest(values=values):
                check = SimpleNamespace(rtt_samples=[
                    reply(10 - (len(values) - i) / 10, value) for i, value in enumerate(values)])
                ok, detail = Selfcheck.timesync_status(check, 10, 10_000_000_000)
                self.assertEqual(ok, expected)
                self.assertIn("/mavros/timesync_status", detail)
                self.assertIn("age", detail)

    def test_pause_must_not_look_like_a_live_burst(self):
        check = SimpleNamespace(rtt_samples=[reply(8.5, 1), reply(8.6, 2), reply(8.7, 3)])
        self.assertFalse(Selfcheck.timesync_status(check, 10, 10_000_000_000)[0])
        check.rtt_samples.append(reply(10, 2))
        self.assertFalse(Selfcheck.timesync_status(check, 10, 10_000_000_000)[0])
        check.rtt_samples.extend([reply(10.1, 2), reply(10.2, 1)])
        self.assertTrue(Selfcheck.timesync_status(check, 10.2, 10_200_000_000)[0])

    def test_expired_last_good_reply(self):
        check = SimpleNamespace(rtt_samples=[reply(9.0, 1), reply(9.1, 2), reply(9.2, 1), reply(9.3, 2),
                                             reply(9.5, 65), reply(9.7, math.nan), reply(9.9, 60)])
        self.assertFalse(Selfcheck.timesync_status(check, 10, 10_000_000_000)[0])

    def test_streams_need_valid_samples_and_both_clocks(self):
        now_ns = 10_000_000_000
        check = SimpleNamespace(last_seen={}, received=set(), connected=True, camera_size=(320, 240))
        for key in ("mavros", "pose", "camera"):
            self.assertFalse(Selfcheck.stream_status(check, key, 10, now_ns)[0])
            check.received.add(key)
            for receipt, stamp, expected in ((9.9, now_ns, True), (7.0, now_ns, False),
                                             (10, now_ns // 2, False), (10, 0, False),
                                             (10, now_ns + 100_000_000, False)):
                check.last_seen[key] = (receipt, stamp)
                ok, detail = Selfcheck.stream_status(check, key, 10, now_ns)
                self.assertEqual(ok, expected)
                self.assertIn("age", detail)
            check.last_seen[key] = (9.9, now_ns)
        check.connected = False
        check.received.remove("pose")
        check.camera_size = (0, 0)
        for key in ("mavros", "pose", "camera"):
            self.assertFalse(Selfcheck.stream_status(check, key, 10, now_ns)[0])

    def test_delayed_vision_and_force_init_do_not_prove_a_live_pair(self):
        local, vision = PoseStamped(), PoseStamped()
        local.header.frame_id = vision.header.frame_id = "map"
        local.header.stamp.sec = vision.header.stamp.sec = 10
        local.pose.position.z = 1.3
        check = Mock(local_pose=(10, local), vision_pose=(10, vision))
        check.get_clock().now().nanoseconds = 10_000_000_000
        check.vision_enabled.return_value = False
        self.assertIsNone(Selfcheck.vision_z_status(check, 10))
        check.vision_enabled.return_value = True
        vision.pose.position.z = 1.31
        self.assertTrue(Selfcheck.vision_z_status(check, 10)[0])
        vision.header.stamp.sec = 3
        self.assertIsNone(Selfcheck.vision_z_status(check, 10))

    def test_range_pause_invalid_values_and_clock_reversal(self):
        def sample(stamp, distance=0.4):
            return SimpleNamespace(
                header=SimpleNamespace(stamp=SimpleNamespace(sec=stamp, nanosec=0)),
                range=distance, min_range=0.0, max_range=4.0,
            )

        for readings, expected in (
            ([(9.8, sample(1)), (9.9, sample(2))], True),
            ([(8.2, sample(1)), (8.3, sample(2))], False),
            ([(8.2, sample(1)), (9.9, sample(2))], False),
            ([(9.8, sample(2)), (9.9, sample(1))], False),
            ([(9.8, sample(1)), (9.9, sample(2, math.nan))], False),
            ([(9.8, sample(1)), (9.9, sample(2, 10))], False),
            ([], False),
        ):
            with self.subTest(readings=readings):
                ok, detail = Selfcheck.range_status(SimpleNamespace(range_samples=readings), 10)
                self.assertEqual(ok, expected)
                self.assertIn("/rangefinder/range", detail)
                self.assertIn("age", detail)
        check = SimpleNamespace(range_samples=[(9.9, sample(1)), (10, sample(10))])
        self.assertFalse(Selfcheck.range_status(check, 10, 10_000_000_000)[0])
        check.range_samples[0] = (9.9, sample(9))
        check.range_samples[0][1].header.stamp.nanosec = 900_000_000
        self.assertTrue(Selfcheck.range_status(check, 10, 10_000_000_000)[0])

    def test_force_init_alone_is_not_a_continuous_vision_source(self):
        outputs = {"/mavros/vision_pose/pose"}
        graph = Mock()
        graph.count_publishers.side_effect = lambda name: int(name in outputs)
        graph.get_publishers_info_by_topic.side_effect = lambda name: (
            [SimpleNamespace(node_name="vpe_publisher")] if name in outputs else [])
        graph.get_subscriptions_info_by_topic.return_value = []
        self.assertFalse(Selfcheck.vision_enabled(graph))
        outputs.add("/vpe_publisher/pose")
        self.assertTrue(Selfcheck.vision_enabled(graph))
        outputs.clear()
        self.assertFalse(Selfcheck.vision_enabled(graph))
