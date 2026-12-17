"""Replay ST results through the RC3 driver without starting ROS or touching I²C."""

import ctypes as ct
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from clover_peripherals import vl53l1x_node as driver


class RangeChannelTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(driver.rclpy, "ok", return_value=True))
        self.clock = self.enterContext(patch.object(driver, "time"))
        self.clock.monotonic.return_value = 10.0
        self.api = Mock()
        self.configure()

    def configure(self, diagnostics=False, *, near_takeoff=False):
        self.publishers = {}
        self.count = 0

        def publisher(_type, topic, _qos):
            self.publishers[topic] = Mock()
            return self.publishers[topic]

        def declare(name, default):
            if name == "publish_diagnostics":
                self.assertIs(default, False)
                return SimpleNamespace(value=diagnostics)
            if name == "near_takeoff":
                self.assertIs(default, False)
                return SimpleNamespace(value=near_takeoff)
            return SimpleNamespace(value=False if name == "hardware_enabled" else default)

        # Exercise the actual defaults and minimum-distance policy. Only the ROS
        # boundary is stubbed. The physical worker never starts.
        with (
            patch.object(driver.Node, "__init__", return_value=None),
            patch.object(driver.Node, "declare_parameter", side_effect=declare),
            patch.object(driver.Node, "create_publisher", side_effect=publisher),
            patch.object(driver.Node, "create_guard_condition"),
            patch.object(driver.Node, "get_logger"),
        ):
            self.node = driver.VL53L1XNode()
        self.enterContext(patch.object(self.node, "get_clock"))
        self.node._sensor = Mock()
        self.flight = self.publishers["/rangefinder/range"].publish
        self.ground = self.publishers["/rangefinder/range/ground"].publish
        if diagnostics:
            self.trace = self.publishers["/rangefinder/range/diagnostics"].publish
        if near_takeoff:
            self.assertIn("/rangefinder/range/ekf", self.publishers)
            self.ekf = self.publishers["/rangefinder/range/ekf"].publish

    def read(self, mm, status=0, *, count=None, edge=True, signal=65536):
        if mm is not None:
            if edge:
                self.api.read.return_value = None
                self.assertIsNone(self.node._read_measurement(self.api))
            if count is None:
                count = 128 if self.count == 255 else self.count + 1
            self.count = count
        self.api.read.return_value = (
            None if mm is None else driver._RangingMeasurement(
                stream_count=count, distance_mm=mm, range_status=status, signal_mcps=signal)
        )
        sample = self.node._read_measurement(self.api)
        if sample is not None:
            stamp = driver.Range().header.stamp
            stamp.sec = int(self.clock.monotonic())
            self.node.get_clock().now().to_msg.return_value = stamp
            self.node._queue_sample(self.clock.monotonic(), *sample)

    def publish(self):
        self.node._publish_sample()
        self.node._publish_sample()  # A second wakeup must not replay a sample.

    def reports(self):
        return [json.loads(c.args[0].data) for c in self.trace.call_args_list]

    def test_explicit_near_takeoff_reports_unmodified_below_minimum_range(self):
        self.configure(near_takeoff=True)
        self.read(10, count=1)
        self.publish()
        self.flight.assert_not_called()
        for pub, lower, upper in ((self.ground, 0., .05), (self.ekf, .05, 4.)):
            pub.assert_called_once()
            message = pub.call_args.args[0]
            self.assertAlmostEqual(message.range, .01)
            self.assertAlmostEqual(message.min_range, lower)
            self.assertAlmostEqual(message.max_range, upper)
            self.assertEqual(message.header.stamp, self.ground.call_args.args[0].header.stamp)
            self.assertEqual(message.header.frame_id, "rangefinder")
            self.assertEqual(message.radiation_type, driver.Range.INFRARED)
        self.assertLess(self.ekf.call_args.args[0].range, self.ekf.call_args.args[0].min_range)

    def test_experimental_transport_separates_status_and_channel_at_five_cm(self):
        self.configure(near_takeoff=True)
        for mm, status, expected in (
            (0, 0, ()), (-1, 0, ()), (1, 0, ("ground", "ekf")),
            (49, 0, ("ground", "ekf")), (49, 3, ("ground",)),
            (10, 2, ()), (10, 6, ()), (10, 7, ()), (10, 11, ()),
            (50, 0, ("flight", "ekf")), (50, 3, ()), (120, 6, ("flight", "ekf")),
            (120, 7, ()), (120, 11, ("flight", "ekf")),
            (4000, 0, ("flight", "ekf")), (4001, 0, ()),
        ):
            with self.subTest(mm=mm, status=status):
                self.read(mm, status, count=1)
                self.publish()
                for name in ("flight", "ground", "ekf"):
                    pub = getattr(self, name)
                    self.assertEqual(pub.call_count, int(name in expected), name)
                    if pub.called:
                        message = pub.call_args.args[0]
                        self.assertAlmostEqual(message.range, mm / 1000)
                        self.assertAlmostEqual(message.min_range, .05 if name == "ekf" else 0.)
                        self.assertAlmostEqual(message.max_range, .05 if name == "ground" else 4.)
                    pub.reset_mock()

    def test_near_takeoff_uses_confirmed_st_sample_even_without_trace(self):
        for diagnostic in (False, True):
            self.configure(diagnostic, near_takeoff=True)
            for i, (status, signal, edge) in enumerate((
                (0, 65536, False), (0, 65536, True), (0, 65536, True),
                (3, 65536, True), (0, 65536, False), (0, 0, True),
                (0, int(.4 * 65536) - 1, True), (0, int(.4 * 65536), True),
            )):
                self.clock.monotonic.return_value = 10. + i
                self.read(10, status, count=1, edge=edge, signal=signal)
                self.publish()
            self.assertEqual([c.args[0].header.stamp.sec for c in self.ekf.call_args_list], [11, 12, 17])
            self.assertEqual(self.ground.call_count, 6)
            self.flight.assert_not_called()

    def test_near_takeoff_never_replays_superseded_delayed_or_failed_sample(self):
        self.configure(near_takeoff=True)
        self.read(10)
        self.read(10, 3)
        self.publish()
        self.read(None)
        self.clock.monotonic.return_value += .115
        self.read(10, edge=False)
        self.publish()
        self.read(10)
        self.clock.monotonic.return_value += .115
        self.publish()
        wrapper = self.node._sensor
        wrapper.get_distance.return_value = 10
        wrapper.get_status.return_value = 0
        wrapper.get_range_status.return_value = 0
        self.node._queue_sample(self.clock.monotonic(), *self.node._read_measurement(None))
        self.publish()
        wrapper.get_distance.return_value = 120
        self.node._queue_sample(self.clock.monotonic(), *self.node._read_measurement(None))
        self.publish()
        self.read(120, signal=1)
        self.publish()
        self.assertEqual(self.flight.call_count, 2)
        self.assertEqual(self.ground.call_count, 2)
        self.ekf.assert_not_called()
        self.api.read.side_effect = OSError("no result")
        with self.assertRaises(OSError):
            self.node._read_measurement(self.api)
        self.node._close_sensor()
        self.node._sensor = Mock()
        self.api.read.side_effect = None
        self.read(10, edge=False)
        self.publish()
        self.ekf.assert_not_called()
        self.read(10)
        self.publish()
        self.ekf.assert_called_once()

    def test_expired_after_standard_publish_cannot_enter_ekf(self):
        self.configure(near_takeoff=True)

        def delayed(_):
            self.clock.monotonic.return_value += .115

        self.ground.side_effect = delayed
        self.read(10)
        self.publish()
        self.ekf.assert_not_called()
        self.flight.side_effect = delayed
        self.read(120)
        self.publish()
        self.ekf.assert_not_called()

    def test_trace_is_opt_in_and_uses_the_same_native_result(self):
        self.assertEqual(set(self.publishers), {"/rangefinder/range", "/rangefinder/range/ground"})
        self.configure(True)
        library = Mock()
        api = driver._STApi(library)
        library.VL53L1_ClearInterruptAndStartMeasurement.return_value = 0

        def ready(_device, result):
            ct.cast(result, ct.POINTER(ct.c_uint8)).contents.value = 1
            return 0

        def read(_device, result):
            raw = ct.cast(result, ct.POINTER(driver._RangingMeasurement)).contents
            raw.range_status, raw.distance_mm, raw.stream_count = 3, 10, 255
            raw.signal_mcps, raw.quality, raw.sigma_mm, raw.ambient_mcps = 16384, 37, 98304, 32768
            return 0

        library.VL53L1_GetMeasurementDataReady.side_effect = ready
        library.VL53L1_GetRangingMeasurementData.side_effect = read
        stamp = driver.Range().header.stamp
        stamp.sec, stamp.nanosec = 42, 17
        self.node.get_clock().now().to_msg.return_value = stamp
        api.GetMeasurementDataReady.side_effect = lambda *_: 0
        self.assertIsNone(self.node._read_measurement(api))
        api.GetMeasurementDataReady.reset_mock()
        api.GetMeasurementDataReady.side_effect = ready
        self.node._queue_sample(10., *self.node._read_measurement(api))
        self.trace.assert_not_called()
        self.publish()
        for operation in (api.GetMeasurementDataReady, api.GetRangingMeasurementData,
                          api.ClearInterruptAndStartMeasurement):
            operation.assert_called_once()
        self.flight.assert_not_called()
        self.ground.assert_called_once()
        self.assertEqual(self.ground.call_args.args[0].header.stamp, stamp)
        self.assertEqual(self.reports(), [dict(
            stamp_ns=42000000017, sequence=1, source="st", channel="ground",
            reason="near_clipped", range_status=3, distance_mm=10,
            stream_count=255, not_ready_polls=1, ready_edge=True, low_age_ms=0., quality=37, signal_mcps=.25,
            low_signal=True, ambient_mcps=.5, sigma_mm=1.5)])

    def test_rejection_does_not_evict_or_duplicate_a_pending_range(self):
        self.configure(True)
        self.read(80)
        self.read(10, 2)
        self.publish()
        self.node._publish_rejected()
        self.node._publish_rejected()
        self.read(80, 7)
        self.node._publish_rejected()
        self.read(4001)
        self.node._publish_rejected()
        self.assertEqual([(r["channel"], r["reason"]) for r in self.reports()], [
            ("primary", "accepted"), ("suppressed", "signal_failure"),
            ("suppressed", "wrap_failure"), ("suppressed", "outside_limits")])
        self.flight.assert_called_once()
        self.ground.assert_not_called()

    def test_constant_stream_count_and_identical_values_with_ready_edges(self):
        self.configure(True)
        for count in (1, 1, 1, 255, 128, 128, 130):
            self.read(120, count=count)
            self.publish()
        self.assertEqual(self.flight.call_count, 7)
        self.assertTrue(all(r["ready_edge"] for r in self.reports()))
        self.assertEqual([r["stream_count"] for r in self.reports()], [1, 1, 1, 255, 128, 128, 130])
        self.ground.assert_not_called()

    def test_stuck_high_even_with_changing_count_status_or_value(self):
        for diagnostic in (False, True):
            self.configure(diagnostic)
            for i, (count, mm, status, edge) in enumerate((
                (1, 120, 0, False), (1, 120, 0, True), (2, 120, 0, False),
                (1, 10, 3, False), (2, 10, 0, False), (1, 10, 0, True),
                (1, 80, 7, True), (1, 120, 0, False), (1, 120, 0, True),
            )):
                self.clock.monotonic.return_value = 10. + i
                self.read(mm, status, count=count, edge=edge)
                self.publish()
                if diagnostic:
                    self.node._publish_rejected()
            self.assertEqual([c.args[0].header.stamp.sec for c in self.flight.call_args_list], [11, 18])
            self.assertEqual([c.args[0].header.stamp.sec for c in self.ground.call_args_list], [15])
            if diagnostic:
                self.assertEqual([r["sequence"] for r in self.reports()
                                  if r["reason"] == "unconfirmed_ready_edge"], [1, 3, 4, 5, 8])

    def test_clear_of_rejected_data_and_reopen_require_new_edge(self):
        self.configure(True)
        self.read(None)
        self.read(None)
        self.read(120, 2, edge=False)
        self.node._publish_rejected()
        self.assertEqual(self.reports()[-1]["not_ready_polls"], 2)
        self.read(120, edge=False)
        self.publish()
        self.read(None)
        self.node._close_sensor()
        self.node._sensor = Mock()
        self.read(120, edge=False)
        self.publish()
        self.flight.assert_not_called()
        self.read(120)
        self.publish()
        self.flight.assert_called_once()

    def test_poll_delayed_between_two_quick_reads_or_before_publish(self):
        self.configure(True)
        self.read(None)
        self.clock.monotonic.return_value += 1.
        self.read(120, edge=False)
        self.publish()
        self.node._publish_rejected()
        self.assertEqual(self.reports()[-1]["reason"], "stale_ready_edge")
        self.read(None)
        self.clock.monotonic.return_value += .080
        self.read(120, edge=False)
        self.clock.monotonic.return_value += .040
        self.publish()
        self.flight.assert_not_called()
        self.read(120)
        self.publish()
        self.flight.assert_called_once()

    def test_slow_read_consumes_edge_and_stuck_high_never_refreshes(self):
        sensor = self.node._sensor
        sample = driver._RangingMeasurement(stream_count=1, distance_mm=120, range_status=0)
        polls = iter([None] + [sample] * 20 + [None] * 7)
        calls = 0

        def read(_device):
            nonlocal calls
            self.clock.monotonic.return_value += 1.0 if calls == 1 else .1
            calls += 1
            return next(polls)

        self.api.read.side_effect = read
        self.node._stop.wait = Mock()
        self.node._log_error = Mock()
        with patch.object(self.node, "_open_sensor", side_effect=lambda *_: self.node._stop.set()) as reopen:
            self.node._read_loop(None, self.api)
        self.assertEqual(calls, 28)
        reopen.assert_called_once()
        sensor.close.assert_called_once()
        self.assertIn("did not become ready", self.node._log_error.call_args.args[0])
        self.node._sample_ready.trigger.assert_not_called()
        self.assertIsNone(self.node._pending_sample)

    def test_no_fresh_trace_for_interrupted_superseded_or_expired_results(self):
        self.configure(True)
        self.read(None)
        self.read(90)
        self.read(10, 3)
        self.publish()
        self.read(80)
        self.read(10, 2)
        self.clock.monotonic.return_value += .115
        self.publish()
        self.node._publish_rejected()
        self.assertEqual([r["sequence"] for r in self.reports()], [2])
        self.flight.assert_not_called()
        self.ground.assert_called_once()

    def test_wrapper_metadata_unavailable_and_failed_read_does_not_replay(self):
        self.configure(True)
        wrapper = self.node._sensor
        wrapper.get_distance.return_value = 10
        wrapper.get_status.return_value = 0
        wrapper.get_range_status.return_value = 3
        self.node.get_clock().now().to_msg.return_value = driver.Range().header.stamp
        self.node._queue_sample(10., *self.node._read_measurement(None))
        self.publish()
        wrapper.get_distance.assert_called_once()
        wrapper.get_range_status.assert_called_once()
        wrapper.get_status.return_value = -1
        with self.assertRaises(OSError):
            self.node._read_measurement(None)
        self.publish()
        record, = self.reports()
        self.assertEqual((record["source"], record["range_status"]), ("wrapper", 3))
        for key in ("quality", "signal_mcps", "stream_count", "low_signal"):
            self.assertIsNone(record[key])

    def test_st_status_and_distance_select_at_most_one_channel(self):
        for mm, ground, flight in (
            (-1, (), ()), (0, (), ()), (30, (0, 3), ()), (49, (0, 3), ()),
            (50, (), (0, 6, 11)), (80, (), (0, 6, 11)), (4000, (), (0, 6, 11)),
            (4001, (), ()),
        ):
            for status in (0, 1, 2, 3, 4, 6, 7, 11, 255):
                with self.subTest(mm=mm, status=status):
                    self.flight.reset_mock()
                    self.ground.reset_mock()
                    self.read(mm, status)
                    self.publish()
                    for publisher, allowed in ((self.flight, flight), (self.ground, ground)):
                        self.assertEqual(publisher.call_count, int(status in allowed))
                        if publisher.called:
                            message = publisher.call_args.args[0]
                            self.assertAlmostEqual(message.range, mm / 1000)
                            self.assertAlmostEqual(message.max_range, 4.0 if publisher is self.flight else 0.05)

    def test_near_floor_start_loss_and_recovery_only_publish_new_measurements(self):
        for second, (mm, status) in enumerate((
            (30, 0), (30, 3), (None, 0), (80, 0), (80, 0), (None, 0),
            (80, 7), (30, 3), (None, 0), (80, 0),
        ), start=10):
            self.clock.monotonic.return_value = float(second)
            self.read(mm, status)
            self.publish()
        self.assertEqual([c.args[0].header.stamp.sec for c in self.flight.call_args_list], [13, 14, 19])
        self.assertEqual([c.args[0].header.stamp.sec for c in self.ground.call_args_list], [10, 11, 17])

    def test_ground_supersedes_pending_range_and_neither_channel_reuses_expired_data(self):
        self.read(80)
        self.read(30)
        self.publish()
        self.flight.assert_not_called()
        self.ground.assert_called_once()
        for mm in (30, 80):
            self.read(mm)
            self.clock.monotonic.return_value += 0.115  # Exceeds 104 ms plus the 10 ms poll interval.
            self.publish()
        self.flight.assert_not_called()
        self.ground.assert_called_once()
        self.read(90)
        self.publish()
        self.flight.assert_called_once()
        self.assertAlmostEqual(self.flight.call_args.args[0].range, 0.09)
