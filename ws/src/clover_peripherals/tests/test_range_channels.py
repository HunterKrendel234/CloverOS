"""Replay ST results through the RC3 driver without starting ROS or touching I²C."""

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
        publishers = {}

        def publisher(_type, topic, _qos):
            publishers[topic] = Mock()
            return publishers[topic]

        def declare(name, default):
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
        self.flight = publishers["/rangefinder/range"].publish
        self.ground = publishers["/rangefinder/range/ground"].publish

    def read(self, mm, status=0):
        self.api.read.return_value = (
            None if mm is None else driver._RangingMeasurement(distance_mm=mm, range_status=status)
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
