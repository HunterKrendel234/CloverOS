"""Exercise range timing without creating a ROS node or an I²C device."""

from threading import Lock
import unittest
from unittest.mock import Mock, call, patch

from clover_peripherals import vl53l1x_node as driver


class RangeTimingTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(driver.rclpy, "ok", return_value=True))
        self.clock = self.enterContext(patch.object(driver, "time"))
        self.clock.monotonic.return_value = 10.0
        self.node = Mock()
        self.node._read_timeout = 0.612
        self.node._measurement_period_ms = 104
        self.node._stop.is_set.return_value = False

    def poll(self, readings):
        events = iter(readings)

        def read(_api):
            elapsed, sample = next(events)
            self.clock.monotonic.return_value += elapsed
            return sample

        self.node._stop.is_set.side_effect = [False] * len(readings) + [True]
        self.node._read_measurement.side_effect = read
        driver.VL53L1XNode._read_loop(self.node, None, None)

    def test_slow_driver_result_cannot_get_a_fresh_stamp(self):
        self.poll([(1.0, (1.8, 0)), (1.0, (0.01, 3)), (0.125, (0.6, 0))])
        self.node._queue_sample.assert_called_once_with(12.125, 0.6, 0)
        self.assertIn("1.000", self.node._log_error.call_args.args[0])

    def test_missed_polls_and_stationary_distance(self):
        # A constant value does not imply a frozen sensor when measurements are fresh.
        self.poll([(0.125, (0.7, 0)), (0.125, None), (0.125, (0.7, 0)), (0.625, None)])
        self.assertEqual(self.node._queue_sample.call_args_list,
                         [call(10.125, 0.7, 0), call(10.375, 0.7, 0)])
        self.assertIn("did not become ready", self.node._log_error.call_args.args[0])

    def test_pending_sample_expires_and_ground_is_separate(self):
        node = self.node
        node._sample_lock = Lock()
        node._pending_sample = None
        node._pass_statuses = {0, 6, 7, 11}
        node._min_valid_range = 0.05
        node._min_range = 0.0
        node._max_range = 4.0
        node._frame_id = "rangefinder"
        node._fov = 0.471239
        node.get_clock().now().to_msg.return_value = driver.Range().header.stamp
        for distance, status, delay in [
            (0.6, 0, 0.0), (12.0, 0, 0.0), (1.0, 7, 0.0), (0.01, 3, 0.0),
            (0.7, 0, 0.115), (0.9, 0, 0.113),
        ]:
            driver.VL53L1XNode._queue_sample(node, self.clock.monotonic(), distance, status)
            self.clock.monotonic.return_value += delay
            driver.VL53L1XNode._publish_sample(node)
            driver.VL53L1XNode._publish_sample(node)
        self.assertEqual([round(c.args[0].range, 3) for c in node._publisher.publish.call_args_list],
                         [0.6, 0.9])
        node._ground_publisher.publish.assert_called_once()
        self.assertAlmostEqual(node._ground_publisher.publish.call_args.args[0].range, 0.01)
