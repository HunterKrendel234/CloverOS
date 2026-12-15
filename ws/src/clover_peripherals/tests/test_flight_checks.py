import math
from types import SimpleNamespace
import unittest

from clover_peripherals.flight_checks import (
    board_for_vision, estimator_checks, finite_pose, flow_status, flow_suppressed,
    level_status, pose_status, velocity_status,
)


def sample(stamp_ns, duration):
    sec, ns = divmod(stamp_ns, 1_000_000_000)
    return SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(sec=sec, nanosec=ns)),
        integration_time_us=duration, integrated_x=0.01, integrated_y=0.02,
        integrated_xgyro=0.0, integrated_ygyro=0.0, integrated_zgyro=0.0, quality=100,
    )


def pose(x=0, y=0, z=0, degrees=0):
    rad = math.radians(degrees) / 2
    return SimpleNamespace(position=SimpleNamespace(x=x, y=y, z=z),
                           orientation=SimpleNamespace(x=0, y=0, z=math.sin(rad), w=math.cos(rad)))


class FlightChecks(unittest.TestCase):
    def test_outgoing_flow_pair_timing(self):
        stamps = [1_000_000_000, 1_033_307_192, 1_100_000_000]
        samples = [sample(t, d) for t, d in zip(stamps, (25_000, 33_307, 66_692))]
        self.assertTrue(flow_status(samples, stamps, suppressed=False)[0])
        samples[-1].integration_time_us = 33307
        self.assertFalse(flow_status(samples, stamps, suppressed=False)[0])

    def test_missing_frame_nan_gyro_and_vpe_suppression(self):
        samples = [sample(25_000_000, 25000), sample(75_000_000, 50000)]
        self.assertFalse(flow_status(samples, [25_000_000, 50_000_000, 75_000_000], suppressed=False)[0])
        samples[-1].integrated_xgyro = math.nan
        self.assertFalse(flow_status(samples, [], suppressed=False)[0])
        self.assertTrue(flow_status([], [], suppressed=True)[0])
        self.assertFalse(flow_status([], [], suppressed=False)[0])

    def test_require_flow_always_checks_fresh_outgoing_samples(self):
        samples = [sample(25_000_000, 25000), sample(50_000_000, 25000)]
        options = dict(require_flow=True, suppressed=True)
        self.assertFalse(flow_status([], [], **options)[0])
        self.assertFalse(flow_status(samples[:1], [], **options)[0])
        self.assertFalse(flow_status(samples, [], last_age=0.51, **options)[0])
        self.assertFalse(flow_status(samples, [190_000_000], **options)[0])
        self.assertTrue(flow_status(samples, [50_000_000], **options)[0])
        samples[1].integration_time_us = 24999
        self.assertFalse(flow_status(samples, [], **options)[0])
        samples[1].integration_time_us = 25000
        samples[0].integrated_y = math.nan
        self.assertFalse(flow_status(samples, [], **options)[0])

    def test_vpe_suppression_requires_a_matching_board_observation(self):
        vision = sample(125_000_000, 0)
        vision.pose = pose()  # A synthetic zero cannot be distinguished by coordinates alone.
        board = sample(100_000_000, 0)
        board.pose = SimpleNamespace(pose=pose(0, 0, 1))
        self.assertIsNone(board_for_vision([board], vision))
        self.assertFalse(flow_suppressed(150_000_000, vision, None))
        self.assertFalse(flow_suppressed(150_000_000, vision, board))
        observed = sample(125_000_000, 0)
        observed.pose = pose(0, 0, 1)
        board.header = observed.header
        later = sample(150_000_000, 0)
        self.assertIs(board_for_vision([later, board], observed), board)
        self.assertTrue(flow_suppressed(224_999_999, observed, board))
        self.assertFalse(flow_suppressed(225_000_000, observed, board))
        self.assertFalse(flow_suppressed(124_999_999, observed, board))
        board.pose.pose.position.x = math.inf
        self.assertIsNone(board_for_vision([board], observed))

    def test_zero_quality_and_nonfinite_quality_threshold(self):
        samples = [sample(25_000_000, 25000), sample(50_000_000, 25000)]
        for threshold in (101, math.nan, math.inf, -1):
            self.assertFalse(flow_status(samples, [], suppressed=False, min_quality=threshold)[0])
        for measurement in samples:
            measurement.quality = 0
        self.assertFalse(flow_status(samples, [], suppressed=False)[0])

    def test_lpe_gyro_compensation_is_bit_six(self):
        params = dict(SYS_MC_EST_GROUP=1, LPE_FUSION=86, SENS_FLOW_ROT=0, LPE_FLW_SCALE=1, LPE_FLW_QMIN=10)
        self.assertTrue(all(ok for _, ok, _ in estimator_checks(params, True, False)))
        params["LPE_FUSION"] &= ~64
        self.assertFalse(all(ok for _, ok, _ in estimator_checks(params, True, False)))

    def test_ekf2_independent_sources(self):
        params = dict(SYS_MC_EST_GROUP=2, EKF2_AID_MASK=24, EKF2_EV_DELAY=0)
        self.assertTrue(all(ok for _, ok, _ in estimator_checks(params, False, True)))
        self.assertFalse(all(ok for _, ok, _ in estimator_checks(params, True, True)))
        params.update(EKF2_AID_MASK=26, SENS_FLOW_ROT=0, EKF2_OF_DELAY=0, EKF2_OF_QMIN=10)
        self.assertTrue(all(ok for _, ok, _ in estimator_checks(params, True, True)))
        for mask in (-1, 26.5, math.nan, math.inf):
            self.assertFalse(all(ok for _, ok, _ in estimator_checks(
                dict(params, EKF2_AID_MASK=mask), True, True)))

    def test_invalid_or_missing_lpe_params(self):
        params = dict(SYS_MC_EST_GROUP=1, LPE_FUSION=86, SENS_FLOW_ROT=0, LPE_FLW_SCALE=1,
                      LPE_FLW_QMIN=10, ATT_EXT_HDG_M=1, ATT_W_EXT_HDG=0.5, LPE_VIS_DELAY=0)
        self.assertTrue(all(ok for _, ok, _ in estimator_checks(params, True, True)))
        for name in params:
            missing = dict(params)
            del missing[name]
            with self.subTest(name=name):
                self.assertFalse(all(ok for _, ok, _ in estimator_checks(missing, True, True)))
                self.assertFalse(all(ok for _, ok, _ in estimator_checks({**params, name: math.inf}, True, True)))

    def test_pose_xy_z_and_wrapped_yaw(self):
        zero_quaternion = pose()
        zero_quaternion.orientation.w = 0
        self.assertFalse(finite_pose(zero_quaternion))
        local = pose(0, 0, 0, 179)
        self.assertTrue(pose_status(local, pose(0, 0, 0, -179))[0])
        for observed in (pose(0.4, 0.4, 0, 179), pose(0, 0, 0.6, 179),
                         pose(0, 0, 0, 169), pose(math.nan, 0, 0, 179)):
            self.assertFalse(pose_status(local, observed)[0])

    def test_reference_level_and_velocity_limits(self):
        self.assertTrue(level_status(pose(degrees=180))[0])
        for axis in ("x", "y"):
            tilted = pose()
            tilted.orientation.w = math.cos(math.radians(3) / 2)
            setattr(tilted.orientation, axis, math.sin(math.radians(3) / 2))
            self.assertFalse(level_status(tilted)[0])
        self.assertTrue(velocity_status(pose(x=0.1).position, pose(z=-0.1).position)[0])
        for linear, angular in ((pose(x=0.08, y=0.08), pose()), (pose(z=-0.11), pose()),
                                (pose(), pose(y=0.11)), (pose(), pose(z=math.nan))):
            self.assertFalse(velocity_status(linear.position, angular.position)[0])
