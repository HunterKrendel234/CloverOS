"""Read-only Clover v0.24 preflight checks for PX4 1.13, independent of ROS transport."""

import math
from statistics import median


ESTIMATOR_GROUP = "SYS_MC_EST_GROUP"
ESTIMATORS = {1: "LPE", 2: "EKF2"}
FLOW_TOPIC = "/mavros/px4flow/raw/send"
PAIR_LIMIT_NS = 100_000_000
FLOW_TIMEOUT_SEC = 0.5  # v0.24 wait_for_message timeout on px4flow/raw/send


def stamp_ns(message):
    stamp = message.header.stamp
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def _mask(value):
    # A missing, malformed or negative PX4 parameter cannot enable any bits.
    return int(value) if math.isfinite(value) and value >= 0 and value == int(value) else 0


def estimator_checks(params, flow, vision):
    """Return parameter, condition and expectation for each enabled source."""
    group = params.get(ESTIMATOR_GROUP)
    if group not in ESTIMATORS:
        yield ESTIMATOR_GROUP, False, "1 (LPE) or 2 (EKF2)"
        return
    if flow:
        yield "SENS_FLOW_ROT", params.get("SENS_FLOW_ROT") == 0, "0"
        quality = "LPE_FLW_QMIN" if group == 1 else "EKF2_OF_QMIN"
        yield quality, 0 <= params.get(quality, math.nan) <= 255, "0..255"
    if group == 1:
        mask = _mask(params.get("LPE_FUSION", 0))
        if flow:
            yield "LPE_FUSION", bool(mask & 2), "bit 1 (flow)"
            # The old selfcheck repeated bit 1. PX4 1.13 FUSE_FLOW_GYRO_COMP is bit 6.
            yield "LPE_FUSION", bool(mask & 64), "bit 6 (gyro compensation)"
            yield "LPE_FLW_SCALE", math.isclose(
                params.get("LPE_FLW_SCALE", math.nan), 1.0, rel_tol=1e-5, abs_tol=1e-8), "1"
        if vision:
            yield "LPE_FUSION", bool(mask & 4), "bit 2 (vision)"
            yield "ATT_EXT_HDG_M", params.get("ATT_EXT_HDG_M") == 1, "1"
            weight = params.get("ATT_W_EXT_HDG", 0)
            yield "ATT_W_EXT_HDG", math.isfinite(weight) and weight > 0, "positive"
            yield "LPE_VIS_DELAY", params.get("LPE_VIS_DELAY") == 0, "0"
    else:
        mask = _mask(params.get("EKF2_AID_MASK", 0))
        if flow:
            yield "EKF2_AID_MASK", bool(mask & 2), "bit 1 (flow)"
            yield "EKF2_OF_DELAY", params.get("EKF2_OF_DELAY") == 0, "0"
        if vision:
            yield "EKF2_AID_MASK", bool(mask & 8), "bit 3 (vision position)"
            yield "EKF2_AID_MASK", bool(mask & 16), "bit 4 (vision yaw)"
            yield "EKF2_EV_DELAY", params.get("EKF2_EV_DELAY") == 0, "0"


def board_for_vision(boards, vision):
    """Match the observation that triggered VPE, irrespective of callback order."""
    stamp = stamp_ns(vision)
    if stamp <= 0:
        return None
    for board in boards:
        if stamp_ns(board) == stamp and finite_pose(board.pose.pose):
            return board
    return None


def flow_suppressed(image_stamp, vision, board):
    """Only a measured PoseStamped can account for disable_on_vpe in optical_flow."""
    return (board is not None and 0 < stamp_ns(board) == stamp_ns(vision) and
            0 <= image_stamp - stamp_ns(vision) < PAIR_LIMIT_NS and finite_pose(vision.pose))


def flow_status(samples, images, *, suppressed, min_quality=0, require_flow=False, last_age=0.0):
    """Compare outgoing samples with capture times. Never infer dt from FCU telemetry."""
    if suppressed and not require_flow and (not samples or last_age > FLOW_TIMEOUT_SEC):
        return True, "suppressed by a measured board pose"
    if last_age > FLOW_TIMEOUT_SEC:
        return False, f"no outgoing flow in the last {FLOW_TIMEOUT_SEC} s on {FLOW_TOPIC}"
    if len(samples) < 2:
        return False, f"need two fresh samples on {FLOW_TOPIC}"
    stamps = [stamp_ns(msg) for msg in samples]
    intervals = [b - a for a, b in zip(stamps, stamps[1:])]
    if stamps[0] <= 0 or min(intervals) <= 0:
        return False, "missing, duplicate or reversed flow stamps"
    hz = len(intervals) * 1e9 / (stamps[-1] - stamps[0])
    durations = [msg.integration_time_us for msg in samples]
    quality = [msg.quality for msg in samples]
    detail = f"{hz:.2f} Hz, median dt {median(durations):g} us, quality {min(quality)}..{max(quality)}"
    for msg in samples:
        if not all(math.isfinite(x) for x in (msg.integrated_x, msg.integrated_y,
                                              msg.integrated_xgyro, msg.integrated_ygyro, msg.integrated_zgyro)):
            return False, f"non-finite flow or gyro, check stamped TF ({detail})"
        if not 0 < msg.integration_time_us <= PAIR_LIMIT_NS // 1000:
            return False, f"invalid integration time ({detail})"
    outgoing = set(stamps)
    for ns, duration in zip(intervals, durations[1:]):
        if ns > PAIR_LIMIT_NS or ns // 1000 != duration:
            return False, f"flow gap or dt mismatch ({ns / 1000:g} vs {duration} us, {detail})"
    if images and (abs(images[-1] - stamps[-1]) > PAIR_LIMIT_NS or
                   any(stamps[0] < t < stamps[-1] and t not in outgoing for t in images)):
        return False, f"camera frames missing from outgoing flow ({detail})"
    if not 0 <= min_quality <= 255 or max(quality) < min_quality or not max(quality):
        return False, f"insufficient flow quality ({detail})"
    return True, detail


def finite_orientation(q):
    return 0 < math.hypot(q.x, q.y, q.z, q.w) < math.inf


def finite_vector(v):
    return all(math.isfinite(x) for x in (v.x, v.y, v.z))


def finite_pose(pose):
    return finite_vector(pose.position) and finite_orientation(pose.orientation)


def _normalized(q):
    norm = math.hypot(q.x, q.y, q.z, q.w)
    return tuple(v / norm for v in (q.x, q.y, q.z, q.w))


def yaw(q):
    x, y, z, w = _normalized(q)
    return math.atan2(2 * (w * z + x * y), w * w + x * x - y * y - z * z)


def level_status(pose):
    """Clover v0.24 preflight requires a level vehicle on the bench."""
    if not finite_pose(pose):
        return False, "invalid position or quaternion"
    x, y, z, w = _normalized(pose.orientation)
    roll = math.atan2(2 * (w * x + y * z), w * w - x * x - y * y + z * z)
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    return (max(abs(roll), abs(pitch)) <= math.radians(2),
            f"roll {math.degrees(roll):.2f}, pitch {math.degrees(pitch):.2f} deg (limit 2 deg)")


def velocity_status(linear, angular):
    """Reference limits on local translation and body angular velocity at rest."""
    if not finite_vector(linear) or not finite_vector(angular):
        return False, "non-finite velocity"
    xy = math.hypot(linear.x, linear.y)
    rate = max(abs(angular.x), abs(angular.y), abs(angular.z))
    return (max(xy, abs(linear.z), rate) <= 0.1,
            f"XY {xy:.2f}, Z {linear.z:.2f} m/s, peak body rate {rate:.2f} rad/s (limits 0.1)")


def pose_status(local, vision):
    if not finite_pose(local) or not finite_pose(vision):
        return False, "invalid position or quaternion"
    a, b = local.position, vision.position
    xy = math.hypot(a.x - b.x, a.y - b.y)
    z = abs(a.z - b.z)
    heading = abs(math.degrees(math.remainder(yaw(local.orientation) - yaw(vision.orientation), math.tau)))
    return (xy <= 0.5 and z <= 0.5 and heading <= 8,
            f"differences XY {xy:.2f} m, Z {z:.2f} m, yaw {heading:.1f} deg")
