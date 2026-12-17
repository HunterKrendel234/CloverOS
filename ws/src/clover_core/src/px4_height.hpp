#pragma once

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>

namespace clover_core
{

struct Px4Odometry
{
  static constexpr double unknown = std::numeric_limits<double>::quiet_NaN();

  uint64_t time_usec;
  double z;   // ENU, m
  double vz;  // ENU, m/s
  uint8_t reset_counter;  // Aggregate for attitude, velocity and position. No delta_z.
  double variance;  // PX4 pose_covariance[11] in m^2
  double x{unknown}, y{unknown};    // East, North, m
  double vx{unknown}, vy{unknown};  // East, North, m/s
  double yaw{unknown};  // ENU heading from East towards North, rad
  double yaw_rate{unknown};  // Angular velocity projected onto Up, rad/s
  double cos_tilt{unknown};  // Body Down dot local Down
  double var_x{unknown}, var_y{unknown};  // East, North, m^2
};

struct Px4Solution
{
  uint64_t time_usec;  // estimator_status.timestamp, FCU clock
  uint16_t flags;  // solution_status_flags, distinct from control_mode_flags
};

struct Px4Range
{
  uint32_t time_boot_ms;
  double range;  // m, quantized on both MAVLink hops
};

namespace px4_wire
{

// mavros_msgs/Mavlink on /uasN/mavlink_source. The router has checked framing
// and CRC. Its payload64 contains exactly ceil(len / 8) little-endian words.
// Validate the envelope before accessing any fixed-offset field below.
template<class Msg>
bool valid(const Msg & msg, uint8_t sysid, uint8_t compid, uint32_t id, unsigned min, unsigned max)
{
  // In the RC3 single-FCU launch the first endpoint is the serial FCU.
  // Reject GCS traffic even if it carries the same system and component IDs.
  return msg.msgid == id && msg.header.frame_id == "ep:1000" && msg.magic == Msg::MAVLINK_V20 &&
         msg.framing_status == Msg::FRAMING_OK && msg.sysid == sysid && msg.compid == compid &&
         sysid != 0 && compid != 0 && msg.len >= min && msg.len <= max &&
         msg.payload64.size() == (msg.len + 7u) / 8u;
}

template<typename T, class Msg>
T field(const Msg & msg, std::size_t offset)
{
  static_assert(std::endian::native == std::endian::little);
  static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
  T value;
  const auto * bytes = reinterpret_cast<const unsigned char *>(&msg.payload64[0]);
  std::memcpy(&value, bytes + offset, sizeof(value));
  return value;
}

}  // namespace px4_wire

// MAVLink common ODOMETRY. Require the estimator_type extension to distinguish
// PX4's own estimator from visual odometry loopback (MAV_ODOM_LP).
template<class Msg>
std::optional<Px4Odometry> decode_px4_odometry(
  const Msg & msg, uint8_t sysid = 1, uint8_t compid = 1)
{
  using px4_wire::field;
  if (!px4_wire::valid(msg, sysid, compid, 331, 232, 233) ||
    field<uint8_t>(msg, 228) != 1 ||   // MAV_FRAME_LOCAL_NED
    field<uint8_t>(msg, 229) != 12 ||  // MAV_FRAME_BODY_FRD
    field<uint8_t>(msg, 231) != 8 ||   // MAV_ESTIMATOR_TYPE_AUTOPILOT
    (msg.len == 233 && field<uint8_t>(msg, 232) > 100))  // includes -1 (failed)
  {
    return std::nullopt;
  }

  const auto stamp = field<uint64_t>(msg, 0);
  const double down = field<float>(msg, 16);
  const double w = field<float>(msg, 20), x = field<float>(msg, 24);
  const double y = field<float>(msg, 28), z = field<float>(msg, 32);
  const double norm2 = w * w + x * x + y * y + z * z;
  if (!stamp || !std::isfinite(down) || !std::isfinite(norm2) ||
    std::abs(norm2 - 1.0) > std::sqrt(std::numeric_limits<float>::epsilon()))
  {
    return std::nullopt;
  }

  // PX4 v1.13.3 streams/ODOMETRY.hpp rotates NED velocity into body FRD.
  // Reconstruct the FRD -> NED matrix and return East, North, Up.
  const double n0 = (w * w + x * x - y * y - z * z) / norm2;
  const double n1 = 2 * (x * y - w * z) / norm2;
  const double n2 = 2 * (x * z + w * y) / norm2;
  const double e0 = 2 * (x * y + w * z) / norm2;
  const double e1 = (w * w - x * x + y * y - z * z) / norm2;
  const double e2 = 2 * (y * z - w * x) / norm2;
  const double d0 = 2 * (x * z - w * y) / norm2;
  const double d1 = 2 * (y * z + w * x) / norm2;
  const double d2 = (w * w - x * x - y * y + z * z) / norm2;
  const double vx = field<float>(msg, 36), vy = field<float>(msg, 40);
  const double vz = field<float>(msg, 44);
  if (!std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(vz)) {
    return std::nullopt;
  }
  const double var_n = field<float>(msg, 60), var_e = field<float>(msg, 60 + 6 * sizeof(float));
  const double variance = field<float>(msg, 60 + 11 * sizeof(float));
  // MAVLink marks the entire pose covariance unknown with NaN at index 0.
  if (!std::isfinite(var_n) || !std::isfinite(variance) || variance <= 0) {
    return std::nullopt;
  }
  const double up = -(d0 * vx + d1 * vy + d2 * vz);
  Px4Odometry result{stamp, -down, up, field<uint8_t>(msg, 230), variance};
  // Preserve vertical monitoring when auxiliary observations are unavailable.
  // A consumer requiring horizontal or heading data must check their validity.
  const double north = field<float>(msg, 8), east = field<float>(msg, 12);
  if (std::isfinite(east)) result.x = east;
  if (std::isfinite(north)) result.y = north;
  result.vx = e0 * vx + e1 * vy + e2 * vz;
  result.vy = n0 * vx + n1 * vy + n2 * vz;
  result.cos_tilt = d2;
  if (std::hypot(n0, e0) > std::numeric_limits<float>::epsilon()) {
    result.yaw = std::atan2(n0, e0);
  }
  // EKF2::PublishOdometry supplies gyro rates in FRD. This projection
  // differs from the Euler heading derivative when the vehicle is tilted.
  const double p = field<float>(msg, 48), q = field<float>(msg, 52), r = field<float>(msg, 56);
  if (std::isfinite(p) && std::isfinite(q) && std::isfinite(r)) {
    result.yaw_rate = -(d0 * p + d1 * q + d2 * r);
  }
  if (std::isfinite(var_e) && var_e > 0) result.var_x = var_e;
  if (var_n > 0) result.var_y = var_n;
  return result;
}

// MAVLink ESTIMATOR_STATUS (230). PX4 streams the primary estimator's
// solution flags at byte 40. The eight preceding floats are diagnostics.
template<class Msg>
std::optional<Px4Solution> decode_px4_solution(
  const Msg & msg, uint8_t sysid = 1, uint8_t compid = 1)
{
  using px4_wire::field;
  if (!px4_wire::valid(msg, sysid, compid, 230, 41, 42)) {
    return std::nullopt;
  }
  const auto stamp = field<uint64_t>(msg, 0);
  // MAVLink 2 can omit a zero high byte. PX4 v1.13.3 mirrors bits 3/4
  // into 8/9, so a short message cannot assert horizontal validity.
  const uint16_t flags = msg.len == 42 ? field<uint16_t>(msg, 40) : field<uint8_t>(msg, 40);
  if (!stamp || (msg.len == 41 && (flags & 0x18u))) {
    return std::nullopt;
  }
  return Px4Solution{stamp, flags};
}

// MAVROS 2.16 maps Range.INFRARED to MAV_DISTANCE_SENSOR_LASER. PX4 reports
// the uORB instance index in id, which is 0 for this single downward sensor.
// Reception confirms a stream from the FCU. EKF2 fusion is not encoded here.
template<class Msg>
std::optional<Px4Range> decode_px4_range(
  const Msg & msg, uint8_t sysid = 1, uint8_t compid = 1, bool allow_proximity = false)
{
  using px4_wire::field;
  // MAVLink 2 can truncate trailing zero bytes, including zero covariance.
  if (!px4_wire::valid(msg, sysid, compid, 132, 13, 39) ||
    field<uint8_t>(msg, 10) != 0 || field<uint8_t>(msg, 11) != 0 ||
    field<uint8_t>(msg, 12) != 25)  // MAV_SENSOR_ROTATION_PITCH_270
  {
    return std::nullopt;
  }
  const auto stamp = field<uint32_t>(msg, 0);
  const auto min_cm = field<uint16_t>(msg, 4), max_cm = field<uint16_t>(msg, 6);
  const auto cm = field<uint16_t>(msg, 8);
  const auto quality = msg.len == 39 ? field<uint8_t>(msg, 38) : 0;
  // On the experimental channel require the actual two-hop representation
  // of 0.05f and 4.0f. A short echo (even zero) confirms delivery only.
  if (!stamp || min_cm >= max_cm || cm > max_cm || cm > 400 ||
    (allow_proximity ? (min_cm != 4 || max_cm != 400) : (cm < min_cm || cm < 5)) ||
    quality == 1 || quality > 100)
  {
    return std::nullopt;
  }
  return Px4Range{stamp, cm / 100.0};
}

}  // namespace clover_core
