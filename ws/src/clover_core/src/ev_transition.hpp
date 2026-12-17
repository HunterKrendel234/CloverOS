#pragma once

#include <chrono>
#include <cmath>
#include <cstdint>
#include <optional>

#include "px4_height.hpp"

namespace clover_core
{

// Only the red PX4 1.13.3 profile, with GPS and EV height/velocity aiding
// disabled by the already installed configuration. Never infer an axis from
// the aggregate alone. Any missing corroboration keeps position output blocked.
class EvTransition
{
public:
  using Clock = std::chrono::steady_clock;
  static constexpr int64_t max_age = 350000000;
  // EKF2_EVP_NOISE, EKF2_EVA_NOISE and EKF2_RNG_NOISE from the checked profile.
  static constexpr double xy_noise = 0.10;
  static constexpr double yaw_noise = 0.087266463;
  static constexpr double rng_noise = 0.10;

  struct Vision
  {
    int64_t stamp;
    double x, y, z, yaw;
  };

  struct Observation
  {
    int64_t pose_stamp, range_stamp, echo_stamp;
    double local_z, range, echo;
    uint32_t echo_ms;
  };

  bool pending() const { return trial_.has_value(); }

  bool expired(Clock::time_point tick, int64_t now) const
  {
    return trial_ && (!fresh(trial_->stamp, now) || tick < trial_->tick ||
           tick - trial_->tick > std::chrono::nanoseconds(max_age));
  }

  void vision(int64_t now, const Vision & v)
  {
    if (!fresh(v.stamp, now) || (vision_ && v.stamp <= vision_->stamp) ||
      !std::isfinite(v.x) || !std::isfinite(v.y) ||
      !std::isfinite(v.z) || !std::isfinite(v.yaw))
    {
      vision_.reset();
      return;
    }
    vision_ = v;
  }

  // The relative and absolute horizontal validity flags are duplicated as
  // predicted flags in v1.13.3. Require a known, healthy flow-only solution
  // followed by a fresh horizontal absolute fix. Never infer the edge at boot.
  bool solution(int64_t now, int64_t stamp, const Px4Solution & value)
  {
    constexpr uint16_t required = 0x12f; // attitude, vXY, vZ, relXY, absZ, predRelXY
    constexpr uint16_t absolute = 0x210; // absXY, predAbsXY
    const auto flags = value.flags;
    if (!fresh(stamp, now) || !value.time_usec || (flags & required) != required ||
      (flags & 0x0c00) || ((flags & absolute) != 0 && (flags & absolute) != absolute) ||
      (status_stamp_ && (stamp <= status_stamp_ || value.time_usec <= status_us_ ||
      stamp - status_stamp_ > max_age || value.time_usec - status_us_ > max_age / 1000)))
    {
      status_stamp_ = 0;
      edge_.reset();
      return false;
    }
    const bool absolute_now = (flags & absolute) == absolute;
    if (absolute_now && status_stamp_ && !absolute_) {
      edge_ = Edge{status_us_, value.time_usec, stamp};
    } else if (!absolute_now) {
      edge_.reset();
    }
    absolute_ = absolute_now;
    status_stamp_ = stamp;
    status_us_ = value.time_usec;
    return !trial_ || absolute_now;
  }

  bool start(
    Clock::time_point tick, int64_t now, int64_t before_stamp, int64_t stamp,
    const Px4Odometry & before, const Px4Odometry & after, const Observation & obs)
  {
    if (pending() || !fresh(status_stamp_, now) || !vision_ || !fresh(vision_->stamp, now) ||
      (absolute_ && !edge_) || static_cast<uint8_t>(after.reset_counter - before.reset_counter) != 2 ||
      !continuous(before, after) || !agrees_with_floor(before, obs, before_stamp) ||
      !agrees_with_floor(after, obs, stamp) ||
      !agrees_with_vision(after, stamp) ||
      !(before.var_x > 0 && before.var_y > 0 && after.var_x > 0 && after.var_y > 0 &&
      after.var_x < before.var_x && after.var_y < before.var_y &&
      after.var_x <= xy_noise * xy_noise && after.var_y <= xy_noise * xy_noise))
    {
      return false;
    }
    trial_ = Trial{tick, stamp, before.time_usec, after.time_usec, obs.echo_ms,
      vertical_residual(before, after)};
    return true;
  }

  bool advance(
    const Px4Odometry & before, const Px4Odometry & after)
  {
    if (!pending()) return true;
    if (before.reset_counter != after.reset_counter || !continuous(before, after)) return false;
    // Keep the same vertical continuity budget over the entire interval.
    // Individually small steps must not accumulate into a displaced origin.
    trial_->residual += vertical_residual(before, after);
    if (std::abs(trial_->residual) > vertical_limit) return false;
    ++trial_->subsequent;
    return true;
  }

  // Require bracketing status on the FCU clock, followed by independently
  // refreshed local pose, range, distance echo and multiple odometry samples.
  // A second reset or timeout is final. No numerical target translation.
  bool check(
    Clock::time_point tick, int64_t now, int64_t odom_stamp, const Px4Odometry & current,
    const Observation & obs)
  {
    if (!trial_) return true;
    // A conflicting intermediate sample must revoke the trial even while
    // waiting for an edge or for the remaining sources to be refreshed.
    if (expired(tick, now) || !fresh(status_stamp_, now) || !vision_ ||
      !fresh(vision_->stamp, now) || !agrees_with_floor(current, obs, odom_stamp) ||
      !agrees_with_vision(current, odom_stamp)) return false;
    if (!edge_) return !absolute_;
    if (!fresh(edge_->stamp, now) || edge_->previous_us > trial_->after_us ||
      edge_->current_us < trial_->before_us) return false;
    if (trial_->subsequent < 2 || vision_->stamp <= trial_->stamp ||
      obs.pose_stamp <= trial_->stamp ||
      obs.range_stamp <= trial_->stamp || obs.echo_stamp <= trial_->stamp ||
      obs.echo_ms <= trial_->echo_ms || static_cast<uint64_t>(obs.echo_ms) * 1000 <= trial_->after_us)
    {
      return true;
    }
    trial_.reset();
    edge_.reset();
    return true;
  }

private:
  struct Trial
  {
    Clock::time_point tick;
    int64_t stamp;
    uint64_t before_us, after_us;
    uint32_t echo_ms;
    double residual;
    unsigned subsequent{0};
  };
  struct Edge
  {
    uint64_t previous_us, current_us;
    int64_t stamp;
  };
  static bool fresh(int64_t stamp, int64_t now)
  {
    return stamp > 0 && stamp <= now && now - stamp <= max_age;
  }
  static double angle(double yaw)
  {
    return std::abs(std::atan2(std::sin(yaw), std::cos(yaw)));
  }
  static constexpr double vertical_limit = 0.04;
  static double vertical_residual(const Px4Odometry & a, const Px4Odometry & b)
  {
    const double dt = (b.time_usec - a.time_usec) * 1e-6;
    return b.z - a.z - dt * (b.vz + a.vz) / 2;
  }
  static bool continuous(const Px4Odometry & a, const Px4Odometry & b)
  {
    if (b.time_usec <= a.time_usec || b.time_usec - a.time_usec > max_age / 1000) return false;
    const auto dt = (b.time_usec - a.time_usec) * 1e-6;
    const double ex = b.x - a.x - dt * (b.vx + a.vx) / 2;
    const double ey = b.y - a.y - dt * (b.vy + a.vy) / 2;
    const double heading = b.yaw - a.yaw - dt * (a.yaw_rate + b.yaw_rate) / 2;
    // A height reset in resetHeightToRng seeds Pzz at R, versus an established
    // estimate below the equal-variance fusion result R/2. This is a veto,
    // never a standalone way to determine the active height source.
    constexpr double limit = rng_noise * rng_noise / 2;
    return a.cos_tilt > 0 && a.cos_tilt <= 1.000001 && b.cos_tilt > 0 && b.cos_tilt <= 1.000001 &&
           std::isfinite(a.var_x + a.var_y + b.var_x + b.var_y) &&
           a.var_x > 0 && a.var_y > 0 && b.var_x > 0 && b.var_y > 0 &&
           std::hypot(ex, ey) <= xy_noise && angle(heading) <= yaw_noise &&
           std::abs(vertical_residual(a, b)) <= vertical_limit &&
           a.variance > 0 && b.variance > 0 &&
           a.variance < limit && b.variance < limit;
  }
  static bool agrees_with_floor(const Px4Odometry & o, const Observation & obs, int64_t stamp)
  {
    const auto range_dt = (stamp - obs.range_stamp) * 1e-9;
    const auto echo_dt = (static_cast<int64_t>(o.time_usec) - int64_t(obs.echo_ms) * 1000) * 1e-6;
    const auto pose_dt = (stamp - obs.pose_stamp) * 1e-9;
    return o.cos_tilt > 0 && o.cos_tilt <= 1.000001 &&
           std::abs(o.z - o.vz * range_dt - obs.range * o.cos_tilt) <= rng_noise &&
           std::abs(o.z - o.vz * echo_dt - obs.echo * o.cos_tilt) <= rng_noise &&
           std::abs(o.z - o.vz * pose_dt - obs.local_z) <= vertical_limit;
  }
  bool agrees_with_vision(const Px4Odometry & o, int64_t stamp) const
  {
    const auto dt = (stamp - vision_->stamp) * 1e-9;
    return std::hypot(o.x - o.vx * dt - vision_->x, o.y - o.vy * dt - vision_->y) <= xy_noise &&
           std::abs(o.z - o.vz * dt - vision_->z) <= rng_noise &&
           angle(o.yaw - o.yaw_rate * dt - vision_->yaw) <= yaw_noise;
  }

  std::optional<Trial> trial_;
  std::optional<Vision> vision_;
  std::optional<Edge> edge_;
  int64_t status_stamp_{0};
  uint64_t status_us_{0};
  bool absolute_{false};
};
}  // namespace clover_core
