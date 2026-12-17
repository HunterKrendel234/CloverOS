#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <optional>

#include "ev_transition.hpp"

namespace clover_core
{

// Experimental, level floor only. An OFFBOARD session has one vertical
// reference for its whole lifetime. No absolute Z setpoint is used, including
// the interval between a reset inside the FCU and the next telemetry packet.
class FloorControl
{
public:
  using Clock = EvTransition::Clock;
  using Observation = EvTransition::Observation;
  static constexpr double minimum = 0.05;
  static constexpr double noise = EvTransition::rng_noise;
  static constexpr double max_speed = 3.0;
  static constexpr double quantization = 0.020001;  // two integer cm conversions
  static constexpr double clearance = .10;  // EKF2_MIN_RNG, red profile
  static constexpr double range_error = .020;  // ST indoor error
  static constexpr int64_t max_age = EvTransition::max_age;
  static bool level(const Px4Odometry & o)
  {
    return o.cos_tilt >= std::cos(0.7853981633974483) && o.cos_tilt <= 1.000001;
  }

  static bool ground(const Px4Odometry & o, const Observation & obs)
  {
    // The EKF ground fallback, low uncertainty, and receipt of the actual
    // short stream are independent conditions. No short sample becomes Z.
    return level(o) && std::abs(o.vz) <= noise &&
           std::abs(o.z - clearance) <= .04 && std::abs(obs.local_z - clearance) <= .04 &&
           obs.echo < minimum && std::abs(obs.range - obs.echo) <= quantization + range_error;
  }

  explicit FloorControl(double origin) : origin_(origin) {}
  double origin() const { return origin_; }
  double travel() const { return travel_; }
  double goal() const { return goal_; }
  void target(double d) { goal_ = d; }
  double error() const { return goal_ - travel_; }
  bool pending() const { return trial_.has_value(); }
  bool acquired() const { return reference_.has_value(); }

  double velocity(double speed)
  {
    // Clover4 MPC_Z_P, capped by the requested speed, MPC_TKO_SPEED
    // and MPC_Z_VEL_MAX_DN. This is the outer loop only.
    if (pending() || !std::isfinite(speed) || speed <= 0.) return command_ = 0.;
    constexpr double position_p = 1.2;  // MPC_Z_P
    constexpr double velocity_p = 4.8;  // MPC_Z_VEL_P_ACC
    double requested = position_p * error();
    if (goal_ > 0. && goal_ <= clearance + noise) {
      // Short first leg. Use the requested transit time, bounded by the
      // two profile gains. For dv/dt = Kv (u-v) and u = K e - D v the
      // critical damping condition is Kv (1+D) = 2 sqrt(Kv K).
      // D is zero at the normal position gain. No height offset is added.
      const auto k = std::clamp(speed / goal_, position_p, velocity_p);
      requested = k * error() - (2. * std::sqrt(k / velocity_p) - 1.) * vz_;
    }
    if (timeout_seen_ && !recovered_) {
      // During a low-altitude fallback keep travel within the combined
      // measurement/quantization budget over the freshness window.
      speed = std::min(speed, (range_error + quantization) / (max_age * 1e-9));
    }
    command_ = std::clamp(requested, -std::min(speed, 1.), std::min(speed, 1.5));
    return command_;
  }

  bool advance(Clock::time_point tick, int64_t stamp, const Px4Odometry & a,
    const Px4Odometry & b, const Observation & obs, bool authorized, bool visual)
  {
    if (!level(b) || std::abs(b.vz) > max_speed) return false;
    const double dt = (b.time_usec - a.time_usec) * 1e-6;
    const double step = (a.vz + b.vz) * .5 * dt;
    const double residual = b.z - a.z - step;
    const uint8_t change = visual ? 0 : static_cast<uint8_t>(b.reset_counter - a.reset_counter);
    if (visual) command_ = 0.;
    if (change || trial_) {
      command_ = 0.;
      // The timeout can reset Vz, then Z and Vz in consecutive EKF ticks.
      // Do not infer the affected axis. Validate every axis and the total
      // innovation over the trial, with no position output until confirmed.
      if (!authorized || !reference_ || change > 3 || !level(a) ||
        (change && trial_ && recovered_)) return false;
      if (!trial_) {
        // Only allow the low-altitude timeout and its recovery. The
        // variance pattern is a veto, never an estimator mode flag.
        // Elsewhere keep the existing, separately verified EV path.
        if (!(a.variance > noise * noise)) return false;
        if (b.variance > noise * noise) {
          if (timeout_seen_ || obs.range > clearance + noise ||
            std::abs(a.vz) > noise || std::abs(b.vz) > noise) return false;
          timeout_seen_ = true;
        } else {
          if (!timeout_seen_ || recovered_ || change != 1) return false;
          // A return from the ground fallback must move the estimate
          // towards the measured floor. Check the post-reset estimate in
          // the observation's time frame. The echo can lose two integer
          // centimetres, even when both conversions are correct.
          const double floor = obs.range * b.cos_tilt + b.vz * ((stamp - obs.range_stamp) * 1e-9);
          if (residual > 0. || std::abs(b.z - floor) > range_error + quantization ||
            std::abs(b.z - floor) >= std::abs(a.z + step - floor)) return false;
          recovered_ = true;
        }
        trial_ = Trial{tick, stamp, b.time_usec, obs.echo_ms};
      }
      auto & t = *trial_;
      t.count += change;
      t.dx += b.x - a.x - dt * (a.vx + b.vx) * .5;
      t.dy += b.y - a.y - dt * (a.vy + b.vy) * .5;
      t.dz += residual;
      t.yaw += b.yaw - a.yaw - dt * (a.yaw_rate + b.yaw_rate) * .5;
      if (!(t.count <= 3 && std::hypot(t.dx, t.dy) <= EvTransition::xy_noise &&
        std::abs(std::atan2(std::sin(t.yaw), std::cos(t.yaw))) <= EvTransition::yaw_noise &&
        std::abs(t.dz) <= noise + (recovered_ ? quantization : 0.) &&
        std::abs(b.vz - a.vz) <= noise)) return false;
      if (change) {
        t.after = stamp;
        t.us = b.time_usec;
        t.next = 0;
      } else {
        ++t.next;
      }
    }
    if (std::abs(residual) > noise && !(change && trial_ && recovered_)) return false;
    if (!reference_) integrated_ += step;
    travel_ += step;
    vz_ = b.vz;
    return true;
  }

  const char * check(Clock::time_point tick, int64_t now, int64_t stamp,
    const Px4Odometry & o, const Observation & obs) const
  {
    if (trial_ && (tick < trial_->tick || tick - trial_->tick > std::chrono::nanoseconds(max_age) ||
      now < trial_->start || now - trial_->start > max_age)) return "floor verification timeout";
    if (!level(o) || std::abs(o.vz) > max_speed) return "invalid floor projection";
    const auto skew = (stamp - obs.range_stamp) * 1e-9;
    const auto echo_skew = (int64_t(o.time_usec) - int64_t(obs.echo_ms) * 1000) * 1e-6;
    if (std::abs((obs.range - obs.echo) * o.cos_tilt + o.vz * (skew - echo_skew)) >
      quantization + 2 * range_error) return "floor echo mismatch";
    if (!reference_) {
      if (std::abs(integrated_) > minimum + noise ||
        std::abs(o.z - origin_ - integrated_) > noise) return "missing floor acquisition";
      // Bound the near-only interval even when a stuck stream coincides
      // with zero reported motion. Allow the configured takeoff ramp and
      // the same two seconds used for ground confirmation.
      if (start_us_ && o.time_usec - start_us_ > 5000000) return "floor acquisition timeout";
    } else {
      if (obs.range < minimum) return "lost acquired floor";
      const auto projected = obs.range * o.cos_tilt + o.vz * skew;
      if (trial_ && recovered_ && std::abs(projected - o.z) > range_error + quantization)
        return "unconfirmed floor after height transition";
      // Check displacement since the last measurement. A permanent
      // integral of EKF velocity drifts as new observations are fused.
      if (std::abs(projected - *reference_ - travel_) > noise ||
        std::abs(projected - o.z) > noise + quantization + range_error)
        return "floor displacement inconsistent with FCU";
    }
    return nullptr;
  }

  bool observe(int64_t stamp, const Px4Odometry & o, const Observation & obs, bool streaming)
  {
    if (streaming && !start_us_ && error() > 0) start_us_ = o.time_usec;
    // When range arrives first, wait for the corresponding odometry.
    // Extrapolating with the previous velocity at lift-off would permanently
    // bias the floor origin and count the same upward step twice.
    if (obs.range_stamp > stamp) return true;
    if (obs.range >= minimum && obs.range_stamp != range_stamp_) {
      const auto projected = obs.range * o.cos_tilt + o.vz * (stamp - obs.range_stamp) * 1e-9;
      if (!reference_) {
        // Establish continuity at the first in-spec sample. The inferred
        // origin must lie inside the previously observed proximity band.
        const auto origin = projected - integrated_;
        if (!streaming || origin < -range_error || origin > minimum + range_error) return false;
        reference_ = origin;
      }
      // With progressing timestamps but a frozen numeric return, a
      // sustained demand must not feed velocity indefinitely. Integrate
      // the actual requested VZ between independent observations.
      if (range_stamp_) {
        const double period = (obs.range_stamp - range_stamp_) * 1e-9;
        demand_ += command_ * period;
        // A slowly advancing reflector can move by less than the absolute
        // accuracy over several readings. A changing range during braking
        // is evidence of new measurements even when velocity and demand
        // have opposite signs. The FCU consistency checks still apply.
        if (std::abs(obs.range - progress_) > 2 * .001) {
          progress_ = obs.range;
          demand_ = 0.;
        }
        if (std::abs(demand_) > noise) return false;
        // A ready edge alone cannot detect a frozen result register. A
        // repeated value at rest is normal. Require a change within the
        // freshness budget when velocity predicts movement exceeding
        // the resolution of both ST readings. A velocity setpoint alone
        // does not imply immediate motion while braking or reversing.
        // The cumulative demand check above remains independent of VZ.
        if (obs.range != previous_ ||
          (std::abs(error()) <= .001 && std::abs(o.vz) * period <= .001))
          moving_since_ = 0;
        if (!moving_since_ && std::abs(o.vz) * period > 2 * .001)
          moving_since_ = obs.range_stamp;
        if (moving_since_ && obs.range_stamp - moving_since_ >= max_age) return false;
      } else {
        progress_ = obs.range;
      }
      travel_ = projected - *reference_;
      previous_ = obs.range;
      range_stamp_ = obs.range_stamp;
    }
    if (trial_ && trial_->next >= 2 && obs.pose_stamp > trial_->after &&
      obs.range_stamp > trial_->after && obs.echo_stamp > trial_->after &&
      obs.echo_ms > trial_->echo && uint64_t(obs.echo_ms) * 1000 > trial_->us) trial_.reset();
    return true;
  }

private:
  struct Trial
  {
    Clock::time_point tick;
    int64_t start;
    uint64_t us;
    uint32_t echo;
    int64_t after{};
    unsigned count{}, next{};
    double dx{}, dy{}, dz{}, yaw{};
  };
  std::optional<Trial> trial_;
  bool timeout_seen_{false}, recovered_{false};
  std::optional<double> reference_;
  uint64_t start_us_{0};
  int64_t range_stamp_{0}, moving_since_{0};
  double origin_, integrated_{}, travel_{}, goal_{};
  double progress_{}, demand_{}, previous_{}, vz_{};
  double command_{};
};
}  // namespace clover_core
