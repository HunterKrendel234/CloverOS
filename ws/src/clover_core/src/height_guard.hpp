#pragma once

#include <chrono>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string_view>

#include "ev_transition.hpp"
#include "floor_control.hpp"

namespace clover_core
{

// Red USB profile, ENU. All calls are serialized by telemetry_mutex_.
// A new counter tells us that the estimator changed its reference. It does
// not identify the axis, so never use it to translate a cached goal.
class HeightGuard
{
public:
  using Clock = std::chrono::steady_clock;
  struct Time
  {
    Clock::time_point tick;
    int64_t ros;
  };

  // RC3 bench acceptance window. Three nominal 104 ms range periods plus
  // scheduling margin. Both source time and wall time must advance.
  static constexpr int64_t max_age = EvTransition::max_age;
  static constexpr int64_t window = 2000000000;
  static constexpr double range_noise = 0.10;  // EKF2_RNG_NOISE on this profile
  static constexpr double speed_limit = 3.0;   // larger of the two MPC_Z_VEL_MAX limits
  static constexpr double near_limit = 0.05;

  static bool fresh(int64_t stamp, int64_t now)
  {
    return stamp > 0 && stamp <= now && now - stamp <= max_age;
  }

  void state(bool lost, bool disarmed, bool offboard, bool new_connection)
  {
    if (lost || new_connection) {
      invalidate("FCU link changed");
    }
    if (!lost && disarmed && !offboard && fault_ && !active_) {
      // Only a new, connected disarmed heartbeat can acknowledge the fault.
      fault_ = nullptr;
      active_ = false;
      clear();
    }
  }

  void invalidate(const char * reason)
  {
    if (active_ && !fault_) {
      fault_ = reason;
    }
    clear();
  }

  // Keep the first cause while cleared streams repopulate. The diagnostic
  // has no role in admission, the active-flight latch or the ground window.
  void invalidate(const char * reason, Time now)
  {
    // Repeated samples refresh their age without letting a later symptom take over.
    const bool preserve = recent(now) && std::string_view(reset_->reason) != reason;
    const auto previous = preserve ? reset_ : std::nullopt;
    invalidate(reason);
    if (!active_ && !fault_) reset_ = previous.value_or(Reset{now, reason});
  }

  void local(Time now, int64_t stamp, double z)
  {
    if (!std::isfinite(z) || !fresh(stamp, now.ros)) {
      invalidate("invalid local pose", now);
      return;
    }
    if (pose_.stamp && (stamp <= pose_.stamp ||
      std::abs(z - local_z_) > range_noise + speed_limit * seconds(stamp - pose_.stamp)))
    {
      invalidate("local Z or pose time discontinuity", now);
    }
    pose_.update(now, stamp, *this, "local pose gap or replay");
    local_z_ = z;
    observe(now);
  }

  void vision(Time now, const EvTransition::Vision & sample)
  {
    transition_.vision(now.ros, sample);
    observe(now);
  }

  void solution(Time now, int64_t stamp, const Px4Solution & sample)
  {
    if (!transition_.solution(now.ros, stamp, sample) && transition_.pending()) {
      invalidate("uncertain estimator status during visual alignment");
    }
    observe(now);
  }

  void odometry(Time now, int64_t stamp, const Px4Odometry & sample,
    bool confirmed = false, bool offboard = false)
  {
    if (!fresh(stamp, now.ros) || !sample.time_usec || !std::isfinite(sample.z) ||
      !std::isfinite(sample.vz) || !std::isfinite(sample.variance) || sample.variance <= 0)
    {
      invalidate("invalid PX4 odometry", now);
      return;
    }
    if (odom_.stamp) {
      if (sample.time_usec <= last_.time_usec ||
        sample.time_usec - last_.time_usec > max_age / 1000)
      {
        invalidate("PX4 odometry clock discontinuity", now);
      } else if (floor_ && !fault_) {
        const bool changed = sample.reset_counter != last_.reset_counter;
        const bool streaming = active_ && position_stream_ && offboard;
        const bool visual = transition_.pending();
        if (changed && !visual && !floor_->pending() && streaming && confirmed) {
          transition_.start(now.tick, now.ros, odom_.stamp, stamp, last_, sample, observation());
        }
        if ((changed && problem(now, false)) ||
          (visual && (!streaming || !confirmed || !transition_.advance(last_, sample))) ||
          !floor_->advance(now.tick, stamp, last_, sample, observation(),
            streaming, transition_.pending()))
        {
          invalidate("unverified floor or odometry discontinuity", now);
        } else if (changed) {
          ++revision_;
          ++start_revision_;
          since_.reset();
        }
      } else if (sample.reset_counter != last_.reset_counter) {
        if (!confirmed || !active_ || !position_stream_ || problem(now, false) ||
          !transition_.start(now.tick, now.ros, odom_.stamp, stamp, last_, sample, observation()))
        {
          invalidate("PX4 odometry reset counter changed", now);
        } else {
          // Invalidate commands that resolved TF before this discontinuity,
          // even if the trial completes before the command commits.
          ++revision_;
          ++start_revision_;
          since_.reset();
        }
      } else if (verifying() && (!confirmed || !transition_.advance(last_, sample))) {
        invalidate("visual alignment continuity lost");
      } else {
        const double dt = (sample.time_usec - last_.time_usec) * 1e-6;
        const double residual = sample.z - last_.z - (sample.vz + last_.vz) * 0.5 * dt;
        if (std::abs(residual) > range_noise) {
          invalidate("PX4 Z inconsistent with vertical velocity", now);
        }
      }
    }
    odom_.update(now, stamp, *this, "PX4 ODOMETRY gap or replay");
    last_ = sample;
    observe(now);
  }

  void echo(Time now, int64_t stamp, const Px4Range & sample)
  {
    if (!fresh(stamp, now.ros) || !sample.time_boot_ms ||
      !(valid_range(sample.range) || (near_ && sample.range >= 0 && sample.range < near_limit))) {
      invalidate("invalid PX4 distance", now);
      return;
    }
    if (echo_.stamp && (sample.time_boot_ms <= echo_ms_ ||
      sample.time_boot_ms - echo_ms_ > max_age / 1000000))
    {
      invalidate("PX4 distance clock discontinuity", now);
    }
    echo_.update(now, stamp, *this, "PX4 DISTANCE_SENSOR gap or replay");
    echo_ms_ = sample.time_boot_ms;
    echo_m_ = sample.range;
    observe(now);
  }

  void range(Time now, int64_t stamp, double value)
  {
    if (!fresh(stamp, now.ros) || !(valid_range(value) || (near_ && value > 0 && value < near_limit))) {
      invalidate("invalid primary range", now);
      return;
    }
    primary_.update(now, stamp, *this, "primary range gap or replay");
    range_m_ = value;
    observe(now);
  }

  // Check again under the same lock immediately before committing/publishing.
  // Never rely solely on a timer: callbacks can lose and regain a stream
  // between two ticks, or while a service is waiting for TF.
  const char * problem(Time now, bool on_ground) const
  {
    if (fault_) return fault_;
    if (transition_.expired(now.tick, now.ros)) return "visual alignment timed out";
    if (!primary_.current(now)) return "missing or stale primary range";
    if (!echo_.current(now)) return "missing or stale PX4 DISTANCE_SENSOR";
    if (!odom_.current(now)) return "missing or stale PX4 ODOMETRY";
    if (!pose_.current(now)) return "missing or stale local pose";
    const auto skew = std::abs(static_cast<int64_t>(last_.time_usec / 1000) - echo_ms_);
    if (skew > max_age / 1000000) return "FCU range and odometry times disagree";
    if (std::abs(last_.z - local_z_) >
      range_noise + speed_limit * seconds(std::abs(odom_.stamp - pose_.stamp)))
    {
      return "FCU odometry and local Z disagree";
    }
    if (floor_) {
      if (auto reason = floor_->check(now.tick, now.ros, odom_.stamp, last_, observation())) return reason;
    } else if (active_ && (range_m_ < near_limit || echo_m_ < near_limit)) {
      return "proximity outside floor control";
    }
    if (!on_ground) return nullptr;
    if (!consistent()) return "unstable ground height or vertical uncertainty";
    if (!since_ || now.tick - since_->tick < std::chrono::nanoseconds(window) ||
      primary_.stamp - since_->ros < window || odom_.stamp - since_->ros < window ||
      echo_.stamp - since_->ros < window || pose_.stamp - since_->ros < window ||
      last_.time_usec - start_us_ < window / 1000 || echo_ms_ - start_ms_ < window / 1000000)
    {
      return "waiting for continuous ground height";
    }
    return nullptr;
  }

  const char * diagnostic(Time now, bool on_ground) const
  {
    const auto * reason = problem(now, on_ground);
    if (reason && on_ground && !active_ && !fault_ && recent(now)) return reset_->reason;
    return reason;
  }

  uint64_t revision() const { return revision_; }
  // An unstable ground window cancels scheduled starts. During flight it
  // must not cancel an in-progress service waiting for an ordinary TF.
  uint64_t start_revision() const { return start_revision_; }
  void cancel()
  {
    if (verifying()) invalidate("cancelled during visual alignment");
    else clear();
  }
  bool active() const { return active_; }
  bool faulted() const { return fault_ != nullptr; }
  bool verifying() const { return transition_.pending() || (floor_ && floor_->pending()); }
  bool verifying_floor() const { return floor_ && floor_->pending(); }
  uint64_t floor_confirmations() const { return floor_confirmations_; }
  void near_takeoff(bool enabled) { near_ = enabled; }
  bool proximity() const { return near_ && (range_m_ < near_limit || echo_m_ < near_limit); }
  bool floor_active() const { return floor_.has_value(); }
  void begin_floor()
  {
    if (!active_ && near_ && range_m_ < near_limit) {
      floor_.emplace(local_z_);
      begin();
    }
  }
  double floor_origin() const { return floor_->origin(); }
  double floor_travel() const { return floor_->travel(); }
  double floor_goal() const { return floor_->goal(); }
  double floor_error() const { return floor_->error(); }
  void floor_target(double d) { floor_->target(d); }
  double floor_velocity(double speed)
  {
    if (!active_ || !floor_ || fault_ || verifying() || !position_stream_) return 0.;
    return floor_->velocity(speed);
  }
  uint64_t alignments() const { return alignments_; }
  void position_stream(bool enabled) { position_stream_ = enabled; }
  void begin() { active_ = true; }
  void end()
  {
    if (verifying()) invalidate("interrupted visual alignment");
    active_ = false;
    position_stream_ = false;
    floor_.reset();
  }

private:
  struct Reset
  {
    Time time;
    const char * reason;
  };

  bool recent(Time now) const
  {
    return reset_ && fresh(reset_->time.ros, now.ros) && reset_->time.tick <= now.tick &&
           now.tick - reset_->time.tick <= std::chrono::nanoseconds(max_age);
  }

  struct Stream
  {
    Clock::time_point received{};
    int64_t stamp{0};

    bool current(Time now) const
    {
      return fresh(stamp, now.ros) && received <= now.tick &&
             now.tick - received <= std::chrono::nanoseconds(max_age);
    }

    void update(Time now, int64_t next, HeightGuard & guard, const char * reason)
    {
      if (stamp && (next <= stamp || next - stamp > max_age ||
        now.tick < received || now.tick - received > std::chrono::nanoseconds(max_age)))
      {
        guard.invalidate(guard.active() ? "height stream gap or replay" : reason, now);
      }
      received = now.tick;
      stamp = next;
    }
  };

  static bool valid_range(double r) { return r >= near_limit && r <= 4.0; }
  static double seconds(int64_t ns) { return ns * 1e-9; }

  void clear()
  {
    reset_.reset();
    transition_ = {};
    ++revision_;
    ++start_revision_;
    since_.reset();
    pose_ = odom_ = echo_ = primary_ = {};
  }

  bool consistent() const
  {
    if (proximity()) {
      return range_m_ < near_limit && FloorControl::ground(last_, observation()) &&
             last_.variance <= range_noise * range_noise &&
             (!since_ || (std::abs(range_m_ - anchor_range_) <= .03 &&
             std::abs(local_z_ - anchor_z_) <= .04 && std::abs(last_.z - anchor_z_) <= .04));
    }
    // At rest on a flat floor. Allow two centimetre truncations on the
    // MAVLink round trip and the ST long-mode ranging error (20 mm indoors).
    // No measurements, coordinate offsets or flight gains are modified.
    return range_m_ <= 0.20 && echo_m_ <= 0.20 && std::abs(range_m_ - echo_m_) <= 0.040001 &&
           last_.z >= 0.0 && local_z_ >= 0.0 &&
           std::abs(range_m_ - local_z_) <= range_noise &&
           std::abs(range_m_ - last_.z) <= range_noise &&
           last_.variance <= range_noise * range_noise &&
           (!since_ || (std::abs(range_m_ - anchor_range_) <= 0.03 &&
           std::abs(local_z_ - anchor_z_) <= 0.04 && std::abs(last_.z - anchor_z_) <= 0.04));
  }

  void observe(Time now)
  {
    const auto * reason = problem(now, false);
    if (!reason) reset_.reset();
    if (floor_ && !reason) {
      const bool pending = floor_->pending();
      if (!floor_->observe(odom_.stamp, last_, observation(), position_stream_)) {
        invalidate(floor_->acquired() ? "no range progress under commanded motion" :
          "floor reference acquisition failed");
        return;
      }
      if (pending && !floor_->pending()) {
        ++revision_;
        ++floor_confirmations_;
      }
    }
    if (transition_.pending()) {
      if (reason || !transition_.check(now.tick, now.ros, odom_.stamp, last_, observation())) {
        invalidate(reason ? reason : "uncertain visual alignment");
      } else if (!verifying()) {
        // A service could have started while confirmation was pending.
        ++revision_;
        ++alignments_;
      }
      return;
    }
    if (reason && active_ && !fault_ && pose_.stamp && primary_.stamp && echo_.stamp && odom_.stamp) {
      invalidate(reason);
    } else if (reason || !consistent()) {
      // Departing the ground window during normal flight is not a change
      // of reference. Disarmed commands recheck the full window at commit.
      if (since_) {
        ++start_revision_;
        since_.reset();
      }
    } else if (!since_) {
      since_ = now;
      anchor_range_ = range_m_;
      anchor_z_ = local_z_;
      start_us_ = last_.time_usec;
      start_ms_ = echo_ms_;
    }
  }

  EvTransition::Observation observation() const
  {
    return {pose_.stamp, primary_.stamp, echo_.stamp, local_z_, range_m_, echo_m_, echo_ms_};
  }
  EvTransition transition_;
  std::optional<FloorControl> floor_;
  uint64_t floor_confirmations_{0};
  bool near_{false};
  uint64_t alignments_{0};
  bool position_stream_{false};
  Stream pose_, odom_, echo_, primary_;
  std::optional<Reset> reset_;
  std::optional<Time> since_;
  Px4Odometry last_{};
  uint64_t revision_{0}, start_revision_{0}, start_us_{0};
  uint32_t echo_ms_{0}, start_ms_{0};
  double local_z_{}, range_m_{}, echo_m_{}, anchor_z_{}, anchor_range_{};
  bool active_{false};
  const char * fault_{nullptr};
};

}  // namespace clover_core
