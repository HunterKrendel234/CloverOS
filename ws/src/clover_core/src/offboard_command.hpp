#pragma once

#include <atomic>
#include <cstdint>

#include <mavros_msgs/msg/state.hpp>

namespace clover_core
{

// Protected by telemetry_mutex_. Record interruptions as soon as the
// heartbeat arrives, even if handle_state still has to wait for control.
struct CommandHistory
{
  uint64_t revision{0};
  uint64_t land_invalidations{0};
  bool transition_interrupted{false};

  void observe(
    const mavros_msgs::msg::State & previous, const mavros_msgs::msg::State & current,
    bool stale, bool land_only_in_offboard)
  {
    const bool lost = stale || !current.connected;
    const bool mode_changed = current.mode != previous.mode;
    const bool armed_changed = current.armed != previous.armed;
    if (lost || armed_changed || mode_changed) {
      ++revision;
    }
    if (lost || armed_changed || (land_only_in_offboard && current.mode != "OFFBOARD")) {
      ++land_invalidations;
    }
    // Entering OFFBOARD and arming are expected during an explicit transition.
    if (lost || (previous.armed && !current.armed) || (mode_changed && current.mode != "OFFBOARD")) {
      transition_interrupted = true;
    }
  }
};

class CommandGuard
{
public:
  explicit CommandGuard(std::atomic<bool> & busy)
  : busy_(busy), acquired_(!busy.exchange(true)) {}

  CommandGuard(const CommandGuard &) = delete;
  CommandGuard & operator=(const CommandGuard &) = delete;

  ~CommandGuard()
  {
    if (acquired_) {
      busy_.store(false);
    }
  }

  explicit operator bool() const { return acquired_; }

private:
  std::atomic<bool> & busy_;
  const bool acquired_;
};

}  // namespace clover_core
