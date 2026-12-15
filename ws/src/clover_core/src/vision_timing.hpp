#pragma once

#include <cstdint>

namespace clover_core
{

// Keep the IMU and vision acceptance window in integer nanoseconds. In particular,
// 300000000 * 1e-9 can compare greater than 0.3 in floating point.
inline constexpr std::int64_t max_vision_age_ns = 300'000'000;

constexpr bool fresh_vision_stamp(std::int64_t stamp_ns, std::int64_t now_ns)
{
  const auto age_ns = now_ns - stamp_ns;
  return now_ns > 0 && stamp_ns > 0 && age_ns >= -50'000'000 && age_ns <= max_vision_age_ns;
}

enum class FlowInterval {ignore, integrate, restart};

constexpr FlowInterval flow_interval(std::int64_t elapsed_ns)
{
  // MAVLink encodes the interval in whole microseconds.
  if (elapsed_ns < 1'000) {
    return FlowInterval::ignore;
  }
  return elapsed_ns > 100'000'000 ? FlowInterval::restart : FlowInterval::integrate;
}

class VisionClock
{
public:
  // Observe the ROS clock, not the ordering of delayed sensor messages.
  bool rewound(std::int64_t now_ns)
  {
    const bool reset = now_ns < previous_ns_;
    previous_ns_ = now_ns;
    return reset;
  }

private:
  std::int64_t previous_ns_{0};
};

}  // namespace clover_core
