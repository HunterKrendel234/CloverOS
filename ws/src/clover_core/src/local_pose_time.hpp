#pragma once

#include "height_guard.hpp"

namespace clover_core
{

// LOCAL_POSITION_NED time_boot_ms resolves one millisecond. If a local pose
// arrives within one tick of its stamp, defer processing once. Never modify
// either stamp or the guard's freshness rule, even if the clock stalls.
template<typename Clock, typename Wait>
HeightGuard::Time local_pose_time(int64_t stamp, Clock read, Wait wait)
{
  using namespace std::chrono;
  const auto arrival = read();
  if (arrival.ros > 0 && stamp > arrival.ros &&
    stamp - arrival.ros <= duration_cast<nanoseconds>(milliseconds(1)).count())
  {
    wait(nanoseconds(stamp - arrival.ros));
    return read();
  }
  return arrival;
}

}  // namespace clover_core
