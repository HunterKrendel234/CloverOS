#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>

namespace clover_core
{

// Use the nearest capture period, independent of when the executor runs the callback.
class CameraCadence
{
public:
  bool due(int64_t stamp_ns, double fps)
  {
    const int64_t period = std::llround(1e9 / fps);
    if (!last_stamp_ || stamp_ns < *last_stamp_) {
      last_stamp_ = stamp_ns;
      next_ = stamp_ns + period;
      return true;
    }
    // Round to the nearest input frame. Half of a 5 Hz *output* period would
    // schedule the second HD image 100 ms early on a 40 Hz input stream.
    const auto half_frame = std::min(stamp_ns - *last_stamp_, period) / 2;
    last_stamp_ = stamp_ns;
    const auto delta = stamp_ns - next_ + half_frame;
    if (delta < 0) {
      return false;
    }
    // Skip any missed periods after a gap without emitting a catch-up burst.
    next_ += (delta / period + 1) * period;
    return true;
  }

private:
  std::optional<int64_t> last_stamp_;
  int64_t next_{};
};

}  // namespace clover_core
