#include <gtest/gtest.h>

#include "vision_timing.hpp"

namespace clover_core
{

TEST(VisionTiming, FreshnessIncludesBothEndpoints)
{
  constexpr std::int64_t now = 10'000'000'000;
  EXPECT_FALSE(fresh_vision_stamp(0, now));
  EXPECT_FALSE(fresh_vision_stamp(1, 0));
  EXPECT_FALSE(fresh_vision_stamp(now - 300'000'001, now));
  EXPECT_TRUE(fresh_vision_stamp(now - 300'000'000, now));
  EXPECT_TRUE(fresh_vision_stamp(now, now));
  EXPECT_TRUE(fresh_vision_stamp(now + 50'000'000, now));
  EXPECT_FALSE(fresh_vision_stamp(now + 50'000'001, now));
  EXPECT_FALSE(fresh_vision_stamp(100'000'000'000, now));
}

TEST(VisionTiming, NeverIntegrateDuplicatesOrZeroMicroseconds)
{
  EXPECT_EQ(flow_interval(-1), FlowInterval::ignore);
  EXPECT_EQ(flow_interval(0), FlowInterval::ignore);
  EXPECT_EQ(flow_interval(999), FlowInterval::ignore);
  EXPECT_EQ(flow_interval(1'000), FlowInterval::integrate);
  EXPECT_EQ(flow_interval(33'333'333), FlowInterval::integrate);
  EXPECT_EQ(flow_interval(100'000'000), FlowInterval::integrate);
  EXPECT_EQ(flow_interval(100'000'001), FlowInterval::restart);
}

TEST(VisionTiming, OnlyClockRollbackInvalidatesHistory)
{
  VisionClock clock;
  EXPECT_FALSE(clock.rewound(100'000'000'000));
  EXPECT_FALSE(clock.rewound(100'000'000'000));
  EXPECT_TRUE(clock.rewound(10'000'000'000));
  EXPECT_FALSE(clock.rewound(10'000'000'001));
  EXPECT_TRUE(clock.rewound(0));
  EXPECT_FALSE(clock.rewound(1));
}

}  // namespace clover_core
