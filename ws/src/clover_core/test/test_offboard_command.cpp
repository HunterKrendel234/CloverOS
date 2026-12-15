#include <gtest/gtest.h>

#include <atomic>
#include <stdexcept>

#include "offboard_command.hpp"

namespace clover_core
{

TEST(OffboardCommand, NormalTransitionSurvivesFreshHeartbeats)
{
  CommandHistory history;
  mavros_msgs::msg::State manual;
  manual.connected = true;
  manual.mode = "MANUAL";
  auto offboard = manual;
  offboard.mode = "OFFBOARD";
  auto armed = offboard;
  armed.armed = true;
  history.observe(manual, manual, false, false);
  EXPECT_EQ(history.revision, 0u);
  EXPECT_EQ(history.land_invalidations, 0u);
  history.observe(manual, offboard, false, true);
  history.observe(offboard, armed, false, true);
  history.observe(armed, armed, false, true);
  EXPECT_FALSE(history.transition_interrupted);
  EXPECT_EQ(history.revision, 2u);
}

TEST(OffboardCommand, InterruptionsRemainVisibleAfterRecovery)
{
  mavros_msgs::msg::State initial;
  initial.connected = true;
  initial.mode = "OFFBOARD";
  initial.armed = true;
  auto disarmed = initial;
  disarmed.armed = false;
  auto lost = initial;
  lost.connected = false;
  auto pilot = initial;
  pilot.mode = "POSCTL";
  for (const auto & state : {disarmed, lost, pilot, initial}) {
    CommandHistory history;
    const bool stale = state == initial;
    history.observe(initial, state, stale, true);
    // The telemetry update alone must veto dispatch, even if handle_state
    // has not yet acquired the control mutex to stop the pending transition.
    EXPECT_TRUE(history.transition_interrupted);
    history.observe(state, initial, false, true);
    EXPECT_TRUE(history.transition_interrupted);
    EXPECT_NE(history.revision, 0u);
    EXPECT_NE(history.land_invalidations, 0u);
  }
}

TEST(OffboardCommand, RejectedCallsDoNotReleaseTheOwner)
{
  std::atomic<bool> busy{false};
  {
    const CommandGuard owner(busy);
    ASSERT_TRUE(owner);
    {
      const CommandGuard rejected(busy);
      EXPECT_FALSE(rejected);
    }
    EXPECT_TRUE(busy.load());
    const CommandGuard third(busy);
    EXPECT_FALSE(third);
  }
  EXPECT_FALSE(busy.load());
  const CommandGuard next(busy);
  EXPECT_TRUE(next);
}

TEST(OffboardCommand, OwnerReleasesOnException)
{
  std::atomic<bool> busy{false};
  EXPECT_THROW(
    {
      const CommandGuard owner(busy);
      EXPECT_TRUE(owner);
      throw std::runtime_error("timeout");
    }, std::runtime_error);
  EXPECT_FALSE(busy.load());
  const CommandGuard next(busy);
  EXPECT_TRUE(next);
}

}  // namespace clover_core
