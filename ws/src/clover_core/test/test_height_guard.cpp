#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include "height_guard.hpp"
#include "local_pose_time.hpp"

namespace clover_core
{
namespace
{
using namespace std::chrono_literals;
using G = HeightGuard;

G::Time time_at(int ms)
{
  const auto elapsed = 30s + std::chrono::milliseconds(ms);
  return {G::Clock::time_point{} + elapsed, std::chrono::nanoseconds(elapsed).count()};
}

Px4Odometry odom(int ms, double z = .08, uint8_t count = 0, double vz = 0, double variance = .0025)
{
  return {static_cast<uint64_t>(10000 + ms) * 1000, z, vz, count, variance};
}

void sample(G & g, int ms, double z = .08, double r = .08, uint8_t count = 0,
  double variance = .0025, bool echo = true)
{
  const auto t = time_at(ms);
  g.local(t, t.ros, z);
  g.range(t, t.ros, r);
  if (echo) g.echo(t, t.ros, {static_cast<uint32_t>(10000 + ms), r});
  g.odometry(t, t.ros, odom(ms, z, count, 0, variance));
}

G ready()
{
  G g;
  for (int i = 0; i <= 2000; i += 100) sample(g, i);
  EXPECT_EQ(g.problem(time_at(2000), true), nullptr);
  return g;
}

void floor_sample(G & g, int ms, double z, double r, double vz, uint8_t count = 0,
  double variance = .0025, double xy = .008)
{
  auto t = time_at(ms);
  const auto boot = static_cast<uint32_t>(10000 + ms);
  g.local(t, t.ros, z);
  g.range(t, t.ros, r);
  g.echo(t, t.ros, {boot, r < .05 ? 0. : r});
  g.odometry(t, t.ros, {uint64_t(boot) * 1000, z, vz, count, variance,
    .25, .50, 0, 0, 0, 0, 1, xy, xy}, true, true);
}

G floor_session()
{
  G g;
  g.near_takeoff(true);
  for (int i = 0; i <= 2000; i += 100) floor_sample(g, i, .10, .01, 0.);
  EXPECT_EQ(g.problem(time_at(2000), true), nullptr);
  g.begin_floor();
  g.position_stream(true);
  g.floor_target(.6);
  floor_sample(g, 2100, .11, .02, .2);
  floor_sample(g, 2200, .14, .05, .4);
  floor_sample(g, 2300, .18, .09, .4);
  floor_sample(g, 2400, .21, .12, .2);
  floor_sample(g, 2500, .22, .13, 0.);
  EXPECT_FALSE(g.faulted());
  return g;
}

TEST(HeightGuard, NearStartNeedsFreshQualifiedGroundAndReceipt)
{
  for (int variant = 0; variant < 6; ++variant) {
    G g;
    g.near_takeoff(variant != 0);
    for (int i = 0; i <= 2100; i += 100) {
      floor_sample(g, i, variant == 1 ? -.62 : .10, variant == 2 ? 0. : .01,
        variant == 3 ? .5 : 0., 0, variant == 4 ? .02 : .0025);
    }
    if (variant == 5) g.echo(time_at(2110), time_at(2110).ros, {12110, .30});
    EXPECT_NE(g.problem(time_at(2110), true), nullptr);
  }
}

TEST(HeightGuard, FloorRequiresConfirmationAndLatchesUnexplainedResets)
{
  for (int variant = 0; variant < 6; ++variant) {
    auto g = floor_session();
    ASSERT_TRUE(g.floor_active());
    EXPECT_NEAR(g.floor_error(), .48, .001);
    EXPECT_DOUBLE_EQ(g.floor_velocity(.5), .5);
    const auto t = time_at(2600);
    if (variant == 0) floor_sample(g, 2600, .22, .13, 0., 1);
    if (variant == 1) floor_sample(g, 2600, .22, .13, 0., 2);
    if (variant == 2) g.range(t, t.ros, .01);
    if (variant == 3) g.echo(t, t.ros, {12600, .8});
    if (variant == 4) g.local(t, t.ros, -2.);
    if (variant == 5) floor_sample(g, 2900, .22, .13, 0.);
    EXPECT_TRUE(g.faulted()) << variant;
    EXPECT_DOUBLE_EQ(g.floor_velocity(.5), 0.);
    g.end();
    EXPECT_FALSE(g.floor_active());
    EXPECT_DOUBLE_EQ(g.floor_velocity(.5), 0.);
    for (int i = 3000; i <= 6000; i += 100) floor_sample(g, i, .10, .01, 0.);
    EXPECT_TRUE(g.faulted());
  }
}

TEST(HeightGuard, FloorRetainsVerifiedVisionWhileClimbing)
{
  auto g = floor_session();
  const auto before = time_at(2500);
  g.solution(before, before.ros, {12500000, 0x16f});
  const auto error = g.floor_error();
  for (int ms = 2550; ms <= 2700; ms += 50) {
    auto t = time_at(ms);
    g.vision(t, {t.ros, .25, .50, .22, 0.});
    floor_sample(g, ms, .22, .13, 0., 2, .0025, .005);
    if (ms == 2550) ASSERT_TRUE(g.verifying());
    if (ms == 2600) g.solution(t, t.ros, {12600000, 0x37f});
  }
  EXPECT_EQ(g.alignments(), 1u);
  EXPECT_FALSE(g.verifying());
  EXPECT_FALSE(g.faulted());
  EXPECT_DOUBLE_EQ(g.floor_error(), error);
}

TEST(HeightGuard, StationaryReflectorCanStopAfterMotionAndStayStill)
{
  auto g = floor_session();
  ASSERT_TRUE(g.floor_active());
  g.floor_target(g.floor_travel());
  for (int ms = 2600; ms <= 32600; ms += 100) {
    EXPECT_NEAR(g.floor_velocity(.5), 0., 1e-6);
    floor_sample(g, ms, .22, .13, 0.);
    ASSERT_FALSE(g.faulted()) << ms;
  }
  g.floor_target(.6);
  for (int ms = 32700; ms <= 33200 && !g.faulted(); ms += 100) {
    g.floor_velocity(.5);
    floor_sample(g, ms, .22, .13, 0.);
  }
  EXPECT_TRUE(g.faulted());
}

TEST(HeightGuard, VelocityReversalCanStayInOneMillimetreButCannotStallIndefinitely)
{
  auto g = floor_session();
  ASSERT_TRUE(g.floor_active());
  // A diagonal leg can have nonzero requested vertical speed while the
  // measured vertical velocity crosses zero with no resolvable movement.
  for (int ms = 2600; ms <= 3100; ms += 100) {
    EXPECT_DOUBLE_EQ(g.floor_velocity(.08), .08);
    floor_sample(g, ms, .22, .13, (ms - 3000) * .00002);
    ASSERT_FALSE(g.faulted());
  }
  for (int ms = 3200; ms <= 4100 && !g.faulted(); ms += 100) {
    g.floor_velocity(.08);
    floor_sample(g, ms, .22, .13, 0.);
  }
  EXPECT_TRUE(g.faulted());
  EXPECT_DOUBLE_EQ(g.floor_velocity(.08), 0.);
}

TEST(HeightGuard, LocalPoseWaitsForItsRealStampOnlyOnce)
{
  for (const int64_t delta : {-1, 0, 1, 900000, 1000000, 1000001, 100000000}) {
    auto arrival = time_at(2040);
    auto stamp = arrival.ros + delta;
    int calls = 0;
    auto t = local_pose_time(stamp, [&]() {return arrival;},
      [&](std::chrono::nanoseconds d) {
        ++calls;
        EXPECT_EQ(d.count(), delta);
        arrival.ros += d.count();
        arrival.tick += d;
      });
    EXPECT_EQ(calls, int(delta > 0 && delta <= 1000000));
    auto g = ready();
    g.local(t, stamp, .08);
    EXPECT_EQ(g.problem(t, true) == nullptr, delta <= 1000000);
  }
}

TEST(HeightGuard, DeferredPoseCannotHideClockFaultReplayOrVerticalReset)
{
  for (const int advance : {-1, 0, 1, 400}) {
    auto g = ready();
    g.begin();
    g.position_stream(true);
    auto arrival = time_at(2040);
    const auto stamp = arrival.ros + 900000;
    int calls = 0;
    auto t = local_pose_time(stamp, [&]() {return arrival;},
      [&](auto) {++calls; arrival = time_at(2040 + advance);});
    EXPECT_EQ(calls, 1);
    g.local(t, stamp, advance == 1 ? -2.0 : .08);
    EXPECT_TRUE(g.faulted());
    EXPECT_NE(g.problem(t, false), nullptr);
  }
  auto g = ready();
  g.begin();
  auto t = time_at(2041);
  g.local(t, t.ros, .08);
  g.local(t, t.ros, .08);
  EXPECT_TRUE(g.faulted());
}

TEST(HeightGuard, GroundReportsFirstResetWithoutShorteningRecovery)
{
  auto g = ready();
  const auto t = time_at(2010);
  g.odometry(t, t.ros, odom(2010, .08, 0, 0, 0));
  g.local(time_at(2020), 0, .08);
  EXPECT_STREQ(g.problem(t, true), "missing or stale primary range");
  EXPECT_STREQ(g.diagnostic(time_at(2030), true), "invalid PX4 odometry");
  EXPECT_STREQ(g.diagnostic(time_at(2361), true), "missing or stale primary range");
  EXPECT_STREQ(g.diagnostic({time_at(2361).tick, t.ros}, true),
    "missing or stale primary range");
  for (int i = 2400; i < 4400; i += 100) {
    sample(g, i);
    EXPECT_STREQ(g.diagnostic(time_at(i), true), "waiting for continuous ground height");
  }
  sample(g, 4400);
  EXPECT_EQ(g.diagnostic(time_at(4400), true), nullptr);
}

TEST(HeightGuard, RepeatedGroundOnlySamplesRefreshTheCause)
{
  G g;
  for (int i = 0; i <= 500; i += 100) {
    g.invalidate("near-only rangefinder sample", time_at(i));
    EXPECT_STREQ(g.diagnostic(time_at(i + 90), true), "near-only rangefinder sample");
  }
  EXPECT_STREQ(g.diagnostic(time_at(851), true), "missing or stale primary range");
}

TEST(HeightGuard, GroundIdentifiesEachInterruptedStream)
{
  const auto t = time_at(2351);
  auto pose = ready();
  pose.local(t, t.ros, .08);
  EXPECT_STREQ(pose.diagnostic(t, true), "local pose gap or replay");

  auto range = ready();
  range.range(t, t.ros, .08);
  EXPECT_STREQ(range.diagnostic(t, true), "primary range gap or replay");

  // Isolate local delivery gaps while the independent FCU clocks advance normally.
  auto echo = ready();
  echo.echo(t, t.ros, {12100, .08});
  EXPECT_STREQ(echo.diagnostic(t, true), "PX4 DISTANCE_SENSOR gap or replay");

  auto odometry = ready();
  odometry.odometry(t, t.ros, odom(2100));
  EXPECT_STREQ(odometry.diagnostic(t, true), "PX4 ODOMETRY gap or replay");
}

TEST(HeightGuard, LocalResetEnuPairBeforeAndDuringCommand)
{
  for (bool active : {false, true}) {
    G g;
    const auto t = time_at(100);
    g.range(t, t.ros, .09);
    g.local(t, t.ros, 2.5);
    if (active) g.begin();
    const auto after = time_at(200);
    g.local(after, after.ros, .1);
    EXPECT_STREQ(g.diagnostic(after, !active), "local Z or pose time discontinuity");
    EXPECT_EQ(g.faulted(), active);
    sample(g, 220);
    if (active) {
      EXPECT_STREQ(g.diagnostic(time_at(220), false), "local Z or pose time discontinuity");
    } else {
      EXPECT_STREQ(g.diagnostic(time_at(220), true), "waiting for continuous ground height");
    }
  }
}

TEST(HeightGuard, GroundNeedsContinuousEvidenceOnAllClocks)
{
  G g;
  for (int i = 0; i < 2000; i += 100) sample(g, i);
  EXPECT_NE(g.problem(time_at(1999), true), nullptr);
  sample(g, 2000);
  EXPECT_EQ(g.problem(time_at(2000), true), nullptr);
  EXPECT_NE(g.problem(time_at(2351), true), nullptr);
  EXPECT_NE(g.problem({time_at(2400).tick, time_at(2000).ros}, true), nullptr);
  EXPECT_NE(g.problem({time_at(2000).tick, time_at(1999).ros}, true), nullptr);
  sample(g, 2500);
  EXPECT_NE(g.problem(time_at(2500), true), nullptr);
  for (int i = 2600; i <= 4500; i += 100) sample(g, i);
  EXPECT_EQ(g.problem(time_at(4500), true), nullptr);
}

TEST(HeightGuard, RejectsNearOnlyBarometerUncertaintyAndMissingFcuEvidence)
{
  for (int variant = 0; variant < 5; ++variant) {
    G g;
    for (int i = 0; i <= 3000; i += 100) {
      sample(g, i, variant == 1 ? 3.47236 : .08,
        variant == 0 ? .03 : .08, 0, variant == 2 ? .08 : .0025, variant != 3);
      if (variant == 4 && i % 500 == 0) g.invalidate("near");
    }
    EXPECT_NE(g.problem(time_at(3000), true), nullptr) << variant;
  }
}

TEST(HeightGuard, InvalidateDuringWaitEvenWhenTheFeedReturnsBeforeCommit)
{
  auto g = ready();
  const auto revision = g.revision();
  sample(g, 2100, .08, .08, 1);
  EXPECT_NE(revision, g.revision());
  EXPECT_NE(g.problem(time_at(2100), true), nullptr);
  for (int i = 2200; i <= 4300; i += 100) sample(g, i, .08, .08, 1);
  EXPECT_EQ(g.problem(time_at(4300), true), nullptr);
}

TEST(HeightGuard, EitherSignAndCounterRolloverLatchUntilConnectedDisarm)
{
  for (const auto delta : {4.582596, -4.582596, .969161, .0}) {
    G g;
    sample(g, 100, 4.645487, .08, 255);
    ASSERT_EQ(g.problem(time_at(100), false), nullptr);
    g.begin();
    const auto t = time_at(200);
    g.odometry(t, t.ros, odom(200, 4.645487 - delta, 0));
    ASSERT_TRUE(g.faulted());
    g.end();
    g.state(true, true, false, false);
    g.state(false, false, true, true);
    for (int i = 300; i <= 3000; i += 100) sample(g, i);
    EXPECT_NE(g.problem(time_at(3000), false), nullptr);
    g.state(false, true, false, false);
    EXPECT_NE(g.problem(time_at(3000), true), nullptr);
    for (int i = 3100; i <= 5200; i += 100) sample(g, i);
    EXPECT_EQ(g.problem(time_at(5200), true), nullptr);
  }
}

TEST(HeightGuard, NormalMotionIsDistinctFromDiscontinuity)
{
  G g;
  for (int ms = 100; ms <= 2000; ms += 100) {
    const auto t = time_at(ms);
    const double z = .08 + ms * .001;
    g.range(t, t.ros, z);
    g.echo(t, t.ros, {static_cast<uint32_t>(10000 + ms), z});
    g.odometry(t, t.ros, odom(ms, z, 0, 1.0));
    g.local(t, t.ros, z);
    ASSERT_EQ(g.problem(t, false), nullptr);
    g.begin();
  }
  g.odometry(time_at(2100), time_at(2100).ros, odom(2100, .08, 0, 1.0));
  EXPECT_TRUE(g.faulted());
}

TEST(HeightGuard, DoesNotRecoverInFlightFromHiddenGapsInvalidOrReplayedSamples)
{
  for (int variant = 0; variant < 8; ++variant) {
    auto g = ready();
    g.begin();
    const auto t = time_at(2100);
    switch (variant) {
      case 0: g.range(t, t.ros, NAN); break;
      case 1: g.local(t, t.ros, 4.645); break;
      case 2: g.echo(t, t.ros, {12000, .08}); break;
      case 3: g.odometry(t, t.ros, odom(2000)); break;
      case 4: g.range(t, t.ros + 1, .08); break;
      case 5: g.invalidate("near"); break;
      case 6: sample(g, 2400); break;
      case 7: g.state(true, false, true, false); break;
    }
    EXPECT_TRUE(g.faulted()) << variant;
    sample(g, variant == 6 ? 2500 : 2200);
    EXPECT_TRUE(g.faulted()) << variant;
    EXPECT_NE(g.problem(time_at(2500), false), nullptr);
  }
}

TEST(HeightGuard, MovingOutOfTheGroundWindowDoesNotInvalidateAnArmedTfWait)
{
  auto g = ready();
  const auto revision = g.revision();
  const auto session = g.start_revision();
  g.begin();
  sample(g, 2100, .13, .13);
  EXPECT_EQ(g.problem(time_at(2100), false), nullptr);
  EXPECT_NE(g.problem(time_at(2100), true), nullptr);
  EXPECT_EQ(revision, g.revision());
  EXPECT_NE(session, g.start_revision());
}

TEST(HeightGuard, AsynchronousFlightStreamsWithIndependentRates)
{
  auto g = ready();
  g.begin();
  // Interleave ODOMETRY at about 30 Hz, pose at 20 Hz and range at 10 Hz.
  for (int i = 1; i <= 3500; ++i) {
    const auto t = time_at(2000 + i);
    const double z = .08 + 0.0005 * i;
    if (i % 33 == 0) g.odometry(t, t.ros, odom(2000 + i, z, 0, .5));
    if (i % 50 == 0) g.local(t, t.ros, z);
    if (i % 104 == 0) g.range(t, t.ros, z);
    if (i % 100 == 0) g.echo(t, t.ros, {static_cast<uint32_t>(12000 + i), z});
    ASSERT_EQ(g.problem(t, false), nullptr) << i;
  }
  const auto next = time_at(5510);
  g.echo(next, next.ros, {15510, 1.83});
  EXPECT_FALSE(g.faulted());
  g.odometry(time_at(5520), next.ros, odom(5520, 1.84, 1, .5));
  EXPECT_TRUE(g.faulted());
}
// Interleaved 5 Hz solution status and 20 Hz odometry. An absolute
// horizontal fix alone must never re-enable a position stream.
TEST(HeightGuard, CorroborateVisualReacquisitionAcrossBothArrivalOrders)
{
  for (int variant = 0; variant < 25; ++variant) {
    SCOPED_TRACE(variant);
    G g;
    auto packet = [](int ms, uint8_t counter) {
        return Px4Odometry{static_cast<uint64_t>(10000 + ms) * 1000, 0.8, 0, counter,
          0.0015, 0.25, 0.5, 0, 0, 0, 0, 1, 0.008, 0.008};
      };
    auto other = [&g](int ms) {
        const auto t = time_at(ms);
        g.local(t, t.ros, .8);
        g.range(t, t.ros, .8);
        g.echo(t, t.ros, {static_cast<uint32_t>(10000 + ms), .8});
      };
    auto status = [&g](int ms, uint16_t flags) {
        const auto t = time_at(ms);
        g.solution(t, t.ros, {static_cast<uint64_t>(10000 + ms) * 1000, flags});
      };
    const auto t0 = time_at(100);
    const auto t = time_at(200);
    auto prev = packet(100, 255);
    g.odometry(t0, t0.ros, prev);
    other(100);
    status(100, variant == 12 ? 0x37f : 0x16f);
    g.begin();
    g.position_stream(variant != 10);
    if (variant == 1) status(175, 0x37f);
    if (variant != 2) {
      g.vision(t, {t.ros, variant == 14 ? 1.0 : 0.25, .5, .8, 0});
    }
    auto after = packet(200, 1);
    after.var_x = after.var_y = .005;
    after.x -= .062;
    after.y -= .042;
    after.yaw -= .0037;
    if (variant == 3) after.z -= 4.582596;
    if (variant == 4) after.reset_counter = 2;
    if (variant == 5) after.reset_counter = 0;
    if (variant == 6) after.variance = .01;
    if (variant == 7) after.var_x = .008;
    if (variant == 8) after.yaw = .25;
    if (variant == 9) after.x = 2;
    const auto revision = g.revision();
    g.odometry(t, t.ros, after, variant != 11);
    if (variant < 2) {
      ASSERT_TRUE(g.verifying());
      EXPECT_NE(g.revision(), revision);
    }
    const auto trial_revision = g.revision();
    const auto conflict = time_at(215);
    switch (variant) {
      case 18: g.range(conflict, conflict.ros, 2.4); break;
      case 19: g.echo(conflict, conflict.ros, {10215, 2.4}); break;
      case 20: g.local(conflict, conflict.ros, .88); break;
      case 21: g.vision(conflict, {conflict.ros, 3.0, .5, .8, 0}); break;
      case 22:
        g.cancel();
        g.end();
        break;
      default: break;
    }
    if (variant >= 18 && variant <= 22) EXPECT_TRUE(g.faulted());
    if (variant != 1 && variant != 13) status(230, variant == 15 ? 0x10 : 0x37f);
    for (int ms = 250; ms <= 600; ms += 50) {
      const auto now = time_at(ms);
      after.time_usec = static_cast<uint64_t>(10000 + ms) * 1000;
      if (variant == 16 && ms == 250) after.z += .06;
      if (variant == 23 && ms <= 300) after.z += .025;
      if (variant != 17) g.vision(now, {now.ros, .25, .5, .8, 0});
      g.odometry(now, now.ros, after, variant != 24);
      other(ms);
      if (variant == 17 && ms == 300) {
        EXPECT_TRUE(g.verifying());
        EXPECT_EQ(g.alignments(), 0u);
      }
    }
    ASSERT_FALSE(g.verifying());
    EXPECT_EQ(g.faulted(), variant >= 2);
    EXPECT_EQ(g.alignments(), variant < 2 ? 1u : 0u);
    if (variant < 2) EXPECT_NE(g.revision(), trial_revision);
  }
}

TEST(HeightGuard, ReacquisitionNeedsAnotherHealthyStatusEdge)
{
  for (bool restore : {false, true}) {
    G g;
    auto packet = [&g](int ms, uint8_t count, double variance) {
        const auto t = time_at(ms);
        g.local(t, t.ros, .8);
        g.range(t, t.ros, .8);
        g.echo(t, t.ros, {static_cast<uint32_t>(10000 + ms), .8});
        g.vision(t, {t.ros, .25, .5, .8, 0});
        const auto us = static_cast<uint64_t>(10000 + ms) * 1000;
        g.odometry(t, t.ros, {us, .8, 0, count, .0015, .25, .5, 0, 0, 0, 0, 1,
          variance, variance}, true);
      };
    auto status = [&g](int ms, uint16_t flags) {
        const auto t = time_at(ms);
        g.solution(t, t.ros, {static_cast<uint64_t>(10000 + ms) * 1000, flags});
      };
    status(100, 0x16f);
    packet(100, 10, .008);
    g.begin();
    g.position_stream(true);
    packet(150, 12, .005);
    packet(200, 12, .005);
    packet(250, 12, .005);
    ASSERT_TRUE(g.verifying());
    status(300, 0x37f);
    ASSERT_EQ(g.alignments(), 1u);
    status(500, restore ? 0x16f : 0x37f);
    packet(500, 12, .008);
    packet(550, 14, .005);
    packet(600, 14, .005);
    packet(650, 14, .005);
    status(700, 0x37f);
    EXPECT_EQ(g.alignments(), restore ? 2u : 1u);
    EXPECT_EQ(g.faulted(), !restore);
    EXPECT_FALSE(g.verifying());
  }
}
}  // namespace
}  // namespace clover_core
