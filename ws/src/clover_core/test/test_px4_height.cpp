#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numbers>
#include <string>
#include <vector>

#include "px4_height.hpp"

namespace clover_core
{
namespace
{

// Payload words have the same layout as mavros_msgs/Mavlink on little-endian ARM64.
struct Packet
{
  static constexpr uint8_t MAVLINK_V20 = 253, FRAMING_OK = 1;
  uint32_t msgid;
  uint8_t len;
  std::vector<uint64_t> payload64;
  uint8_t magic{MAVLINK_V20}, framing_status{FRAMING_OK}, sysid{1}, compid{1};
  struct Header {std::string frame_id{"ep:1000"};} header{};

  template<typename T>
  void put(std::size_t offset, T value)
  {
    ASSERT_LE(offset + sizeof(value), payload64.size() * sizeof(uint64_t));
    auto * bytes = reinterpret_cast<unsigned char *>(payload64.data());
    std::memcpy(bytes + offset, &value, sizeof(value));
  }
};

Packet odometry()
{
  Packet packet{331, 232, std::vector<uint64_t>(29)};
  packet.payload64[0] = 0x100000001ULL;
  packet.payload64[2] = 0x3f800000bfa00000ULL;   // Down -1.25, quaternion w = 1
  packet.payload64[5] = 0x3f00000000000000ULL;   // body Down 0.5
  packet.put(104, 0.0025f);
  packet.payload64[28] = 0x08ff0c0100000000ULL;  // NED, FRD, count 255, autopilot
  return packet;
}

Packet range()
{
  return Packet{132, 14, {0x0190000000010001ULL, 0x0000011900000008ULL}};
}

Packet solution()
{
  return Packet{230, 42, {0x100000001ULL, 0, 0, 0, 0, 0x037f}};
}

TEST(Px4Height, ConvertsNedToEnuAndPreservesCounterRollover)
{
  auto packet = odometry();
  const auto sample = decode_px4_odometry(packet);
  ASSERT_TRUE(sample);
  EXPECT_EQ(sample->time_usec, 0x100000001ULL);
  EXPECT_DOUBLE_EQ(sample->z, 1.25);
  EXPECT_DOUBLE_EQ(sample->vz, -0.5);
  EXPECT_EQ(sample->reset_counter, 255);
  packet.put<uint8_t>(230, 0);
  const auto next = decode_px4_odometry(packet);
  ASSERT_TRUE(next);
  EXPECT_EQ(next->reset_counter, 0);
}

TEST(Px4Height, ProjectsAllThreeFrdVelocityComponents)
{
  auto packet = odometry();
  packet.put(20, 0.70710678f);
  packet.put(24, 0.70710678f);  // roll +90, body Right points Down
  packet.put(36, 1.0f);
  packet.put(40, 2.0f);
  const auto roll = decode_px4_odometry(packet);
  ASSERT_TRUE(roll);
  EXPECT_DOUBLE_EQ(roll->vz, -2.0);
  packet.put(24, 0.0f);
  packet.put(28, 0.70710678f);  // pitch +90, body Forward points Up
  const auto pitch = decode_px4_odometry(packet);
  ASSERT_TRUE(pitch);
  EXPECT_DOUBLE_EQ(pitch->vz, 1.0);
  EXPECT_TRUE(std::isnan(pitch->yaw));  // no horizontal projection of Forward
  EXPECT_DOUBLE_EQ(pitch->cos_tilt, 0.0);
}

TEST(Px4Height, OrdersEnuCoordinatesVariancesAndHeading)
{
  auto packet = odometry();
  packet.put(8, 3.25f);    // North
  packet.put(12, -2.0f);   // East
  packet.put(36, 1.0f);
  packet.put(40, -2.0f);
  packet.put(56, 0.25f);  // gyro Down
  packet.put(60, 0.125f);
  packet.put(84, 0.0625f);
  const auto north = decode_px4_odometry(packet);
  ASSERT_TRUE(north);
  EXPECT_DOUBLE_EQ(north->x, -2.0);
  EXPECT_DOUBLE_EQ(north->y, 3.25);
  EXPECT_DOUBLE_EQ(north->vx, -2.0);
  EXPECT_DOUBLE_EQ(north->vy, 1.0);
  EXPECT_DOUBLE_EQ(north->var_x, 0.0625);
  EXPECT_DOUBLE_EQ(north->var_y, 0.125);
  EXPECT_DOUBLE_EQ(north->variance, 0.0025f);
  EXPECT_DOUBLE_EQ(north->yaw, std::numbers::pi / 2);
  EXPECT_DOUBLE_EQ(north->yaw_rate, -0.25);
  EXPECT_DOUBLE_EQ(north->cos_tilt, 1.0);
  packet.put(20, 0.70710678f);
  packet.put(32, 0.70710678f);  // facing East
  const auto east = decode_px4_odometry(packet);
  ASSERT_TRUE(east);
  EXPECT_DOUBLE_EQ(east->yaw, 0.0);
  EXPECT_DOUBLE_EQ(east->vx, 1.0);
  EXPECT_DOUBLE_EQ(east->vy, 2.0);
}

TEST(Px4Height, ProjectsTiltedBodyRatesAndVelocity)
{
  // q = (1,2,3,4) / sqrt(30). Rows of R(FRD->NED) are
  // (-20,4,22), (20,-10,20), (10,28,4), all divided by 30.
  for (const float sign : {-1.0f, 1.0f}) {
    auto packet = odometry();
    for (unsigned i = 0; i < 4; ++i) {
      packet.put(20 + 4 * i, sign * (i + 1) / std::sqrt(30.0f));
    }
    packet.put(36, 1.0f);
    packet.put(40, 2.0f);
    packet.put(44, -3.0f);
    packet.put(48, 0.5f);
    packet.put(52, -1.0f);
    packet.put(56, 2.0f);
    const auto sample = decode_px4_odometry(packet);
    ASSERT_TRUE(sample);
    EXPECT_NEAR(sample->vx, -2.0, 1e-6);
    EXPECT_NEAR(sample->vy, -2.6, 1e-6);
    EXPECT_NEAR(sample->vz, -1.8, 1e-6);
    EXPECT_NEAR(sample->yaw, -std::numbers::pi / 4, 1e-6);
    EXPECT_NEAR(sample->yaw_rate, 0.5, 1e-6);
    EXPECT_NEAR(sample->cos_tilt, 2.0 / 15, 1e-6);
  }
}

TEST(Px4Height, MissingAuxiliaryFieldsCannotImplyAValidHorizontalEstimate)
{
  const Px4Odometry height_only{123, 0.3, 0.0, 2, 0.001};
  for (const auto value : {height_only.x, height_only.y, height_only.vx, height_only.vy,
      height_only.yaw, height_only.yaw_rate, height_only.cos_tilt, height_only.var_x,
      height_only.var_y})
  {
    EXPECT_TRUE(std::isnan(value));
  }
  for (const float invalid : {std::numeric_limits<float>::quiet_NaN(),
      std::numeric_limits<float>::infinity()})
  {
    for (const auto offset : {8, 12, 48, 52, 56, 84}) {
      auto packet = odometry();
      packet.put(84, 0.01f);
      packet.put(offset, invalid);
      const auto sample = decode_px4_odometry(packet);
      ASSERT_TRUE(sample);
      EXPECT_DOUBLE_EQ(sample->z, 1.25);
      EXPECT_DOUBLE_EQ(sample->vz, -0.5);
      if (offset == 8) EXPECT_TRUE(std::isnan(sample->y));
      if (offset == 12) EXPECT_TRUE(std::isnan(sample->x));
      if (offset >= 48 && offset <= 56) EXPECT_TRUE(std::isnan(sample->yaw_rate));
      if (offset == 84) EXPECT_TRUE(std::isnan(sample->var_x));
    }
  }
  for (const auto value : {0.0f, -0.1f}) {
    auto packet = odometry();
    packet.put(60, value);
    packet.put(84, value);
    const auto sample = decode_px4_odometry(packet);
    ASSERT_TRUE(sample);
    EXPECT_TRUE(std::isnan(sample->var_x));
    EXPECT_TRUE(std::isnan(sample->var_y));
  }
}

TEST(Px4Height, PreservesEstimatorSolutionFlagsAndBootTime)
{
  auto packet = solution();
  for (const uint16_t flags : {0x016f, 0x037f, 0x033f, 0x0000}) {
    packet.put(40, flags);
    packet.put(36, std::numeric_limits<float>::quiet_NaN());  // unrelated accuracy
    const auto sample = decode_px4_solution(packet);
    ASSERT_TRUE(sample);
    EXPECT_EQ(sample->time_usec, 0x100000001ULL);
    EXPECT_EQ(sample->flags, flags);
  }
  packet.payload64[0] = 0;
  EXPECT_FALSE(decode_px4_solution(packet));
  packet = solution();
  packet.len = 41;
  EXPECT_FALSE(decode_px4_solution(packet));  // truncated validity flags
  packet.put<uint8_t>(40, 0x07);
  const auto short_sample = decode_px4_solution(packet);
  ASSERT_TRUE(short_sample);
  EXPECT_EQ(short_sample->flags, 0x07);  // never read stale padding at 41
  packet.len = 40;
  packet.payload64.resize(5);
  EXPECT_FALSE(decode_px4_solution(packet));
}

TEST(Px4Height, RejectsInvalidOdometryAndVisualLoopback)
{
  for (const auto offset : {16, 20, 24, 28, 32, 36, 40, 44, 60, 104}) {
    auto packet = odometry();
    packet.put(offset, std::numeric_limits<float>::quiet_NaN());
    EXPECT_FALSE(decode_px4_odometry(packet));
  }
  for (const auto offset : {228, 229, 231}) {
    auto packet = odometry();
    packet.put<uint8_t>(offset, 2);
    EXPECT_FALSE(decode_px4_odometry(packet));
  }
  auto packet = odometry();
  packet.put(20, 0.0f);
  EXPECT_FALSE(decode_px4_odometry(packet));
  packet.put(20, 2.0f);
  EXPECT_FALSE(decode_px4_odometry(packet));
  packet = odometry();
  packet.payload64[0] = 0;
  EXPECT_FALSE(decode_px4_odometry(packet));
  packet = odometry();
  packet.len = 233;
  packet.payload64.push_back(255);  // failed quality (-1)
  EXPECT_FALSE(decode_px4_odometry(packet));
  packet.put<uint8_t>(232, 100);
  EXPECT_TRUE(decode_px4_odometry(packet));
}

TEST(Px4Height, RequiresCorrectRouterEnvelopeAndPayloadLength)
{
  for (auto packet : {odometry(), range(), solution()}) {
    const auto decode = [](const Packet & p) {
        if (p.msgid == 230) return decode_px4_solution(p).has_value();
        return p.msgid == 331 ? decode_px4_odometry(p).has_value() : decode_px4_range(p).has_value();
      };
    ASSERT_TRUE(decode(packet));
    auto wrong = packet;
    wrong.header.frame_id = "ep:1001";
    EXPECT_FALSE(decode(wrong));
    wrong = packet;
    wrong.magic = 254;
    EXPECT_FALSE(decode(wrong));
    wrong = packet;
    wrong.framing_status = 2;
    EXPECT_FALSE(decode(wrong));
    wrong = packet;
    wrong.sysid = 2;
    EXPECT_FALSE(decode(wrong));
    wrong = packet;
    wrong.compid = 100;
    EXPECT_FALSE(decode(wrong));
    wrong = packet;
    wrong.payload64.pop_back();
    EXPECT_FALSE(decode(wrong));
    wrong = packet;
    wrong.payload64.push_back(0);
    EXPECT_FALSE(decode(wrong));
    for (unsigned len = 0; len < 256; ++len) {
      wrong = packet;
      wrong.len = static_cast<uint8_t>(len);
      wrong.payload64.resize((len + 7) / 8);
      const bool allowed = packet.msgid == 331 ? len >= 232 && len <= 233 :
        packet.msgid == 230 ? len == 42 : len >= 13 && len <= 39;
      EXPECT_EQ(decode(wrong), allowed) << "id=" << packet.msgid << ", len=" << len;
    }
  }
  EXPECT_FALSE(decode_px4_odometry(range()));
  EXPECT_FALSE(decode_px4_range(odometry()));
  EXPECT_FALSE(decode_px4_solution(odometry()));
  EXPECT_FALSE(decode_px4_solution(range()));
  EXPECT_FALSE(decode_px4_solution(solution(), 0, 0));
}

TEST(Px4Height, ProximityEchoRequiresOptInAndBothProfileLimits)
{
  auto packet = range();
  packet.put<uint16_t>(4, 4);
  packet.put<uint16_t>(6, 400);
  for (const auto cm : {0, 1, 3, 4, 5, 400, 401}) {
    packet.put<uint16_t>(8, cm);
    EXPECT_EQ(decode_px4_range(packet).has_value(), cm >= 5 && cm <= 400);
    auto sample = decode_px4_range(packet, 1, 1, true);
    EXPECT_EQ(sample.has_value(), cm <= 400);
    if (sample) EXPECT_DOUBLE_EQ(sample->range, cm / 100.);
  }
  packet.put<uint16_t>(8, 0);
  for (const auto lower : {0, 4, 5}) {
    for (const auto upper : {399, 400, 401}) {
      packet.put<uint16_t>(4, lower);
      packet.put<uint16_t>(6, upper);
      EXPECT_EQ(decode_px4_range(packet, 1, 1, true).has_value(), lower == 4 && upper == 400);
    }
  }
  packet.put<uint16_t>(4, 4);
  packet.put<uint16_t>(6, 400);
  packet.len = 39;
  packet.payload64.resize(5);
  packet.put<uint8_t>(38, 1);
  EXPECT_FALSE(decode_px4_range(packet, 1, 1, true));
}

TEST(Px4Height, AcceptsOnlyDownwardLaserFromInstanceZero)
{
  auto packet = range();
  const auto sample = decode_px4_range(packet);
  ASSERT_TRUE(sample);
  EXPECT_EQ(sample->time_boot_ms, 65537u);
  EXPECT_DOUBLE_EQ(sample->range, 0.08);
  for (const auto offset : {10, 11, 12}) {
    packet = range();
    packet.put<uint8_t>(offset, 1);
    EXPECT_FALSE(decode_px4_range(packet));
  }
  packet = range();
  packet.put<uint32_t>(0, 0);
  EXPECT_FALSE(decode_px4_range(packet));
  for (const auto cm : {0, 3, 4, 5, 400, 401}) {
    packet = range();
    packet.put<uint16_t>(8, cm);
    EXPECT_EQ(decode_px4_range(packet).has_value(), cm == 5 || cm == 400);
  }
  packet = range();
  packet.put<uint16_t>(4, 9);
  EXPECT_FALSE(decode_px4_range(packet));
  packet = range();
  packet.put<uint16_t>(6, 7);
  EXPECT_FALSE(decode_px4_range(packet));
  packet = range();
  packet.len = 39;
  packet.payload64.resize(5);
  packet.put<uint8_t>(38, 1);
  EXPECT_FALSE(decode_px4_range(packet));
  packet.put<uint8_t>(38, 90);
  EXPECT_TRUE(decode_px4_range(packet));
}

}  // namespace
}  // namespace clover_core
