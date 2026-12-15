#include <chrono>
#include <cmath>

#include <gtest/gtest.h>
#include "camera_timing.hpp"
#include "optical_flow.hpp"
#include "vision_pose.hpp"

using namespace std::chrono_literals;

namespace clover_core
{

TEST(OpticalFlow, RoiAndAngularDisplacement)
{
  const cv::Size size{320, 240};
  const cv::Matx33d k(160, 0, 160, 0, 170, 120, 0, 0, 1);
  EXPECT_EQ(flow::roi(size, 0, 0, k, {}), cv::Rect(0, 0, 320, 240));
  EXPECT_EQ(flow::roi(size, 128, 0, k, {}), cv::Rect(96, 56, 128, 128));
  EXPECT_EQ(flow::roi(size, 128, 0.8, k, {}), cv::Rect(92, 48, 136, 144));
  const auto camera = flow::camera_rotation({5., 3.}, size, k, {});
  EXPECT_NEAR(camera.x(), std::atan2(3.0, 170.0), 1e-10);
  EXPECT_NEAR(camera.y(), -std::atan2(5.0, 160.0), 1e-10);
  tf2::Quaternion mounting;
  mounting.setRPY(M_PI, 0, -M_PI_2);
  const auto body = tf2::quatRotate(mounting, camera);
  EXPECT_NEAR(body.x(), std::atan2(5.0, 160.0), 1e-10);
  EXPECT_NEAR(body.y(), -std::atan2(3.0, 170.0), 1e-10);
}

TEST(OpticalFlow, IntegrationAndQuality)
{
  EXPECT_EQ(flow::integration_us(33'307'999), 33307u);
  EXPECT_EQ(flow::integration_us(100'000'000), 100000u);
  EXPECT_EQ(flow::integration_us(100'000'001), 0u);
  EXPECT_EQ(flow::integration_us(-1), 0u);
  EXPECT_EQ(flow::integration_us(0), 0u);
  EXPECT_EQ(flow::quality(0.5), 127u);
  EXPECT_EQ(flow::quality(1.0), 255u);
}

TEST(OpticalFlow, GyroUsesCurrentAndPreviousWorldToCamera)
{
  tf2::Quaternion previous, delta;
  previous.setRPY(0.3, -0.5, 0.9);
  delta.setRPY(0.1, 0.2, -0.05);
  const auto integrated = flow::gyro(previous, delta * previous);
  EXPECT_NEAR(integrated.x(), -2 * delta.x(), 1e-10);
  EXPECT_NEAR(integrated.y(), -2 * delta.y(), 1e-10);
  EXPECT_NEAR(integrated.z(), -2 * delta.z(), 1e-10);
}

TEST(Camera, IndependentRatesAndClockReset)
{
  CameraCadence fast, slow;
  for (int i = 0; i < 80; ++i) {
    const auto stamp = 1'000'000'000LL + i * 25'000'000LL;
    EXPECT_TRUE(fast.due(stamp, 40.0));
    EXPECT_EQ(slow.due(stamp, 5.0), i % 8 == 0);
  }
  EXPECT_TRUE(fast.due(100, 40.0));
  EXPECT_TRUE(slow.due(100, 5.0));
}

TEST(VisionPose, OffsetOrderAndYawOnlyLocalAnchor)
{
  tf2::Quaternion yaw, tilted;
  yaw.setRPY(0.0, 0.0, M_PI_2);
  tilted.setRPY(0.3, 0.4, M_PI_2);
  const tf2::Transform vision(yaw, {1, 1, 2});
  const tf2::Transform local(tilted, {4, 3, 1});
  const auto offset = topic_offset(vision, local);
  EXPECT_NEAR(offset.getOrigin().x(), 2.0, 1e-10);
  EXPECT_NEAR(offset.getOrigin().y(), -3.0, 1e-10);
  EXPECT_NEAR(offset.getOrigin().z(), -1.0, 1e-10);
  EXPECT_NEAR(offset.getRotation().w(), 1.0, 1e-10);
}

static rclcpp::Time stamp(int seconds)
{
  return rclcpp::Time(seconds, 0, RCL_ROS_TIME);
}

TEST(VisionPose, ResetOnStartupManualRequestOrGap)
{
  VisionState state;
  EXPECT_TRUE(state.reset_needed(stamp(1), 3s));
  state.last_vision = stamp(1);
  state.reset_flag = false;
  EXPECT_FALSE(state.reset_needed(stamp(4), 3s));
  EXPECT_TRUE(state.reset_needed(stamp(5), 3s));
  state.reset_flag = true;
  EXPECT_TRUE(state.reset_needed(stamp(2), 3s));
}

TEST(VisionPose, ZeroTimerUsesLocalAcquisitionAndVisionTimeout)
{
  VisionState state;
  EXPECT_TRUE(state.publish_zero(stamp(1), 5s, 2s));
  state.last_local = stamp(2);
  EXPECT_TRUE(state.publish_zero(stamp(2), 5s, 2s));
  EXPECT_TRUE(state.publish_zero(stamp(4), 5s, 2s));
  EXPECT_FALSE(state.publish_zero(stamp(5), 5s, 2s));
  EXPECT_TRUE(state.publish_zero(stamp(7), 5s, 2s));
  state.last_vision = stamp(8);
  EXPECT_FALSE(state.publish_zero(stamp(12), 5s, 2s));
  EXPECT_TRUE(state.publish_zero(stamp(13), 5s, 2s));
}

}  // namespace clover_core
