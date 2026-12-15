// Clover v0.24 VPE publisher, Copyright (C) 2018 Copter Express Technologies
// Author: Oleg Kalachev <okalachev@gmail.com>, MIT license.
#pragma once

#include <rclcpp/duration.hpp>
#include <rclcpp/time.hpp>
#include <tf2/LinearMath/Transform.hpp>

namespace clover_core
{

inline tf2::Transform topic_offset(
  const tf2::Transform & vision, const tf2::Transform & local)
{
  double roll, pitch, yaw;
  local.getBasis().getRPY(roll, pitch, yaw);
  tf2::Quaternion heading;
  heading.setRPY(0.0, 0.0, yaw);
  return vision.inverseTimes(tf2::Transform(heading, local.getOrigin()));
}

struct VisionState
{
  bool reset_flag{true};
  rclcpp::Time last_vision{0, 0, RCL_ROS_TIME};
  rclcpp::Time last_local{0, 0, RCL_ROS_TIME};
  rclcpp::Time got_local{0, 0, RCL_ROS_TIME};

  bool reset_needed(const rclcpp::Time & stamp, const rclcpp::Duration & timeout) const
  {
    return reset_flag || stamp - last_vision > timeout;
  }

  bool publish_zero(
    const rclcpp::Time & stamp, const rclcpp::Duration & timeout, const rclcpp::Duration & duration)
  {
    if (last_vision.nanoseconds() && stamp - last_vision < timeout) {
      return false;
    }
    if (last_local.nanoseconds() && stamp - last_local < timeout) {
      if (!got_local.nanoseconds()) {
        got_local = stamp;
      }
      return stamp - got_local <= duration;
    }
    got_local = rclcpp::Time(0, 0, RCL_ROS_TIME);
    return true;
  }
};

}  // namespace clover_core
