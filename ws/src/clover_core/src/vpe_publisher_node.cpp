/*
 * VPE publisher node
 * Copyright (C) 2018 Copter Express Technologies
 * Author: Oleg Kalachev <okalachev@gmail.com>
 * Distributed under MIT License (available at https://opensource.org/licenses/MIT).
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 */

#include <array>
#include <chrono>
#include <memory>
#include <string>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <mavros_msgs/msg/state.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <std_msgs/msg/header.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/static_transform_broadcaster.hpp>
#include <tf2_ros/transform_listener.hpp>

#include "vision_pose.hpp"

using namespace std::chrono_literals;

namespace clover_core
{

class VpePublisherNode final : public rclcpp::Node
{
  using Pose = geometry_msgs::msg::PoseStamped;
  using PoseCov = geometry_msgs::msg::PoseWithCovarianceStamped;
  using Transform = geometry_msgs::msg::TransformStamped;
  using Covariance = std::array<double, 36>;
  using State = mavros_msgs::msg::State;
  using Trigger = std_srvs::srv::Trigger;

public:
  explicit VpePublisherNode(const rclcpp::NodeOptions & options)
  : Node("vpe_publisher", options), tf_buffer_(get_clock()), tf_listener_(tf_buffer_, this),
    broadcaster_(this)
  {
    frame_id_ = declare_parameter<std::string>("frame_id", "");
    offset_frame_id_ = declare_parameter<std::string>("offset_frame_id", "");
    local_frame_id_ = declare_parameter<std::string>("local_frame", "map");
    child_frame_id_ = declare_parameter<std::string>("child_frame", "base_link");
    offset_timeout_ = rclcpp::Duration::from_seconds(
      declare_parameter<double>("offset_timeout", 3.0));
    const auto force_init = declare_parameter<bool>("force_init", false);
    const auto publish_zero = declare_parameter<bool>("publish_zero", false);
    zero_timeout_ = rclcpp::Duration::from_seconds(
      declare_parameter<double>("force_init_timeout", 5.0));
    zero_duration_ = rclcpp::Duration::from_seconds(
      declare_parameter<double>("force_init_duration", 5.0));
    state_timeout_ = rclcpp::Duration::from_seconds(
      declare_parameter<double>("force_init_state_timeout", 3.0));

    const auto output_topic = declare_parameter<std::string>("output_topic", "/vpe_publisher/vpe");
    const auto output_cov_topic = declare_parameter<std::string>(
      "output_cov_topic", "/vpe_publisher/vpe_cov");
    const auto output_qos = rclcpp::QoS(1).reliable();
    if (declare_parameter<bool>("publish_pose_cov", false)) {
      covariance_publisher_ = create_publisher<PoseCov>(output_cov_topic, output_qos);
    } else {
      publisher_ = create_publisher<Pose>(output_topic, output_qos);
    }

    // Only the TF listener has a dedicated callback group. All state changes are serialized.
    const auto qos = rclcpp::SensorDataQoS().keep_last(1);
    pose_sub_ = create_subscription<Pose>(
      "/vpe_publisher/pose", qos,
      [this](Pose::ConstSharedPtr pose) { publish_pose(pose->header, pose->pose); });
    pose_cov_sub_ = create_subscription<PoseCov>(
      "/vpe_publisher/pose_cov", qos,
      [this](PoseCov::ConstSharedPtr pose) {
        publish_pose(pose->header, pose->pose.pose, &pose->pose.covariance);
      });
    reset_service_ = create_service<Trigger>(
      "/vpe_publisher/reset",
      [this](const Trigger::Request::SharedPtr, Trigger::Response::SharedPtr response) {
        state_.reset_flag = true;
        response->success = true;
      });

    if (force_init || publish_zero) {
      local_position_sub_ = create_subscription<Pose>(
        "/mavros/local_position/pose", qos,
        [this](Pose::ConstSharedPtr pose) { state_.last_local = pose->header.stamp; });
      state_sub_ = create_subscription<State>(
        "/mavros/state", qos, [this](State::ConstSharedPtr state) { fcu_state_ = *state; });
      zero_timer_ = create_timer(100ms, [this]() { publish_zero_if_needed(); });
    }
  }

private:
  void publish_estimate(const Pose & pose, const Covariance * covariance = nullptr)
  {
    if (publisher_) {
      publisher_->publish(pose);
      return;
    }
    // Optional ROS 2 topic passthrough. Camera-space uncertainty does not describe
    // the transformed vehicle pose, and the reference specifies no fixed variances.
    PoseCov output;
    output.header = pose.header;
    output.pose.pose = pose.pose;
    if (covariance && frame_id_.empty() && offset_frame_id_.empty()) {
      output.pose.covariance = *covariance;
    }
    covariance_publisher_->publish(output);
  }

  Transform calculate_offset(const Pose & vision, const rclcpp::Time & stamp) const
  {
    Transform offset;
    if (!frame_id_.empty()) {
      offset = tf_buffer_.lookupTransform(local_frame_id_, frame_id_, stamp, 20ms);
    } else {
      const auto pose = tf_buffer_.lookupTransform(local_frame_id_, child_frame_id_, stamp, 20ms);
      tf2::Transform vpe, local;
      tf2::fromMsg(vision.pose, vpe);
      tf2::fromMsg(pose.transform, local);
      offset.transform = tf2::toMsg(topic_offset(vpe, local));
      offset.header.frame_id = local_frame_id_;
      offset.header.stamp = stamp;
    }
    offset.child_frame_id = offset_frame_id_;
    return offset;
  }

  void publish_pose(
    const std_msgs::msg::Header & header, const geometry_msgs::msg::Pose & input,
    const Covariance * covariance = nullptr)
  {
    const rclcpp::Time stamp(header.stamp);
    Pose vision;
    try {
      if (frame_id_.empty()) {
        vision.pose = input;
      } else {
        // With ArUco the message is a timestamp trigger for detected_map <- base_link.
        const auto pose = tf_buffer_.lookupTransform(frame_id_, child_frame_id_, stamp, 20ms);
        vision.pose.position.x = pose.transform.translation.x;
        vision.pose.position.y = pose.transform.translation.y;
        vision.pose.position.z = pose.transform.translation.z;
        vision.pose.orientation = pose.transform.rotation;
      }
      if (!offset_frame_id_.empty()) {
        if (state_.reset_needed(stamp, offset_timeout_)) {
          offset_ = calculate_offset(vision, stamp);
          broadcaster_.sendTransform(offset_);
          state_.reset_flag = false;
          RCLCPP_INFO(get_logger(), "VPE offset reset");
        }
        tf2::doTransform(vision, vision, offset_);
      }
      vision.header.frame_id = local_frame_id_;
      vision.header.stamp = header.stamp;
      publish_estimate(vision, covariance);
      state_.last_vision = stamp;
    } catch (const tf2::TransformException & error) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "%s", error.what());
    }
  }

  void publish_zero_if_needed()
  {
    const auto stamp = now();
    // Keep CloverOS's disarmed-only guard on synthetic measurements. Heartbeats
    // never reset an established offset or inhibit a measured vision pose.
    const rclcpp::Time heartbeat(fcu_state_.header.stamp);
    if (!fcu_state_.connected || fcu_state_.armed || !heartbeat.nanoseconds() ||
      heartbeat > stamp || stamp - heartbeat > state_timeout_ ||
      !state_.publish_zero(stamp, zero_timeout_, zero_duration_))
    {
      return;
    }
    Pose zero;
    zero.header.stamp = stamp;
    zero.header.frame_id = local_frame_id_;
    zero.pose.orientation.w = 1.0;
    publish_estimate(zero);
  }

  std::string frame_id_, offset_frame_id_, local_frame_id_, child_frame_id_;
  rclcpp::Duration offset_timeout_{0, 0}, zero_timeout_{0, 0}, zero_duration_{0, 0}, state_timeout_{0, 0};
  VisionState state_;
  State fcu_state_;
  Transform offset_;
  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;
  tf2_ros::StaticTransformBroadcaster broadcaster_;
  rclcpp::Publisher<Pose>::SharedPtr publisher_;
  rclcpp::Publisher<PoseCov>::SharedPtr covariance_publisher_;
  rclcpp::Subscription<Pose>::SharedPtr pose_sub_, local_position_sub_;
  rclcpp::Subscription<PoseCov>::SharedPtr pose_cov_sub_;
  rclcpp::Service<Trigger>::SharedPtr reset_service_;
  rclcpp::Subscription<State>::SharedPtr state_sub_;
  rclcpp::TimerBase::SharedPtr zero_timer_;
};

}  // namespace clover_core

RCLCPP_COMPONENTS_REGISTER_NODE(clover_core::VpePublisherNode)
