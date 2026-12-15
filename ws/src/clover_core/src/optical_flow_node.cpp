/*
 * Optical Flow node for PX4
 * Copyright (C) 2018 Copter Express Technologies
 * Author: Oleg Kalachev <okalachev@gmail.com>
 * Distributed under MIT License (available at https://opensource.org/licenses/MIT).
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 */

#include <chrono>
#include <cmath>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <cv_bridge/cv_bridge.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <geometry_msgs/msg/vector3_stamped.hpp>
#include <mavros_msgs/msg/optical_flow_rad.hpp>
#include <message_filters/subscriber.hpp>
#include <message_filters/time_synchronizer.hpp>
#include <opencv2/core/utility.hpp>
#include <opencv2/imgproc.hpp>
#include <rcl_interfaces/msg/set_parameters_result.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/header.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/transform_listener.hpp>

#include "optical_flow.hpp"

using namespace std::chrono_literals;

namespace clover_core
{

class OpticalFlowNode final : public rclcpp::Node
{
  using Image = sensor_msgs::msg::Image;
  using CameraInfo = sensor_msgs::msg::CameraInfo;
  using Vector = geometry_msgs::msg::Vector3Stamped;
  using Twist = geometry_msgs::msg::TwistStamped;
  using Flow = mavros_msgs::msg::OpticalFlowRad;

public:
  explicit OpticalFlowNode(const rclcpp::NodeOptions & options)
  : Node("optical_flow", options), tf_buffer_(get_clock()), tf_listener_(tf_buffer_, this)
  {
    cv::setNumThreads(1);
    enabled_ = declare_parameter<bool>("enabled", true);
    roi_px_ = declare_parameter<int>("roi", 128);
    roi_rad_ = declare_parameter<double>("roi_rad", 0.0);
    calc_flow_gyro_ = declare_parameter<bool>("calc_flow_gyro", false);
    flow_gyro_default_ = static_cast<float>(declare_parameter<double>("flow_gyro_default", NAN));
    local_frame_id_ = declare_parameter<std::string>("local_frame", "map");
    fcu_frame_id_ = declare_parameter<std::string>("fcu_frame", "base_link");
    const auto image_topic = declare_parameter<std::string>("image_topic", "/main_camera/image_raw");
    const auto info_topic = declare_parameter<std::string>(
      "camera_info_topic", "/main_camera/camera_info");
    const auto flow_topic = declare_parameter<std::string>("flow_topic", "/mavros/px4flow/raw/send");

    const auto qos = rclcpp::SensorDataQoS().keep_last(1);
    // MAVROS subscribes to the outgoing command with reliable QoS.
    flow_pub_ = create_publisher<Flow>(flow_topic, rclcpp::QoS(1).reliable());
    velocity_pub_ = create_publisher<Twist>("/optical_flow/angular_velocity", qos);
    velocity_alias_ = create_publisher<Twist>("/optical_flow/velocity", qos);
    shift_pub_ = create_publisher<Vector>("/optical_flow/shift", qos);
    debug_pub_ = create_publisher<Image>("/optical_flow/debug", qos);

    image_sub_.subscribe(this, image_topic, qos.get_rmw_qos_profile());
    info_sub_.subscribe(this, info_topic, qos.get_rmw_qos_profile());
    sync_.registerCallback(std::bind(
      &OpticalFlowNode::process_image, this, std::placeholders::_1, std::placeholders::_2));
    if (declare_parameter<bool>("disable_on_vpe", false)) {
      vpe_sub_ = create_subscription<geometry_msgs::msg::PoseStamped>(
        "/mavros/vision_pose/pose", qos,
        [this](geometry_msgs::msg::PoseStamped::ConstSharedPtr message) {
          last_vpe_stamp_ = message->header.stamp;
        });
    }
    parameter_callback_ = add_on_set_parameters_callback(
      [this](const std::vector<rclcpp::Parameter> & parameters) {
        for (const auto & parameter : parameters) {
          if (parameter.get_name() == "enabled" &&
            parameter.get_type() == rclcpp::ParameterType::PARAMETER_BOOL)
          {
            enabled_ = parameter.as_bool();
            if (!enabled_) {
              previous_.release();
            }
          }
        }
        rcl_interfaces::msg::SetParametersResult result;
        result.successful = true;
        return result;
      });
  }

private:
  tf2::Vector3 camera_gyro(const std::string & frame, const rclcpp::Time & stamp) const
  {
    const auto before = tf_buffer_.lookupTransform(frame, local_frame_id_, previous_stamp_);
    const auto after = tf_buffer_.lookupTransform(frame, local_frame_id_, stamp, 100ms);
    tf2::Quaternion previous, current;
    tf2::fromMsg(before.transform.rotation, previous);
    tf2::fromMsg(after.transform.rotation, current);
    return flow::gyro(previous, current);
  }

  void publish_debug(
    const std_msgs::msg::Header & header, const cv::Mat & image, cv::Point2d shift,
    double response)
  {
    if (!debug_pub_->get_subscription_count() && !debug_pub_->get_intra_process_subscription_count()) {
      return;
    }
    // Draw only into the outgoing image. The source can be shared with ArUco.
    auto debug = std::make_unique<Image>();
    debug->header = header;
    debug->encoding = sensor_msgs::image_encodings::MONO8;
    debug->width = image.cols;
    debug->height = image.rows;
    debug->step = debug->width;
    debug->data.resize(static_cast<size_t>(debug->step) * debug->height);
    cv::Mat overlay(image.size(), CV_8UC1, debug->data.data(), debug->step);
    image.copyTo(overlay);
    const cv::Scalar color((1.0 - response) * 25.0);
    const cv::Point center(image.cols >> 1, image.rows >> 1);
    const cv::Point tip(static_cast<int>(shift.x * 5), static_cast<int>(shift.y * 5));
    cv::circle(overlay, center, static_cast<int>(cv::norm(shift) * 5), color, 3, cv::LINE_AA);
    cv::line(overlay, center, center + tip, color, 3, cv::LINE_AA);
    debug_pub_->publish(std::move(debug));
  }

  void process_image(const Image::ConstSharedPtr & image, const CameraInfo::ConstSharedPtr & info)
  {
    if (!enabled_) {
      return;
    }
    const rclcpp::Time stamp(image->header.stamp);
    if (last_vpe_stamp_.nanoseconds() != 0 && (stamp - last_vpe_stamp_).nanoseconds() < 100'000'000) {
      return;
    }
    if (info->header.frame_id != image->header.frame_id || info->width != image->width ||
      info->height != image->height || !std::isfinite(info->k[0]) || !std::isfinite(info->k[4]) ||
      info->k[0] <= 0.0 || info->k[4] <= 0.0)
    {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
        "Optical flow requires calibrated CameraInfo matching the image");
      previous_.release();
      return;
    }

    try {
      const cv::Matx33d k(info->k.data());
      const cv::Mat distortion(info->d, true);
      const auto mono = cv_bridge::toCvShare(image, sensor_msgs::image_encodings::MONO8);
      const auto size = mono->image.size();
      if (!calibration_ || calibration_->width != info->width || calibration_->height != info->height ||
        calibration_->k != info->k || calibration_->d != info->d ||
        calibration_->header.frame_id != info->header.frame_id)
      {
        roi_ = flow::roi(size, roi_px_, roi_rad_, k, distortion);
        calibration_ = info;
        previous_.release();
      }
      const cv::Mat view = mono->image(roi_);
      view.convertTo(current_, CV_32F);
      const auto elapsed = stamp - previous_stamp_;
      const auto integration = flow::integration_us(elapsed.nanoseconds());
      if (previous_.empty() || !integration) {
        cv::createHanningWindow(hann_, current_.size(), CV_32F);
        current_.copyTo(previous_);
        previous_stamp_ = stamp;
        return;
      }

      double response;
      const auto shift = cv::phaseCorrelate(previous_, current_, hann_, &response);
      if (!std::isfinite(shift.x) || !std::isfinite(shift.y) || !std::isfinite(response)) {
        previous_.release();
        return;
      }
      Vector raw;
      raw.header = image->header;
      raw.vector.x = shift.x;
      raw.vector.y = shift.y;
      shift_pub_->publish(raw);

      // Rotate the optical angular displacement to FLU. MAVROS performs FLU -> FRD.
      const auto transform = tf_buffer_.lookupTransform(fcu_frame_id_, image->header.frame_id, stamp);
      tf2::Quaternion camera_to_fcu;
      tf2::fromMsg(transform.transform.rotation, camera_to_fcu);
      const auto rotation = tf2::quatRotate(
        camera_to_fcu, flow::camera_rotation(shift, size, k, distortion));

      Flow output;
      output.header.stamp = image->header.stamp;
      output.header.frame_id = fcu_frame_id_;
      output.time_delta_distance_us = 0;
      output.distance = -1.0F;
      output.temperature = 0;
      output.integration_time_us = integration;
      output.integrated_x = static_cast<float>(rotation.x());
      output.integrated_y = static_cast<float>(rotation.y());
      output.quality = flow::quality(response);
      output.integrated_xgyro = output.integrated_ygyro = output.integrated_zgyro = flow_gyro_default_;
      if (calc_flow_gyro_) {
        try {
          const auto gyro = tf2::quatRotate(camera_to_fcu, camera_gyro(image->header.frame_id, stamp));
          output.integrated_xgyro = static_cast<float>(gyro.x());
          output.integrated_ygyro = static_cast<float>(gyro.y());
          output.integrated_zgyro = static_cast<float>(gyro.z());
        } catch (const tf2::TransformException &) {
          // A missing attitude transform leaves the configured gyro default in the sample.
        }
      }
      flow_pub_->publish(output);
      current_.copyTo(previous_);
      previous_stamp_ = stamp;

      Twist velocity;
      velocity.header = output.header;
      velocity.twist.angular.x = rotation.x() / elapsed.seconds();
      velocity.twist.angular.y = rotation.y() / elapsed.seconds();
      velocity_pub_->publish(velocity);
      velocity_alias_->publish(velocity);
      publish_debug(image->header, view, shift, response);
    } catch (const tf2::TransformException & error) {
      RCLCPP_DEBUG(get_logger(), "Flow transform unavailable: %s", error.what());
    } catch (const cv_bridge::Exception & error) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "Image conversion failed: %s", error.what());
    } catch (const cv::Exception & error) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "OpenCV failed: %s", error.what());
    }
  }

  bool enabled_, calc_flow_gyro_;
  int roi_px_;
  double roi_rad_;
  float flow_gyro_default_;
  std::string local_frame_id_, fcu_frame_id_;
  cv::Rect roi_;
  cv::Mat previous_, current_, hann_;
  rclcpp::Time previous_stamp_{0, 0, RCL_ROS_TIME};
  rclcpp::Time last_vpe_stamp_{0, 0, RCL_ROS_TIME};
  CameraInfo::ConstSharedPtr calibration_;
  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;
  message_filters::Subscriber<Image> image_sub_;
  message_filters::Subscriber<CameraInfo> info_sub_;
  message_filters::TimeSynchronizer<Image, CameraInfo> sync_{image_sub_, info_sub_, 1};
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr vpe_sub_;
  rclcpp::Publisher<Flow>::SharedPtr flow_pub_;
  rclcpp::Publisher<Twist>::SharedPtr velocity_pub_, velocity_alias_;
  rclcpp::Publisher<Vector>::SharedPtr shift_pub_;
  rclcpp::Publisher<Image>::SharedPtr debug_pub_;
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr parameter_callback_;
};

}  // namespace clover_core

RCLCPP_COMPONENTS_REGISTER_NODE(clover_core::OpticalFlowNode)
