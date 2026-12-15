#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <iterator>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cv_bridge/cv_bridge.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <geometry_msgs/msg/vector3_stamped.hpp>
#include <mavros_msgs/msg/optical_flow_rad.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/core/utility.hpp>
#include <opencv2/imgproc.hpp>
#include <rcl_interfaces/msg/set_parameters_result.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <std_msgs/msg/header.hpp>
#include <tf2/LinearMath/Quaternion.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/qos.hpp>
#include <tf2_ros/transform_listener.hpp>

#include "vision_timing.hpp"

namespace clover_core
{

class OpticalFlowNode final : public rclcpp::Node
{
public:
  explicit OpticalFlowNode(const rclcpp::NodeOptions & options)
  : Node("optical_flow", options), tf_buffer_(get_clock())
  {
    cv::setNumThreads(1);
    enabled_ = declare_parameter<bool>("enabled", true);
    roi_px_ = declare_parameter<int>("roi", 128);
    roi_rad_ = declare_parameter<double>("roi_rad", 0.0);
    min_stddev_ = declare_parameter<double>("min_stddev", 2.0);
    if (!std::isfinite(min_stddev_) || min_stddev_ < 0.0) {
      throw std::invalid_argument("min_stddev must be finite and nonnegative");
    }
    allow_tf_gyro_fallback_ = declare_parameter<bool>("allow_tf_gyro_fallback", false);
    calc_flow_gyro_ = declare_parameter<bool>("calc_flow_gyro", false);
    flow_gyro_default_ = declare_parameter<double>("flow_gyro_default", NAN);
    disable_on_vpe_ = declare_parameter<bool>("disable_on_vpe", false);
    local_frame_id_ = declare_parameter<std::string>("local_frame", "map");
    fcu_frame_id_ = declare_parameter<std::string>("fcu_frame", "base_link");
    image_topic_ = declare_parameter<std::string>("image_topic", "/main_camera/image_raw");
    camera_info_topic_ = declare_parameter<std::string>(
      "camera_info_topic", "/main_camera/camera_info");
    const auto flow_topic = declare_parameter<std::string>(
      "flow_topic", "/mavros/px4flow/raw/send");
    const auto qos = rclcpp::SensorDataQoS().keep_last(1);
    flow_pub_ = create_publisher<mavros_msgs::msg::OpticalFlowRad>(flow_topic, rclcpp::QoS(1).reliable());
    velocity_pub_ = create_publisher<geometry_msgs::msg::TwistStamped>(
      "/optical_flow/angular_velocity", qos);
    shift_pub_ = create_publisher<geometry_msgs::msg::Vector3Stamped>(
      "/optical_flow/shift", qos);
    debug_pub_ = create_publisher<sensor_msgs::msg::Image>("/optical_flow/debug", qos);
    flow_.time_delta_distance_us = 0;
    flow_.distance = -1.0F;
    flow_.temperature = 0.0F;

    camera_info_sub_ = create_subscription<sensor_msgs::msg::CameraInfo>(
      camera_info_topic_, qos,
      [this](sensor_msgs::msg::CameraInfo::ConstSharedPtr message) {
        // CameraInfo is republished with each image. Rebuild only when calibration changes.
        if (camera_info_ && camera_info_->k == message->k && camera_info_->d == message->d &&
          camera_info_->header.frame_id == message->header.frame_id &&
          camera_info_->width == message->width && camera_info_->height == message->height)
        {
          return;
        }
        camera_matrix_ = camera_matrix(*message);
        distortion_ = cv::Mat(message->d, true);
        camera_info_ = std::move(message);
        roi_initialized_ = false;
        previous_stamp_.reset();
      });
    image_sub_ = create_subscription<sensor_msgs::msg::Image>(
      image_topic_, qos,
      [this](sensor_msgs::msg::Image::ConstSharedPtr message) { process_image(message); });
    if (calc_flow_gyro_) {
      imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
        "/mavros/imu/data", rclcpp::SensorDataQoS(),
        [this](sensor_msgs::msg::Imu::ConstSharedPtr message) { receive_imu(*message); });
    }
    if (disable_on_vpe_) {
      vpe_sub_ = create_subscription<geometry_msgs::msg::PoseStamped>(
        "/mavros/vision_pose/pose", qos,
        [this](geometry_msgs::msg::PoseStamped::ConstSharedPtr message) {
          receive_vpe(message->header, message->pose);
        });
      vpe_cov_sub_ = create_subscription<geometry_msgs::msg::PoseWithCovarianceStamped>(
        "/mavros/vision_pose/pose_cov", qos,
        [this](geometry_msgs::msg::PoseWithCovarianceStamped::ConstSharedPtr message) {
          receive_vpe(message->header, message->pose.pose);
        });
    }
    tf_callback_group_ = create_callback_group(rclcpp::CallbackGroupType::Reentrant);
    rclcpp::SubscriptionOptions tf_subscription_options;
    tf_subscription_options.callback_group = tf_callback_group_;
    transform_listener_ = std::make_shared<tf2_ros::TransformListener>(
      tf_buffer_, this, false, tf2_ros::DynamicListenerQoS(), tf2_ros::StaticListenerQoS(),
      tf_subscription_options, tf_subscription_options);
    tf_buffer_.setUsingDedicatedThread(true);
    set_parameters_callback_handle_ = add_on_set_parameters_callback(
      [this](const std::vector<rclcpp::Parameter> & params) {
        rcl_interfaces::msg::SetParametersResult result;
        result.successful = true;
        for (const auto & param : params) {
          if (param.get_name() == "enabled" && param.get_type() == rclcpp::ParameterType::PARAMETER_BOOL) {
            enabled_ = param.as_bool();
            if (!enabled_) {
              previous_stamp_.reset();
            }
          }
        }
        return result;
      });
    RCLCPP_INFO(get_logger(), "optical flow initialized");
  }

private:
  struct AngularRate
  {
    rclcpp::Time stamp;
    tf2::Vector3 rate;
  };

  rclcpp::Time observe_clock()
  {
    const auto current = now();
    if (vision_clock_.rewound(current.nanoseconds())) {
      rates_.clear();
      previous_stamp_.reset();
      last_vpe_stamp_.reset();
    }
    return current;
  }

  void receive_imu(const sensor_msgs::msg::Imu & message)
  {
    if (message.header.frame_id != fcu_frame_id_ || message.angular_velocity_covariance[0] < 0.0 ||
      message.header.stamp.sec < 0)
    {
      return;
    }
    const auto & rate = message.angular_velocity;
    const tf2::Vector3 vector(rate.x, rate.y, rate.z);
    const rclcpp::Time stamp(message.header.stamp, get_clock()->get_clock_type());
    const auto current = observe_clock();
    if (!std::isfinite(vector.length2()) ||
      !fresh_vision_stamp(stamp.nanoseconds(), current.nanoseconds()))
    {
      return;
    }
    if (!rates_.empty() && stamp <= rates_.back().stamp) {
      if ((rates_.back().stamp - current).seconds() <= 0.05 &&
        (rates_.back().stamp - stamp).seconds() <= 0.1)
      {
        return;
      }
      rates_.clear();
      previous_stamp_.reset();
    }
    rates_.push_back({stamp, vector});
    if (rates_.size() > 32) {
      rates_.pop_front();
    }
  }

  std::optional<tf2::Vector3> imu_rotation(const rclcpp::Time & start, const rclcpp::Time & end) const
  {
    constexpr double max_gap_sec = 0.05;
    const auto rate_at = [&](const rclcpp::Time & stamp) -> std::optional<tf2::Vector3> {
        const auto next = std::lower_bound(rates_.begin(), rates_.end(), stamp,
          [](const AngularRate & sample, const rclcpp::Time & time) {return sample.stamp < time;});
        if (next != rates_.end() && next->stamp == stamp) {
          return next->rate;
        }
        if (next == rates_.begin()) {
          if (next == rates_.end() || (next->stamp - stamp).seconds() > max_gap_sec) {
            return std::nullopt;
          }
          return next->rate;
        }
        const auto & previous = *std::prev(next);
        const auto elapsed = (stamp - previous.stamp).seconds();
        if (next == rates_.end()) {
          if (elapsed > max_gap_sec) {
            return std::nullopt;
          }
          return previous.rate;
        }
        const auto gap = (next->stamp - previous.stamp).seconds();
        if (gap > max_gap_sec) {
          return std::nullopt;
        }
        return previous.rate.lerp(next->rate, elapsed / gap);
      };
    auto previous = rate_at(start);
    const auto last = rate_at(end);
    if (!previous || !last) {
      return std::nullopt;
    }
    auto previous_stamp = start;
    tf2::Vector3 rotation(0.0, 0.0, 0.0);
    for (const auto & sample : rates_) {
      if (sample.stamp > start && sample.stamp < end) {
        const auto gap = (sample.stamp - previous_stamp).seconds();
        if (gap > max_gap_sec) {
          return std::nullopt;
        }
        rotation += (*previous + sample.rate) * (0.5 * gap);
        previous = sample.rate;
        previous_stamp = sample.stamp;
      }
    }
    const auto gap = (end - previous_stamp).seconds();
    if (gap > max_gap_sec) {
      return std::nullopt;
    }
    return rotation + (*previous + *last) * (0.5 * gap);
  }

  std::optional<tf2::Vector3> flow_rotation(
    const std::string & camera_frame, const rclcpp::Time & stamp,
    const geometry_msgs::msg::TransformStamped & camera_to_fcu) const
  {
    const auto imu = imu_rotation(*previous_stamp_, stamp);
    if (imu || !allow_tf_gyro_fallback_) {
      return imu;
    }
    try {
      const auto previous = tf_buffer_.lookupTransform(camera_frame, local_frame_id_, *previous_stamp_);
      const auto current = tf_buffer_.lookupTransform(
        camera_frame, local_frame_id_, stamp, std::chrono::milliseconds(20));
      tf2::Quaternion previous_rotation, current_rotation, fcu_rotation;
      tf2::fromMsg(previous.transform.rotation, previous_rotation);
      tf2::fromMsg(current.transform.rotation, current_rotation);
      tf2::fromMsg(camera_to_fcu.transform.rotation, fcu_rotation);
      const auto delta = current_rotation * previous_rotation.inverse();
      // Match Clover v0.24: -2 times the vector part of the world-to-camera delta.
      // Select the shorter arc so quaternion sign changes leave the result invariant.
      const double scale = delta.w() < 0.0 ? 2.0 : -2.0;
      return tf2::quatRotate(fcu_rotation, tf2::Vector3(delta.x(), delta.y(), delta.z()) * scale);
    } catch (const tf2::TransformException &) {
      return std::nullopt;
    }
  }

  void receive_vpe(const std_msgs::msg::Header & header, const geometry_msgs::msg::Pose & pose)
  {
    if (header.stamp.sec < 0) {
      return;
    }
    const rclcpp::Time stamp(header.stamp, get_clock()->get_clock_type());
    if (!fresh_vision_stamp(stamp.nanoseconds(), observe_clock().nanoseconds())) {
      return;
    }
    const auto & position = pose.position;
    const auto & orientation = pose.orientation;
    // Force-init messages contain a zero position and identity orientation.
    if (position.x == 0.0 && position.y == 0.0 && position.z == 0.0 &&
      orientation.x == 0.0 && orientation.y == 0.0 && orientation.z == 0.0 &&
      orientation.w == 1.0)
    {
      return;
    }
    if (!last_vpe_stamp_ || stamp > *last_vpe_stamp_) {
      last_vpe_stamp_ = stamp;
    }
  }

  static cv::Mat camera_matrix(const sensor_msgs::msg::CameraInfo & info)
  {
    cv::Mat matrix(3, 3, CV_64F);
    for (int row = 0; row < 3; ++row) {
      for (int column = 0; column < 3; ++column) {
        matrix.at<double>(row, column) = info.k[static_cast<size_t>(row * 3 + column)];
      }
    }
    return matrix;
  }

  void draw_flow(cv::Mat & image, double x, double y, double quality) const
  {
    const auto brightness = std::clamp((1.0 - quality) * 25.0, 0.0, 255.0);
    const cv::Scalar color(brightness, brightness, brightness);
    const cv::Point center(image.cols >> 1, image.rows >> 1);
    const auto radius = static_cast<int>(std::sqrt(x * x + y * y) * 5.0);
    cv::circle(image, center, std::max(radius, 1), color, 3, cv::LINE_AA);
    cv::line(image, center,
      cv::Point(center.x + static_cast<int>(x * 5.0), center.y + static_cast<int>(y * 5.0)),
      color, 3, cv::LINE_AA);
  }

  void publish_debug(
    const std_msgs::msg::Header & header, const cv::Mat & image,
    double shift_x, double shift_y, double quality)
  {
    auto debug = std::make_unique<sensor_msgs::msg::Image>();
    debug->header = header;
    debug->encoding = sensor_msgs::image_encodings::MONO8;
    debug->width = image.cols;
    debug->height = image.rows;
    debug->step = debug->width;
    debug->data.resize(static_cast<size_t>(debug->step) * debug->height);
    cv::Mat overlay(image.size(), CV_8UC1, debug->data.data(), debug->step);
    image.copyTo(overlay);
    draw_flow(overlay, shift_x, shift_y, quality);
    debug_pub_->publish(std::move(debug));
  }

  cv::Rect calculate_roi(
    const sensor_msgs::msg::Image & image,
    const cv::Mat & matrix, const cv::Mat & distortion)
  {
    cv::Rect roi;
    if (roi_rad_ != 0.0) {
      const auto radius = std::sin(roi_rad_ / 2.0);
      std::vector<cv::Point3f> rays{
        {-static_cast<float>(radius), -static_cast<float>(radius),
          static_cast<float>(std::cos(roi_rad_ / 2.0))},
        {static_cast<float>(radius), static_cast<float>(radius),
          static_cast<float>(std::cos(roi_rad_ / 2.0))}};
      std::vector<cv::Point2f> pixels;
      cv::projectPoints(rays, cv::Vec3d(0, 0, 0), cv::Vec3d(0, 0, 0), matrix, distortion, pixels);
      if (pixels.size() == 2) {
        roi = cv::Rect(
          cv::Point2i(std::lround(pixels[0].x), std::lround(pixels[0].y)),
          cv::Point2i(std::lround(pixels[1].x), std::lround(pixels[1].y)));
      }
    } else if (roi_px_ > 0) {
      roi = cv::Rect(static_cast<int>(image.width) / 2 - roi_px_ / 2,
          static_cast<int>(image.height) / 2 - roi_px_ / 2, roi_px_, roi_px_);
    }
    if (roi.width <= 0 || roi.height <= 0) {
      return cv::Rect();
    }
    roi &= cv::Rect(0, 0, static_cast<int>(image.width), static_cast<int>(image.height));
    return roi;
  }

  void process_image(const sensor_msgs::msg::Image::ConstSharedPtr & message)
  {
    if (!enabled_ || !message || message->header.stamp.sec < 0) {
      return;
    }
    const auto subscribed = [](const auto & publisher) {
        return publisher->get_intra_process_subscription_count() > 0 ||
               publisher->get_subscription_count() > 0;
      };
    const bool send_flow = subscribed(flow_pub_);
    const bool send_velocity = subscribed(velocity_pub_);
    const bool send_shift = subscribed(shift_pub_);
    const bool send_debug = subscribed(debug_pub_);
    if (!send_flow && !send_velocity && !send_shift && !send_debug) {
      previous_stamp_.reset();
      return;
    }
    const rclcpp::Time stamp(message->header.stamp, get_clock()->get_clock_type());
    const auto current = observe_clock();
    if (!fresh_vision_stamp(stamp.nanoseconds(), current.nanoseconds())) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
        "Skipping optical flow image: timestamp outside acceptance window (age %.3f s)",
        (current - stamp).seconds());
      return;
    }
    if (disable_on_vpe_ && last_vpe_stamp_ && (stamp - *last_vpe_stamp_).seconds() < 0.1)
    {
      previous_stamp_.reset();
      return;
    }
    const auto interval = previous_stamp_ ? flow_interval((stamp - *previous_stamp_).nanoseconds()) :
      FlowInterval::restart;
    if (interval == FlowInterval::ignore) {
      return;
    }
    const auto & info = camera_info_;
    if (!info || info->header.frame_id != message->header.frame_id) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Waiting for camera info");
      return;
    }
    if (info->width != message->width || info->height != message->height) {
      previous_stamp_.reset();
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
        "Skipping optical flow image: CameraInfo dimensions differ from image dimensions");
      return;
    }

    if (!std::isfinite(info->k[0]) || !std::isfinite(info->k[4]) ||
      info->k[0] <= 0.0 || info->k[4] <= 0.0)
    {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 30000,
        "Optical flow requires calibrated camera intrinsics");
      return;
    }

    try {
      const auto & matrix = camera_matrix_;
      const auto & distortion = distortion_;
      const auto shared_image = cv_bridge::toCvShare(message);
      cv::Mat view = shared_image->image;
      if (!roi_initialized_ || view.size() != image_size_) {
        roi_ = calculate_roi(*message, matrix, distortion);
        image_size_ = view.size();
        roi_initialized_ = true;
        previous_stamp_.reset();
      }
      if (roi_.width > 0) {
        view = view(roi_);
      }
      if (shared_image->encoding == sensor_msgs::image_encodings::BGR8) {
        cv::cvtColor(view, gray_, cv::COLOR_BGR2GRAY);
        view = gray_;
      } else if (shared_image->encoding == sensor_msgs::image_encodings::RGB8) {
        cv::cvtColor(view, gray_, cv::COLOR_RGB2GRAY);
        view = gray_;
      } else if (shared_image->encoding != sensor_msgs::image_encodings::MONO8) {
        view = cv_bridge::cvtColor(std::make_shared<cv_bridge::CvImage>(
            message->header, shared_image->encoding, view), sensor_msgs::image_encodings::MONO8)->image;
      }
      if (min_stddev_ > 0.0) {
        cv::Scalar mean, stddev;
        cv::meanStdDev(view, mean, stddev);
        if (stddev[0] < min_stddev_) {
          previous_stamp_.reset();
          return;
        }
      }
      if (hann_.size() != view.size()) {
        cv::createHanningWindow(hann_, view.size(), CV_32F);
        dft_bias_ = cv::Point2d(0.5 * (cv::getOptimalDFTSize(view.cols) % 2),
            0.5 * (cv::getOptimalDFTSize(view.rows) % 2));
      }
      // Window each image once. OpenCV 4.6 can modify both inputs when it
      // applies the window internally to an ROI that needs no DFT padding.
      view.convertTo(current_, CV_32F);
      cv::multiply(current_, hann_, current_);
      const auto advance = [&]() {
        std::swap(current_, previous_);
        previous_stamp_ = stamp;
      };
      if (!previous_stamp_ || interval == FlowInterval::restart) {
        advance();
        return;
      }

      double response = 0.0;
      // The FFT peak is shifted by floor(size / 2), but OpenCV subtracts it from
      // size / 2.0. Odd padded dimensions introduce a half-pixel DC bias.
      const auto shift = cv::phaseCorrelate(previous_, current_, cv::noArray(), &response) - dft_bias_;
      if (!std::isfinite(shift.x) || !std::isfinite(shift.y) || !std::isfinite(response)) {
        previous_stamp_.reset();
        return;
      }
      if (send_shift) {
        geometry_msgs::msg::Vector3Stamped shift_message;
        shift_message.header = message->header;
        shift_message.vector.x = shift.x;
        shift_message.vector.y = shift.y;
        shift_pub_->publish(shift_message);
      }
      if (send_debug) {
        publish_debug(message->header, view, shift.x, shift.y, response);
      }
      if (!send_flow && !send_velocity) {
        advance();
        return;
      }

      // Clover measures displacement at the full image center even with an ROI.
      // Undistort both endpoints to account for the scaled CameraInfo pixel centers.
      const double ref_x = message->width / 2U;
      const double ref_y = message->height / 2U;
      const std::array<cv::Point2d, 2> distorted{{{ref_x, ref_y}, {shift.x + ref_x, shift.y + ref_y}}};
      std::array<cv::Point2d, 2> undistorted;
      cv::undistortPoints(distorted, undistorted, matrix, distortion, cv::noArray(), matrix);
      const double flow_x = std::atan2(
        undistorted[1].x - undistorted[0].x, matrix.at<double>(0, 0));
      const double flow_y = std::atan2(
        undistorted[1].y - undistorted[0].y, matrix.at<double>(1, 1));

      geometry_msgs::msg::Vector3Stamped flow_camera;
      flow_camera.header = message->header;
      flow_camera.vector.x = flow_y;
      flow_camera.vector.y = -flow_x;
      geometry_msgs::msg::Vector3Stamped flow_fcu;
      geometry_msgs::msg::TransformStamped camera_to_fcu;
      try {
        camera_to_fcu = tf_buffer_.lookupTransform(
          fcu_frame_id_, message->header.frame_id, tf2::TimePointZero, tf2::Duration::zero());
        tf2::doTransform(flow_camera, flow_fcu, camera_to_fcu);
      } catch (const tf2::TransformException & error) {
        RCLCPP_DEBUG(get_logger(), "Flow transform unavailable: %s", error.what());
        advance();
        return;
      }

      const auto integration = stamp - *previous_stamp_;
      if (send_flow) {
        publish_flow(message->header, flow_fcu, camera_to_fcu, stamp, integration, response);
      }
      if (send_velocity) {
        geometry_msgs::msg::TwistStamped velocity;
        velocity.header.stamp = message->header.stamp;
        velocity.header.frame_id = fcu_frame_id_;
        velocity.twist.angular.x = flow_fcu.vector.x / integration.seconds();
        velocity.twist.angular.y = flow_fcu.vector.y / integration.seconds();
        velocity_pub_->publish(velocity);
      }
      advance();
    } catch (const cv_bridge::Exception & error) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "Image conversion failed: %s", error.what());
    } catch (const cv::Exception & error) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "OpenCV failed: %s", error.what());
    }
  }

  void publish_flow(
    const std_msgs::msg::Header & header, const geometry_msgs::msg::Vector3Stamped & flow_fcu,
    const geometry_msgs::msg::TransformStamped & camera_to_fcu, const rclcpp::Time & stamp,
    const rclcpp::Duration & integration, double response)
  {
    flow_.header = header;
    flow_.header.frame_id = fcu_frame_id_;
    flow_.integration_time_us = static_cast<uint32_t>(integration.nanoseconds() / 1000);
    flow_.integrated_x = static_cast<float>(flow_fcu.vector.x);
    flow_.integrated_y = static_cast<float>(flow_fcu.vector.y);
    const auto gyro_default = calc_flow_gyro_ ? NAN : static_cast<float>(flow_gyro_default_);
    flow_.integrated_xgyro = gyro_default;
    flow_.integrated_ygyro = gyro_default;
    flow_.integrated_zgyro = gyro_default;
    flow_.quality = static_cast<uint8_t>(std::clamp(response * 255.0, 0.0, 255.0));
    if (calc_flow_gyro_) {
      const auto gyro = flow_rotation(header.frame_id, stamp, camera_to_fcu);
      if (gyro && std::isfinite(gyro->length2())) {
        flow_.integrated_xgyro = static_cast<float>(gyro->x());
        flow_.integrated_ygyro = static_cast<float>(gyro->y());
        flow_.integrated_zgyro = static_cast<float>(gyro->z());
      }
    }
    if (!fresh_vision_stamp(stamp.nanoseconds(), now().nanoseconds())) {
      return;
    }
    if (!calc_flow_gyro_ || (std::isfinite(flow_.integrated_xgyro) &&
      std::isfinite(flow_.integrated_ygyro)))
    {
      flow_pub_->publish(flow_);
    } else {
      RCLCPP_DEBUG_THROTTLE(get_logger(), *get_clock(), 5000,
        "Waiting for a finite flow gyro sample for PX4 v1.13 LPE");
    }

  }

  bool enabled_{true};
  bool calc_flow_gyro_{false};
  bool allow_tf_gyro_fallback_{false};
  bool disable_on_vpe_{false};
  bool roi_initialized_{false};
  int roi_px_{128};
  double roi_rad_{0.0};
  double min_stddev_{2.0};
  double flow_gyro_default_{NAN};
  std::string local_frame_id_, fcu_frame_id_, image_topic_, camera_info_topic_;
  cv::Rect roi_;
  cv::Size image_size_;
  cv::Point2d dft_bias_;
  cv::Mat previous_, current_, hann_, gray_, camera_matrix_, distortion_;
  VisionClock vision_clock_;
  std::optional<rclcpp::Time> previous_stamp_;
  std::optional<rclcpp::Time> last_vpe_stamp_;
  std::deque<AngularRate> rates_;
  mavros_msgs::msg::OpticalFlowRad flow_;
  sensor_msgs::msg::CameraInfo::ConstSharedPtr camera_info_;
  tf2_ros::Buffer tf_buffer_;
  rclcpp::CallbackGroup::SharedPtr tf_callback_group_;
  std::shared_ptr<tf2_ros::TransformListener> transform_listener_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr camera_info_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr vpe_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr vpe_cov_sub_;
  rclcpp::Publisher<mavros_msgs::msg::OpticalFlowRad>::SharedPtr flow_pub_;
  rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr velocity_pub_;
  rclcpp::Publisher<geometry_msgs::msg::Vector3Stamped>::SharedPtr shift_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr debug_pub_;
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr set_parameters_callback_handle_;
};

}  // namespace clover_core

RCLCPP_COMPONENTS_REGISTER_NODE(clover_core::OpticalFlowNode)
