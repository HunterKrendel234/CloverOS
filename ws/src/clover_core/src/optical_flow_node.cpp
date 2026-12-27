#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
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
#include <message_filters/subscriber.hpp>
#include <message_filters/time_synchronizer.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/core/utility.hpp>
#include <opencv2/imgproc.hpp>
#include <rcl_interfaces/msg/set_parameters_result.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/header.hpp>
#include <tf2/LinearMath/Quaternion.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/transform_listener.hpp>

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
    calc_flow_gyro_ = declare_parameter<bool>("calc_flow_gyro", false);
    flow_gyro_default_ = declare_parameter<double>("flow_gyro_default", NAN);
    disable_on_vpe_ = declare_parameter<bool>("disable_on_vpe", false);
    vpe_timeout_ = declare_parameter<double>("vpe_timeout", 0.5);
    if (!std::isfinite(vpe_timeout_) || vpe_timeout_ < 0.0) {
      throw std::invalid_argument("VPE timeout must be finite and nonnegative");
    }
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

    image_sub_.subscribe(this, image_topic_, qos.get_rmw_qos_profile());
    info_sub_.subscribe(this, camera_info_topic_, qos.get_rmw_qos_profile());
    sync_.registerCallback([this](const Image::ConstSharedPtr & image, const Info::ConstSharedPtr & info,
      const auto & ...) {
      try {
        process_image(image, info);
      } catch (const std::exception & error) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "%s", error.what());
      }
    });
    if (disable_on_vpe_) {
      // Force-init publishes the default Pose (zero position, identity orientation).
      vpe_sub_ = create_subscription<geometry_msgs::msg::PoseStamped>(
        "/mavros/vision_pose/pose", qos,
        [this](geometry_msgs::msg::PoseStamped::ConstSharedPtr msg) {
          if (msg->pose != geometry_msgs::msg::Pose{}) {
            last_vpe_stamp_ = rclcpp::Time(msg->header.stamp);
          }
        });
      vpe_cov_sub_ = create_subscription<geometry_msgs::msg::PoseWithCovarianceStamped>(
        "/mavros/vision_pose/pose_cov", qos,
        [this](geometry_msgs::msg::PoseWithCovarianceStamped::ConstSharedPtr msg) {
          if (msg->pose.pose != geometry_msgs::msg::Pose{}) {
            last_vpe_stamp_ = rclcpp::Time(msg->header.stamp);
          }
        });
    }
    transform_listener_ = std::make_shared<tf2_ros::TransformListener>(tf_buffer_, this, true);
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
  using Image = sensor_msgs::msg::Image;
  using Info = sensor_msgs::msg::CameraInfo;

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
    const sensor_msgs::msg::Image & image, const sensor_msgs::msg::CameraInfo & info,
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
    if (info.width != 0 && info.height != 0 &&
      (info.width != image.width || info.height != image.height))
    {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
        "CameraInfo dimensions differ from image dimensions");
    }
    return roi;
  }

  void process_image(const Image::ConstSharedPtr & message, const Info::ConstSharedPtr & info)
  {
    const rclcpp::Time stamp(message->header.stamp);
    if (!enabled_) {
      return;
    }
    if (disable_on_vpe_ && last_vpe_stamp_ && last_vpe_stamp_->nanoseconds() &&
      (stamp - *last_vpe_stamp_).seconds() < vpe_timeout_)
    {
      previous_stamp_.reset();
      return;
    }
    if (info->k[0] <= 0 || info->k[4] <= 0 || info->header.frame_id != message->header.frame_id) {
      return;
    }
    if (!camera_info_ || info->k != camera_info_->k || info->d != camera_info_->d ||
      info->header.frame_id != camera_info_->header.frame_id || info->width != camera_info_->width ||
      info->height != camera_info_->height)
    {
      camera_matrix_ = camera_matrix(*info);
      distortion_ = cv::Mat(info->d, true);
      roi_ = calculate_roi(*message, *info, camera_matrix_, distortion_);
      camera_info_ = info;
      previous_stamp_.reset();
    }
    const auto mono = cv_bridge::toCvShare(message, "mono8");
    const auto image = roi_.empty() ? mono->image : mono->image(roi_);
    image.convertTo(current_, CV_32F);
    if (hann_.size() != current_.size()) {
      cv::createHanningWindow(hann_, current_.size(), CV_32F);
    }
    cv::multiply(current_, hann_, current_);
    const auto dt_ns = previous_stamp_ ? (stamp - *previous_stamp_).nanoseconds() : 0;
    if (dt_ns < 1000 || dt_ns > 100000000 || previous_.size() != current_.size()) {
      current_.copyTo(previous_);
      previous_stamp_ = stamp;
      return;
    }

    double response;
    const auto shift = cv::phaseCorrelate(previous_, current_, cv::noArray(), &response);
    geometry_msgs::msg::Vector3Stamped vector;
    vector.header = message->header;
    vector.vector.x = shift.x;
    vector.vector.y = shift.y;
    shift_pub_->publish(vector);
    const cv::Point2d center(message->width / 2, message->height / 2);
    std::vector<cv::Point2d> distorted{center + shift}, points;
    cv::undistortPoints(distorted, points, camera_matrix_, distortion_, cv::noArray(), camera_matrix_);
    const auto displacement = points[0] - center;
    vector.vector.x = std::atan2(displacement.y, info->k[4]);
    vector.vector.y = -std::atan2(displacement.x, info->k[0]);
    const auto & camera = vector.header.frame_id;
    const auto mount = tf_buffer_.lookupTransform(fcu_frame_id_, camera, stamp);
    geometry_msgs::msg::Vector3Stamped body;
    tf2::doTransform(vector, body, mount);
    flow_.header = message->header;
    flow_.header.frame_id = fcu_frame_id_;
    flow_.integration_time_us = static_cast<uint32_t>(dt_ns / 1000);
    flow_.integrated_x = body.vector.x;
    flow_.integrated_y = body.vector.y;
    flow_.quality = static_cast<uint8_t>(std::clamp(response * 255.0, 0.0, 255.0));

    // PX4 1.13 LPE feeds the integrals straight into its gyro compensation filters.
    const float fallback = calc_flow_gyro_ ? 0.0F : static_cast<float>(flow_gyro_default_);
    flow_.integrated_xgyro = flow_.integrated_ygyro = flow_.integrated_zgyro = fallback;
    if (calc_flow_gyro_) {
      try {
        tf2::Quaternion prev, curr;
        tf2::fromMsg(tf_buffer_.lookupTransform(camera, local_frame_id_, *previous_stamp_).
          transform.rotation, prev);
        tf2::fromMsg(tf_buffer_.lookupTransform(camera, local_frame_id_, stamp,
          rclcpp::Duration::from_seconds(0.1)).transform.rotation, curr);
        if (curr.dot(prev) < 0.0) {
          curr *= -1.0;
        }
        const auto diff = ((curr - prev) * prev.inverse()) * 2.0;
        vector.vector.x = -diff.x();
        vector.vector.y = -diff.y();
        vector.vector.z = -diff.z();
        geometry_msgs::msg::Vector3Stamped gyro;
        tf2::doTransform(vector, gyro, mount);
        if (std::isfinite(gyro.vector.x) && std::isfinite(gyro.vector.y) &&
          std::isfinite(gyro.vector.z))
        {
          flow_.integrated_xgyro = gyro.vector.x;
          flow_.integrated_ygyro = gyro.vector.y;
          flow_.integrated_zgyro = gyro.vector.z;
        }
      } catch (const tf2::TransformException & error) {
        RCLCPP_DEBUG_THROTTLE(get_logger(), *get_clock(), 5000, "%s", error.what());
      }
    }
    flow_pub_->publish(flow_);
    std::swap(previous_, current_);
    previous_stamp_ = stamp;

    geometry_msgs::msg::TwistStamped velocity;
    velocity.header = flow_.header;
    velocity.twist.angular.x = body.vector.x / (dt_ns * 1e-9);
    velocity.twist.angular.y = body.vector.y / (dt_ns * 1e-9);
    velocity_pub_->publish(velocity);
    if (debug_pub_->get_subscription_count() > 0) {
      publish_debug(message->header, image, shift.x, shift.y, response);
    }
  }

  bool enabled_{true};
  bool calc_flow_gyro_{false};
  bool disable_on_vpe_{false};
  double vpe_timeout_;
  int roi_px_{128};
  double roi_rad_{0.0};
  double flow_gyro_default_{NAN};
  std::string local_frame_id_, fcu_frame_id_, image_topic_, camera_info_topic_;
  cv::Rect roi_;
  cv::Mat previous_, current_, hann_, camera_matrix_, distortion_;
  std::optional<rclcpp::Time> previous_stamp_;
  std::optional<rclcpp::Time> last_vpe_stamp_;
  mavros_msgs::msg::OpticalFlowRad flow_;
  sensor_msgs::msg::CameraInfo::ConstSharedPtr camera_info_;
  tf2_ros::Buffer tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> transform_listener_;
  message_filters::Subscriber<Image> image_sub_;
  message_filters::Subscriber<Info> info_sub_;
  message_filters::TimeSynchronizer<Image, Info> sync_{image_sub_, info_sub_, 3};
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
