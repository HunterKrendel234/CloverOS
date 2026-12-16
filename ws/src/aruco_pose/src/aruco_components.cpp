#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <cv_bridge/cv_bridge.hpp>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <opencv2/aruco.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/core/utility.hpp>
#include <opencv2/core/version.hpp>
#include <opencv2/imgproc.hpp>
#if CV_VERSION_MAJOR > 4 || (CV_VERSION_MAJOR == 4 && CV_VERSION_MINOR >= 7)
#include <opencv2/objdetect/aruco_detector.hpp>
#define CLOVER_HAS_MODERN_ARUCO 1
#else
#define CLOVER_HAS_MODERN_ARUCO 0
#endif
#include <rcl_interfaces/msg/set_parameters_result.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <tf2/LinearMath/Matrix3x3.hpp>
#include <tf2/LinearMath/Quaternion.hpp>
#include <tf2/LinearMath/Transform.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/qos.hpp>
#include <tf2_ros/static_transform_broadcaster.hpp>
#include <tf2_ros/transform_broadcaster.hpp>
#include <tf2_ros/transform_listener.hpp>
#include <clover_msgs/msg/marker.hpp>
#include <clover_msgs/msg/marker_array.hpp>
#include <clover_msgs/srv/set_markers.hpp>

namespace aruco_pose
{

using namespace std::chrono_literals;

using Marker = clover_msgs::msg::Marker;
using MarkerArray = clover_msgs::msg::MarkerArray;

cv::Mat camera_matrix(const sensor_msgs::msg::CameraInfo & info)
{
  cv::Mat result(3, 3, CV_64F);
  for (int row = 0; row < 3; ++row) {
    for (int column = 0; column < 3; ++column) {
      result.at<double>(row, column) = info.k[static_cast<size_t>(row * 3 + column)];
    }
  }
  return result;
}

cv::Mat distortion_coefficients(const sensor_msgs::msg::CameraInfo & info)
{
  return cv::Mat(info.d, true);
}

geometry_msgs::msg::Quaternion quaternion_from_rvec(const cv::Vec3d & rvec)
{
  cv::Matx33d rotation;
  cv::Rodrigues(rvec, rotation);
  tf2::Matrix3x3 matrix(
    rotation(0, 0), rotation(0, 1), rotation(0, 2),
    rotation(1, 0), rotation(1, 1), rotation(1, 2),
    rotation(2, 0), rotation(2, 1), rotation(2, 2));
  tf2::Quaternion quaternion;
  matrix.getRotation(quaternion);
  return tf2::toMsg(quaternion);
}

void set_marker_corners(Marker & marker, const std::vector<cv::Point2f> & corners)
{
  if (corners.size() != 4) {
    return;
  }
  marker.c1.x = corners[0].x;
  marker.c1.y = corners[0].y;
  marker.c2.x = corners[1].x;
  marker.c2.y = corners[1].y;
  marker.c3.x = corners[2].x;
  marker.c3.y = corners[2].y;
  marker.c4.x = corners[3].x;
  marker.c4.y = corners[3].y;
}

geometry_msgs::msg::Quaternion align_to_vertical(
  const geometry_msgs::msg::Quaternion & orientation,
  const geometry_msgs::msg::Quaternion & vertical, bool flip_vertical, bool auto_flip)
{
  tf2::Quaternion marker_rotation, vertical_rotation;
  tf2::fromMsg(orientation, marker_rotation);
  tf2::fromMsg(vertical, vertical_rotation);
  double roll, pitch, yaw;
  if (auto_flip && !flip_vertical) {
    tf2::Matrix3x3(marker_rotation).getRPY(roll, pitch, yaw);
    flip_vertical = std::abs(pitch) <= CV_PI / 2.0 && std::abs(roll) <= CV_PI / 2.0;
  }
  if (flip_vertical) {
    tf2::Quaternion flip;
    flip.setRPY(CV_PI, 0.0, 0.0);
    vertical_rotation *= flip;
  }
  // Clover extracts yaw from the vertical frame expressed in the observed frame.
  const tf2::Quaternion relative = marker_rotation.inverse() * vertical_rotation;
  tf2::Matrix3x3(relative).getRPY(roll, pitch, yaw);
  tf2::Quaternion heading;
  heading.setRPY(0.0, 0.0, -yaw);
  vertical_rotation *= heading;
  return tf2::toMsg(vertical_rotation);
}

class ArucoDetectNode final : public rclcpp::Node
{
public:
  explicit ArucoDetectNode(const rclcpp::NodeOptions & options)
  : Node("aruco_detect", options), tf_buffer_(get_clock())
  {
    cv::setNumThreads(1);
    enabled_ = declare_parameter<bool>("enabled", true);
    estimate_poses_ = declare_parameter<bool>("estimate_poses", true);
    send_tf_ = declare_parameter<bool>("send_tf", true);
    use_map_markers_ = declare_parameter<bool>("use_map_markers", false);
    // The map owns the static TF, but MarkerArray still reports the observed camera-relative pose.
    estimate_map_marker_poses_ = declare_parameter<bool>("estimate_map_marker_poses", true);
    waiting_for_map_ = use_map_markers_;
    const double max_fps = declare_parameter<double>("max_fps", 0.0);
    const double debug_fps = declare_parameter<double>("debug_fps", 10.0);
    if (!valid_rate(max_fps, true) || !valid_rate(debug_fps, false)) {
      throw std::invalid_argument("max_fps must be nonnegative and debug_fps must be positive");
    }
    set_rate(max_fps, detection_period_, next_detection_);
    set_rate(debug_fps, debug_period_, next_debug_);
    length_ = declare_parameter<double>("length", 0.22);
    dictionary_id_ = declare_parameter<int>("dictionary", 2);
    frame_prefix_ = declare_parameter<std::string>("frame_id_prefix", "aruco_");
    image_topic_ = declare_parameter<std::string>("image_topic", "/main_camera/image_raw");
    camera_info_topic_ = declare_parameter<std::string>(
      "camera_info_topic", "/main_camera/camera_info");
    camera_frame_ = declare_parameter<std::string>("camera_frame", "main_camera_optical");
    fcu_frame_ = declare_parameter<std::string>("fcu_frame", "base_link");
    known_vertical_ = declare_parameter<std::string>("known_vertical", "");
    flip_vertical_ = declare_parameter<bool>("flip_vertical", false);
    auto_flip_ = declare_parameter<bool>("auto_flip", false);
    transform_timeout_ = std::chrono::duration<double>(
      declare_parameter<double>("transform_timeout", 0.1));
    if (estimate_poses_ && (!std::isfinite(length_) || length_ <= 0.0)) {
      throw std::invalid_argument("length must be positive when pose estimation is enabled");
    }
    cv::aruco::DetectorParameters parameters;
    parameters.adaptiveThreshWinSizeMin = declare_parameter<int>("adaptive_thresh_win_size_min", 3);
    parameters.adaptiveThreshWinSizeMax = declare_parameter<int>("adaptive_thresh_win_size_max", 23);
    parameters.adaptiveThreshWinSizeStep =
      declare_parameter<int>("adaptive_thresh_win_size_step", 10);
    parameters.adaptiveThreshConstant = declare_parameter<double>("adaptive_thresh_constant", 7.0);
    if (!std::isfinite(parameters.adaptiveThreshConstant)) {
      throw std::invalid_argument("adaptive_thresh_constant must be finite");
    }
    parameters.minMarkerPerimeterRate =
      declare_parameter<double>("min_marker_perimeter_rate", 0.075);
    parameters.polygonalApproxAccuracyRate =
      declare_parameter<double>("polygonal_approx_accuracy_rate", 0.03);
    parameters.cornerRefinementMethod =
      declare_parameter<int>("corner_refinement_method", cv::aruco::CORNER_REFINE_SUBPIX);
    if (parameters.adaptiveThreshWinSizeMin < 3 ||
      parameters.adaptiveThreshWinSizeMax < parameters.adaptiveThreshWinSizeMin ||
      parameters.adaptiveThreshWinSizeStep < 1 ||
      !std::isfinite(parameters.minMarkerPerimeterRate) || parameters.minMarkerPerimeterRate < 0.0 ||
      !std::isfinite(parameters.polygonalApproxAccuracyRate) ||
      parameters.polygonalApproxAccuracyRate <= 0.0)
    {
      throw std::invalid_argument("Invalid ArUco threshold window sizes or minimum perimeter rate");
    }
    if (parameters.cornerRefinementMethod < cv::aruco::CORNER_REFINE_NONE ||
      parameters.cornerRefinementMethod > cv::aruco::CORNER_REFINE_APRILTAG)
    {
      throw std::invalid_argument("Invalid ArUco corner_refinement_method");
    }
    if (parameters.cornerRefinementMethod == cv::aruco::CORNER_REFINE_CONTOUR) {
      RCLCPP_WARN(get_logger(),
        "CONTOUR refinement can fail on OpenCV 4.6; using SUBPIX");
      parameters.cornerRefinementMethod = cv::aruco::CORNER_REFINE_SUBPIX;
    }
    dictionary_ = cv::aruco::getPredefinedDictionary(
      static_cast<cv::aruco::PREDEFINED_DICTIONARY_NAME>(dictionary_id_));
#if CLOVER_HAS_MODERN_ARUCO
    detector_ = std::make_unique<cv::aruco::ArucoDetector>(dictionary_, parameters);
#else
    detector_parameters_ = cv::makePtr<cv::aruco::DetectorParameters>(parameters);
#endif

    const auto qos = rclcpp::SensorDataQoS().keep_last(1);
    const auto reliable_qos = rclcpp::QoS(1).transient_local();
    marker_pub_ = create_publisher<MarkerArray>("/aruco_detect/markers", qos);
    debug_pub_ = create_publisher<sensor_msgs::msg::Image>("/aruco_detect/debug", qos);
    marker_map_sub_ = create_subscription<MarkerArray>(
      "/aruco_map/map", reliable_qos,
      [this](MarkerArray::ConstSharedPtr message) { receive_map(*message); });
    info_sub_ = create_subscription<sensor_msgs::msg::CameraInfo>(
      camera_info_topic_, qos,
      [this](sensor_msgs::msg::CameraInfo::ConstSharedPtr message) {
        // The splitter republishes CameraInfo with every frame.
        if (!camera_info_ || camera_info_->k != message->k || camera_info_->d != message->d) {
          camera_matrix_ = camera_matrix(*message);
          distortion_ = distortion_coefficients(*message);
        }
        camera_info_ = std::move(message);
        process_first_image();
      });
    image_sub_ = create_subscription<sensor_msgs::msg::Image>(
      image_topic_, qos,
      [this](sensor_msgs::msg::Image::ConstSharedPtr message) { detect(message); });
    debug_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    debug_timer_ = create_wall_timer(10ms, [this]() { draw_debug(); }, debug_group_);
    set_length_service_ = create_service<clover_msgs::srv::SetMarkers>(
      "/aruco_detect/set_length_override",
      [this](clover_msgs::srv::SetMarkers::Request::SharedPtr request,
        clover_msgs::srv::SetMarkers::Response::SharedPtr response) {
        set_marker_lengths(*request, *response);
      });
    tf_callback_group_ = create_callback_group(rclcpp::CallbackGroupType::Reentrant);
    rclcpp::SubscriptionOptions tf_subscription_options;
    tf_subscription_options.callback_group = tf_callback_group_;
    transform_listener_ = std::make_shared<tf2_ros::TransformListener>(
      tf_buffer_, this, false, tf2_ros::DynamicListenerQoS(), tf2_ros::StaticListenerQoS(),
      tf_subscription_options, tf_subscription_options);
    tf_buffer_.setUsingDedicatedThread(true);
    transform_broadcaster_ = std::make_shared<tf2_ros::TransformBroadcaster>(this);
    set_parameters_callback_handle_ = add_on_set_parameters_callback(
      [](const std::vector<rclcpp::Parameter> & params) {
        rcl_interfaces::msg::SetParametersResult result;
        result.successful = true;
        for (const auto & param : params) {
          if (param.get_name() == "max_fps" || param.get_name() == "debug_fps") {
            if (param.get_type() != rclcpp::ParameterType::PARAMETER_DOUBLE ||
              !valid_rate(param.as_double(), param.get_name() == "max_fps"))
            {
              result.successful = false;
              result.reason = "Invalid frame rate for " + param.get_name();
              return result;
            }
          } else if (param.get_name() == "length" &&
            (param.get_type() == rclcpp::ParameterType::PARAMETER_DOUBLE ||
             param.get_type() == rclcpp::ParameterType::PARAMETER_INTEGER))
          {
            const double val = param.get_type() == rclcpp::ParameterType::PARAMETER_DOUBLE
              ? param.as_double() : static_cast<double>(param.as_int());
            if (!std::isfinite(val) || val <= 0.0) {
              result.successful = false;
              result.reason = "length must be positive";
              return result;
            }
          }
        }
        return result;
      });
    // A later validator can still reject the whole transaction. Apply only committed values.
    post_set_parameters_callback_handle_ = add_post_set_parameters_callback(
      [this](const std::vector<rclcpp::Parameter> & params) {
        for (const auto & param : params) {
          const auto & name = param.get_name();
          if (name == "max_fps") {
            set_rate(param.as_double(), detection_period_, next_detection_);
          } else if (name == "debug_fps") {
            set_rate(param.as_double(), debug_period_, next_debug_);
          } else if (name == "enabled") {
            enabled_ = param.as_bool();
            if (!enabled_) {
              first_image_.reset();
              std::lock_guard<std::mutex> lock(debug_mutex_);
              pending_debug_.reset();
            }
          } else if (name == "estimate_poses") {
            estimate_poses_ = param.as_bool();
          } else if (name == "send_tf") {
            send_tf_ = param.as_bool();
          } else if (name == "length") {
            length_ = param.get_type() == rclcpp::ParameterType::PARAMETER_DOUBLE
              ? param.as_double() : static_cast<double>(param.as_int());
          }
        }
      });
    RCLCPP_INFO(get_logger(), "ArUco detector ready with dictionary %d", dictionary_id_);
  }

private:
  using SteadyClock = std::chrono::steady_clock;
  using FrameTime = std::chrono::time_point<SteadyClock, std::chrono::duration<double>>;

  static bool valid_rate(double fps, bool allow_unlimited)
  {
    return (allow_unlimited && fps == 0.0) ||
           (std::isfinite(fps) && fps > 0.0 && std::isfinite(1.0 / fps));
  }

  static void set_rate(double fps, std::chrono::duration<double> & period, FrameTime & next)
  {
    const std::chrono::duration<double> updated(fps == 0.0 ? 0.0 : 1.0 / fps);
    if (period != updated) {
      period = updated;
      next = {};
    }
  }

  struct DebugFrame
  {
    sensor_msgs::msg::Image::ConstSharedPtr image;
    std::vector<std::vector<cv::Point2f>> corners;
    std::vector<int> ids;
    std::vector<std::pair<cv::Vec3d, cv::Vec3d>> poses;
    cv::Mat matrix, distortion;
    float axis_length;
  };

  void draw_debug()
  {
    std::optional<DebugFrame> frame;
    {
      std::lock_guard<std::mutex> lock(debug_mutex_);
      frame.swap(pending_debug_);
    }
    if (!frame || (debug_pub_->get_subscription_count() == 0 &&
        debug_pub_->get_intra_process_subscription_count() == 0))
    {
      return;
    }
    try {
      auto output = std::make_unique<sensor_msgs::msg::Image>();
      output->header = frame->image->header;
      output->encoding = sensor_msgs::image_encodings::BGR8;
      output->width = frame->image->width;
      output->height = frame->image->height;
      output->step = output->width * 3;
      output->data.resize(static_cast<size_t>(output->step) * output->height);
      cv::Mat debug(output->height, output->width, CV_8UC3, output->data.data(), output->step);
      const auto image = cv_bridge::toCvShare(frame->image);
      if (image->encoding == sensor_msgs::image_encodings::BGR8) {
        image->image.copyTo(debug);
      } else if (image->encoding == sensor_msgs::image_encodings::RGB8) {
        cv::cvtColor(image->image, debug, cv::COLOR_RGB2BGR);
      } else if (image->encoding == sensor_msgs::image_encodings::MONO8) {
        cv::cvtColor(image->image, debug, cv::COLOR_GRAY2BGR);
      } else {
        cv_bridge::toCvShare(frame->image, output->encoding)->image.copyTo(debug);
      }
      if (!frame->ids.empty()) {
        cv::aruco::drawDetectedMarkers(debug, frame->corners, frame->ids);
      }
      for (const auto & [rotation, translation] : frame->poses) {
        cv::drawFrameAxes(debug, frame->matrix, frame->distortion, rotation, translation,
          frame->axis_length);
      }
      debug_pub_->publish(std::move(output));
    } catch (const std::exception & error) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000,
        "Could not render ArUco debug frame: %s", error.what());
    }
  }

  void receive_map(const MarkerArray & map)
  {
    map_ids_.clear();
    for (const auto & marker : map.markers) {
      map_ids_.insert(static_cast<int>(marker.id));
      if (use_map_markers_ && !length_overrides_.contains(static_cast<int>(marker.id))) {
        length_overrides_[static_cast<int>(marker.id)] = marker.length;
      }
    }
    waiting_for_map_ = false;
    process_first_image();
  }

  // The executor may deliver the first image before the matching CameraInfo
  // or retained map. Only hold the newest frame while inputs are starting.
  void process_first_image()
  {
    if (!first_image_ || !camera_info_ || waiting_for_map_) {
      return;
    }
    if (SteadyClock::now() - first_image_time_ > 100ms) {
      first_image_.reset();
      return;
    }
    // An earlier CameraInfo can arrive first. Keep the pending image until
    // its own calibration arrives or another image supersedes it.
    if (first_image_->header == camera_info_->header) {
      auto image = std::move(first_image_);
      detect(image);
    }
  }

  void set_marker_lengths(
    const clover_msgs::srv::SetMarkers::Request & request,
    clover_msgs::srv::SetMarkers::Response & response)
  {
    for (const auto & marker : request.markers) {
      if (marker.id > 999 || !std::isfinite(marker.length) || marker.length <= 0.0F) {
        response.success = false;
        response.message = "Marker IDs must be <= 999 and lengths must be finite and positive";
        return;
      }
    }
    for (const auto & marker : request.markers) {
      length_overrides_[static_cast<int>(marker.id)] = marker.length;
    }
    response.success = true;
    response.message = "Marker length overrides updated";
  }

  void detect(const sensor_msgs::msg::Image::ConstSharedPtr & message)
  {
    if (!enabled_ || !message) {
      return;
    }
    if (waiting_for_map_ || !camera_info_) {
      first_image_ = message;
      first_image_time_ = SteadyClock::now();
      return;
    }
    first_image_.reset();
    if (camera_info_->header.frame_id != message->header.frame_id ||
      camera_info_->width != message->width || camera_info_->height != message->height)
    {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
        "Skipping ArUco frame: camera frame or resolution does not match CameraInfo");
      return;
    }
    // A buffered capture can be delivered again once calibration is ready.
    // Ignore consecutive repeats only. Zero stamps and clock resets are valid inputs.
    const auto & stamp = message->header.stamp;
    if ((stamp.sec != 0 || stamp.nanosec != 0) && message->header == last_detected_header_) {
      return;
    }
    const auto now = SteadyClock::now();
    if (now + 1ms < next_detection_) {
      return;
    }
    const bool markers_subscribed = marker_pub_->get_subscription_count() > 0 ||
      marker_pub_->get_intra_process_subscription_count() > 0;
    const bool publish_debug = now + 500us >= next_debug_ &&
      (debug_pub_->get_subscription_count() > 0 ||
      debug_pub_->get_intra_process_subscription_count() > 0);
    if (!markers_subscribed && !publish_debug && !(send_tf_ && estimate_poses_)) {
      return;
    }
    // Keep an explicitly limited cadence without catching up after a long gap.
    next_detection_ = std::max(next_detection_, FrameTime(now) - detection_period_ / 2) +
      detection_period_;
    const bool skip_map_poses = use_map_markers_ && !estimate_map_marker_poses_;
    const auto needs_pose = [this, skip_map_poses, markers_subscribed, publish_debug](int id) {
        return estimate_poses_ && camera_info_->k[0] > 0.0 && camera_info_->k[4] > 0.0 &&
               (markers_subscribed || publish_debug || (send_tf_ && !map_ids_.contains(id))) &&
               (!skip_map_poses || !map_ids_.contains(id));
      };
    try {
      const auto shared_image = cv_bridge::toCvShare(message);
      cv::Mat grayscale = shared_image->image;
      if (shared_image->encoding == sensor_msgs::image_encodings::BGR8) {
        cv::cvtColor(grayscale, gray_, cv::COLOR_BGR2GRAY);
        grayscale = gray_;
      } else if (shared_image->encoding == sensor_msgs::image_encodings::RGB8) {
        cv::cvtColor(grayscale, gray_, cv::COLOR_RGB2GRAY);
        grayscale = gray_;
      } else if (shared_image->encoding != sensor_msgs::image_encodings::MONO8) {
        grayscale = cv_bridge::toCvShare(message, sensor_msgs::image_encodings::MONO8)->image;
      }
      std::vector<int> ids;
      std::vector<std::vector<cv::Point2f>> corners;
#if CLOVER_HAS_MODERN_ARUCO
      detector_->detectMarkers(grayscale, corners, ids);
#else
      cv::aruco::detectMarkers(grayscale, dictionary_, corners, ids, detector_parameters_);
#endif
      auto output = markers_subscribed ? std::make_unique<MarkerArray>() : nullptr;
      if (output) {
        output->header = message->header;
        output->markers.reserve(ids.size());
      }
      geometry_msgs::msg::TransformStamped vertical;
      if (!known_vertical_.empty() && std::any_of(ids.begin(), ids.end(), needs_pose)) {
        const auto stamp = rclcpp::Time(message->header.stamp, get_clock()->get_clock_type());
        try {
          if (tf_buffer_.canTransform(message->header.frame_id, known_vertical_, stamp)) {
            vertical = tf_buffer_.lookupTransform(
              message->header.frame_id, known_vertical_, stamp);
          } else if (tf_buffer_.canTransform(
              message->header.frame_id, known_vertical_, tf2::TimePointZero))
          {
            const auto latest = tf_buffer_.lookupTransform(
              message->header.frame_id, known_vertical_, tf2::TimePointZero);
            if (std::abs((stamp - rclcpp::Time(latest.header.stamp, stamp.get_clock_type())).seconds())
              <= transform_timeout_.count())
            {
              vertical = latest;
            }
          }
        } catch (const tf2::TransformException & error) {
          RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
            "Known vertical transform unavailable: %s", error.what());
        }
      }
      std::vector<geometry_msgs::msg::TransformStamped> transforms;
      std::unordered_set<int> broadcast_ids;
      std::vector<std::pair<cv::Vec3d, cv::Vec3d>> debug_poses;
      for (size_t index = 0; index < ids.size(); ++index) {
        const bool estimate_pose = needs_pose(ids[index]);
        if (!output && !estimate_pose) {
          continue;
        }
        Marker marker;
        marker.id = static_cast<uint32_t>(ids[index]);
        const auto override = length_overrides_.find(ids[index]);
        marker.length = static_cast<float>(
          override == length_overrides_.end() ? length_ : override->second);
        if (output) {
          set_marker_corners(marker, corners[index]);
        }
        cv::Vec3d rotation, translation;
        if (estimate_pose) {
          const float half = marker.length / 2.0F;
          const std::array<cv::Point3f, 4> square{{
            {-half, half, 0.0F}, {half, half, 0.0F}, {half, -half, 0.0F}, {-half, -half, 0.0F}}};
          if (!cv::solvePnP(square, corners[index], camera_matrix_, distortion_,
              rotation, translation, false, cv::SOLVEPNP_ITERATIVE) ||
            !std::isfinite(cv::norm(rotation)) || !std::isfinite(cv::norm(translation)) ||
            translation[2] <= 0.0)
          {
            if (output) {
              output->markers.push_back(std::move(marker));
            }
            continue;
          }
          marker.pose.position.x = translation[0];
          marker.pose.position.y = translation[1];
          marker.pose.position.z = translation[2];
          marker.pose.orientation = quaternion_from_rvec(rotation);
          if (!vertical.header.frame_id.empty()) {
            marker.pose.orientation = align_to_vertical(
              marker.pose.orientation, vertical.transform.rotation, flip_vertical_, auto_flip_);
          }
          if (send_tf_ && !map_ids_.contains(ids[index]) && broadcast_ids.insert(ids[index]).second) {
            geometry_msgs::msg::TransformStamped transform;
            transform.header = message->header;
            transform.child_frame_id = frame_prefix_ + std::to_string(ids[index]);
            transform.transform.translation.x = translation[0];
            transform.transform.translation.y = translation[1];
            transform.transform.translation.z = translation[2];
            transform.transform.rotation = marker.pose.orientation;
            transforms.push_back(std::move(transform));
          }
          if (publish_debug) {
            debug_poses.emplace_back(rotation, translation);
          }
        }
        if (output) {
          output->markers.push_back(std::move(marker));
        }
      }
      if (!transforms.empty()) {
        transform_broadcaster_->sendTransform(transforms);
      }
      if (output) {
        marker_pub_->publish(std::move(output));
      }
      last_detected_header_ = message->header;
      if (publish_debug) {
        std::lock_guard<std::mutex> lock(debug_mutex_);
        pending_debug_ = DebugFrame{message, std::move(corners), std::move(ids),
          std::move(debug_poses), camera_matrix_, distortion_,
          static_cast<float>(std::max(length_, 0.01) * 0.5)};
        next_debug_ = std::max(next_debug_, FrameTime(now) - debug_period_ / 2) + debug_period_;
      }
    } catch (const cv_bridge::Exception & error) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "Image conversion failed: %s", error.what());
    } catch (const cv::Exception & error) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "OpenCV failed: %s", error.what());
    }
  }

  bool enabled_{true}, estimate_poses_{true}, send_tf_{true}, use_map_markers_{false};
  bool flip_vertical_{false}, auto_flip_{false};
  bool waiting_for_map_{false};
  sensor_msgs::msg::Image::ConstSharedPtr first_image_;
  SteadyClock::time_point first_image_time_{};
  sensor_msgs::msg::Image::_header_type last_detected_header_;
  bool estimate_map_marker_poses_{true};
  std::chrono::duration<double> detection_period_{}, debug_period_{};
  FrameTime next_detection_{}, next_debug_{};
  double length_{0.22};
  int dictionary_id_{2};
  std::string frame_prefix_, image_topic_, camera_info_topic_, camera_frame_, fcu_frame_;
  std::string known_vertical_;
  std::chrono::duration<double> transform_timeout_{0.1};
  std::unordered_set<int> map_ids_;
  std::unordered_map<int, double> length_overrides_;
  std::mutex debug_mutex_;
  std::optional<DebugFrame> pending_debug_;
  rclcpp::CallbackGroup::SharedPtr debug_group_;
  rclcpp::TimerBase::SharedPtr debug_timer_;
#if CLOVER_HAS_MODERN_ARUCO
  cv::aruco::Dictionary dictionary_;
#else
  cv::Ptr<cv::aruco::Dictionary> dictionary_;
#endif
#if CLOVER_HAS_MODERN_ARUCO
  std::unique_ptr<cv::aruco::ArucoDetector> detector_;
#else
  cv::Ptr<cv::aruco::DetectorParameters> detector_parameters_;
#endif
  sensor_msgs::msg::CameraInfo::ConstSharedPtr camera_info_;
  cv::Mat gray_, camera_matrix_, distortion_;
  tf2_ros::Buffer tf_buffer_;
  rclcpp::CallbackGroup::SharedPtr tf_callback_group_;
  std::shared_ptr<tf2_ros::TransformListener> transform_listener_;
  std::shared_ptr<tf2_ros::TransformBroadcaster> transform_broadcaster_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr info_sub_;
  rclcpp::Subscription<MarkerArray>::SharedPtr marker_map_sub_;
  rclcpp::Publisher<MarkerArray>::SharedPtr marker_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr debug_pub_;
  rclcpp::Service<clover_msgs::srv::SetMarkers>::SharedPtr set_length_service_;
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr set_parameters_callback_handle_;
  rclcpp::node_interfaces::PostSetParametersCallbackHandle::SharedPtr post_set_parameters_callback_handle_;
};

class ArucoMapNode final : public rclcpp::Node
{
public:
  explicit ArucoMapNode(const rclcpp::NodeOptions & options)
  : Node("aruco_map", options), tf_buffer_(get_clock())
  {
    cv::setNumThreads(1);
    map_file_ = declare_parameter<std::string>("map", "");
    frame_id_ = declare_parameter<std::string>("frame_id", "aruco_map");
    markers_parent_frame_ = declare_parameter<std::string>("markers_parent_frame", "");
    marker_child_prefix_ = declare_parameter<std::string>("markers_child_frame_prefix", "");
    known_vertical_ = declare_parameter<std::string>("known_vertical", "");
    flip_vertical_ = declare_parameter<bool>("flip_vertical", false);
    auto_flip_ = declare_parameter<bool>("auto_flip", false);
    put_markers_count_to_covariance_ = declare_parameter<bool>(
      "put_markers_count_to_covariance", false);
    dictionary_id_ = declare_parameter<int>("dictionary", 2);
    camera_info_topic_ = declare_parameter<std::string>(
      "camera_info_topic", "/main_camera/camera_info");
    markers_topic_ = declare_parameter<std::string>("markers_topic", "/aruco_detect/markers");
    dictionary_ = cv::aruco::getPredefinedDictionary(
      static_cast<cv::aruco::PREDEFINED_DICTIONARY_NAME>(dictionary_id_));
    load_map(map_file_);

    const auto qos = rclcpp::SensorDataQoS().keep_last(1);
    markers_pub_ = create_publisher<MarkerArray>(
      "/aruco_map/map", rclcpp::QoS(1).transient_local());
    map_image_pub_ = create_publisher<sensor_msgs::msg::Image>(
      "/aruco_map/image", rclcpp::QoS(1).transient_local());
    pose_pub_ = create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>(
      "/aruco_map/pose", qos);
    markers_sub_ = create_subscription<MarkerArray>(
      markers_topic_, qos,
      [this](MarkerArray::ConstSharedPtr message) { process(*message); });
    info_sub_ = create_subscription<sensor_msgs::msg::CameraInfo>(
      camera_info_topic_, qos,
      [this](sensor_msgs::msg::CameraInfo::ConstSharedPtr message) {
        if (!camera_info_ || camera_info_->k != message->k || camera_info_->d != message->d) {
          camera_matrix_ = camera_matrix(*message);
          distortion_ = distortion_coefficients(*message);
        }
        camera_info_ = std::move(message);
      });
    if (known_vertical_ == "map") {
      imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
        "/mavros/imu/data", qos,
        [this](sensor_msgs::msg::Imu::ConstSharedPtr message) { imu_ = std::move(message); });
    }
    transform_broadcaster_ = std::make_shared<tf2_ros::TransformBroadcaster>(this);
    static_transform_broadcaster_ =
      std::make_shared<tf2_ros::StaticTransformBroadcaster>(this);
    tf_callback_group_ = create_callback_group(rclcpp::CallbackGroupType::Reentrant);
    rclcpp::SubscriptionOptions tf_subscription_options;
    tf_subscription_options.callback_group = tf_callback_group_;
    transform_listener_ = std::make_shared<tf2_ros::TransformListener>(
      tf_buffer_, this, false, tf2_ros::DynamicListenerQoS(), tf2_ros::StaticListenerQoS(),
      tf_subscription_options, tf_subscription_options);
    tf_buffer_.setUsingDedicatedThread(true);
    publish_map();
    publish_map_image();  // Retained for late subscribers. The map is immutable at runtime.
    RCLCPP_INFO(get_logger(), "Loaded %zu ArUco map markers from '%s'",
      map_markers_.markers.size(), map_file_.c_str());
  }

private:
  void load_map(const std::string & path)
  {
    if (path.empty()) {
      return;
    }
    std::ifstream input(path);
    if (!input) {
      throw std::runtime_error("Unable to open ArUco map: " + path);
    }
#if CLOVER_HAS_MODERN_ARUCO
    const int dictionary_size = dictionary_.bytesList.rows;
#else
    const int dictionary_size = dictionary_->bytesList.rows;
#endif
    marker_indices_.assign(dictionary_size, -1);
    std::string line;
    while (std::getline(input, line)) {
      std::istringstream parser(line);
      int id;
      if (!(parser >> id)) {
        continue;
      }
      if (line.find_first_not_of(" \t") != std::string::npos &&
        line[line.find_first_not_of(" \t")] == '#')
      {
        continue;
      }
      double length, x, y, z = 0.0, yaw = 0.0, pitch = 0.0, roll = 0.0;
      if (!(parser >> length >> x >> y)) {
        RCLCPP_WARN(get_logger(), "Skipping incomplete map line: %s", line.c_str());
        continue;
      }
      parser >> z;
      parser >> yaw;
      parser >> pitch;
      parser >> roll;
      if (id < 0 || id >= dictionary_size || !std::isfinite(length) || length <= 0.0 ||
        !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || !std::isfinite(yaw) ||
        !std::isfinite(pitch) || !std::isfinite(roll) || marker_indices_[id] >= 0)
      {
        RCLCPP_WARN(get_logger(), "Skipping invalid or duplicate ArUco map marker %d", id);
        continue;
      }
      Marker marker;
      marker.id = static_cast<uint32_t>(id);
      marker.length = static_cast<float>(length);
      marker.pose.position.x = x;
      marker.pose.position.y = y;
      marker.pose.position.z = z;
      tf2::Quaternion orientation;
      orientation.setRPY(roll, pitch, yaw);
      marker.pose.orientation = tf2::toMsg(orientation);
      map_markers_.markers.push_back(marker);
      marker_indices_[id] = static_cast<int>(object_points_.size());
      ids_.push_back(id);
      const double half = length / 2.0;
      const std::array<tf2::Vector3, 4> local_points{{
        {-half, half, 0.0}, {half, half, 0.0}, {half, -half, 0.0}, {-half, -half, 0.0}}};
      auto & object_points = object_points_.emplace_back();
      const tf2::Transform transform(orientation, tf2::Vector3(x, y, z));
      for (size_t i = 0; i < local_points.size(); ++i) {
        const auto world = transform * local_points[i];
        object_points[i] = cv::Point3f(
          static_cast<float>(world.x()), static_cast<float>(world.y()),
          static_cast<float>(world.z()));
      }
    }
    map_markers_.header.frame_id = frame_id_;
  }

  void publish_map_image()
  {
    if (ids_.empty()) {
      return;
    }
    constexpr int size = 2000;
    constexpr int margin = 100;
    constexpr int marker_size = 112;
    cv::Point2f lower(0.0f, 0.0f), upper(0.0f, 0.0f);
    for (const auto & corners : object_points_) {
      for (const auto & point : corners) {
        lower.x = std::min(lower.x, point.x);
        lower.y = std::min(lower.y, point.y);
        upper.x = std::max(upper.x, point.x);
        upper.y = std::max(upper.y, point.y);
      }
    }
    const cv::Point2f span = upper - lower;
    const float max_span = std::max({span.x, span.y, 0.1f});
    const float scale = (size - 2 * margin) / max_span;
    const cv::Point2f offset((size - span.x * scale) / 2.0f, (size - span.y * scale) / 2.0f);
    const auto to_pixel = [&](float wx, float wy) {
      return offset + cv::Point2f(wx - lower.x, upper.y - wy) * scale;
    };
    const cv::Point2f source[] = {{-0.5f, -0.5f}, {marker_size - 0.5f, -0.5f},
      {marker_size - 0.5f, marker_size - 0.5f}};
    cv::Mat preview(size, size, CV_8UC3, cv::Scalar(255, 255, 255));
    for (size_t i = 0; i < ids_.size(); ++i) {
      cv::Point2f target[3];
      for (int j = 0; j < 3; ++j) {
        const auto & corner = object_points_[i][j];
        target[j] = to_pixel(corner.x, corner.y);
      }
      const auto a = target[1] - target[0];
      const auto b = target[2] - target[0];
      if (std::abs(a.cross(b)) < 1.0) {
        continue;  // A vertical marker has no area in the top-down projection.
      }
      cv::Mat marker_gray;
#if CLOVER_HAS_MODERN_ARUCO
      cv::aruco::generateImageMarker(dictionary_, ids_[i], marker_size, marker_gray);
#else
      cv::aruco::drawMarker(dictionary_, ids_[i], marker_size, marker_gray);
#endif
      cv::Mat marker_bgr;
      cv::cvtColor(marker_gray, marker_bgr, cv::COLOR_GRAY2BGR);
      const cv::Point2f fourth = target[0] + target[2] - target[1];
      const auto bounds = cv::boundingRect(std::vector<cv::Point2f>{
        target[0], target[1], target[2], fourth}) & cv::Rect(0, 0, size, size);
      if (bounds.empty()) {
        continue;
      }
      for (auto & point : target) {
        point -= cv::Point2f(bounds.tl());
      }
      cv::Mat roi = preview(bounds);
      cv::warpAffine(marker_bgr, roi, cv::getAffineTransform(source, target),
        roi.size(), cv::INTER_NEAREST, cv::BORDER_TRANSPARENT);
    }

    // Draw coordinate frame axes (X red, Y green, Z blue) at map origin (0, 0).
    // Soft alpha blending keeps axes vivid while preserving OpenCV marker border detection.
    const cv::Point2f origin_f = to_pixel(0.0f, 0.0f);
    const cv::Point origin(
      std::clamp(static_cast<int>(std::lround(origin_f.x)), 20, size - 20),
      std::clamp(static_cast<int>(std::lround(origin_f.y)), 20, size - 20));
    const int axis_len = static_cast<int>(std::lround(std::clamp(0.45f * scale, 110.0f, 300.0f)));
    const cv::Point x_end(std::min(size - 55, origin.x + axis_len), origin.y);
    const cv::Point y_end(origin.x, std::max(55, origin.y - axis_len));
    const cv::Scalar red_bgr(42, 48, 224);
    const cv::Scalar green_bgr(48, 168, 52);
    const cv::Scalar blue_bgr(220, 112, 36);

    cv::Mat overlay = preview.clone();
    cv::arrowedLine(overlay, origin, x_end, red_bgr, 6, cv::LINE_AA, 0, 0.14);
    cv::arrowedLine(overlay, origin, y_end, green_bgr, 6, cv::LINE_AA, 0, 0.14);
    cv::circle(overlay, origin, 9, blue_bgr, cv::FILLED, cv::LINE_AA);
    cv::putText(
      overlay, "X",
      cv::Point(std::min(size - 45, x_end.x + 12), std::min(size - 16, origin.y + 14)),
      cv::FONT_HERSHEY_SIMPLEX, 1.4, red_bgr, 3, cv::LINE_AA);
    cv::putText(
      overlay, "Y",
      cv::Point(std::min(size - 45, origin.x + 14), std::max(44, y_end.y + 12)),
      cv::FONT_HERSHEY_SIMPLEX, 1.4, green_bgr, 3, cv::LINE_AA);
    cv::putText(
      overlay, "Z",
      cv::Point(std::max(14, origin.x - 48), std::min(size - 16, origin.y + 44)),
      cv::FONT_HERSHEY_SIMPLEX, 1.4, blue_bgr, 3, cv::LINE_AA);
    cv::addWeighted(overlay, 0.72, preview, 0.28, 0.0, preview);

    auto header = map_markers_.header;
    header.stamp = now();
    map_image_pub_->publish(*cv_bridge::CvImage(header, "bgr8", preview).toImageMsg());
  }

  void publish_map()
  {
    markers_pub_->publish(map_markers_);
    if (map_markers_.markers.empty() || marker_child_prefix_.empty()) {
      return;
    }
    std::vector<geometry_msgs::msg::TransformStamped> marker_transforms;
    for (const auto & marker : map_markers_.markers) {
      geometry_msgs::msg::TransformStamped transform;
      transform.header.frame_id = markers_parent_frame_.empty() ? frame_id_ : markers_parent_frame_;
      transform.child_frame_id = marker_child_prefix_ + std::to_string(marker.id);
      transform.transform.translation.x = marker.pose.position.x;
      transform.transform.translation.y = marker.pose.position.y;
      transform.transform.translation.z = marker.pose.position.z;
      transform.transform.rotation = marker.pose.orientation;
      marker_transforms.push_back(std::move(transform));
    }
    static_transform_broadcaster_->sendTransform(marker_transforms);
  }

  std::optional<geometry_msgs::msg::Quaternion> find_vertical(
    const std::string & camera_frame, const rclcpp::Time & stamp)
  {
    if (known_vertical_.empty()) {
      return std::nullopt;
    }
    try {
      if (tf_buffer_.canTransform(camera_frame, known_vertical_, stamp)) {
        return tf_buffer_.lookupTransform(camera_frame, known_vertical_, stamp).transform.rotation;
      }
      if (imu_ && imu_->orientation_covariance[0] != -1.0 && !imu_->header.frame_id.empty()) {
        const rclcpp::Time imu_stamp(imu_->header.stamp, stamp.get_clock_type());
        tf2::Quaternion enu_from_body;
        tf2::fromMsg(imu_->orientation, enu_from_body);
        const double norm = enu_from_body.length2();
        if (std::abs((stamp - imu_stamp).seconds()) <= 0.1 && std::isfinite(norm) && norm > 0.0 &&
          tf_buffer_.canTransform(camera_frame, imu_->header.frame_id, tf2::TimePointZero))
        {
          const auto extrinsic = tf_buffer_.lookupTransform(
            camera_frame, imu_->header.frame_id, tf2::TimePointZero);
          tf2::Quaternion camera_from_body;
          tf2::fromMsg(extrinsic.transform.rotation, camera_from_body);
          // MAVROS reports the body orientation in ENU, even when local XY is invalid.
          return tf2::toMsg(camera_from_body * enu_from_body.normalized().inverse());
        }
      }
      if (tf_buffer_.canTransform(camera_frame, known_vertical_, tf2::TimePointZero)) {
        const auto latest = tf_buffer_.lookupTransform(camera_frame, known_vertical_, tf2::TimePointZero);
        const rclcpp::Time tf_stamp(latest.header.stamp, stamp.get_clock_type());
        if (tf_stamp.nanoseconds() == 0 || std::abs((stamp - tf_stamp).seconds()) <= 0.1) {
          return latest.transform.rotation;
        }
      }
    } catch (const tf2::TransformException & error) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
        "Known vertical transform unavailable: %s", error.what());
    }
    return std::nullopt;
  }

  void process(const MarkerArray & detected)
  {
    if (!camera_info_ || map_markers_.markers.empty() || detected.markers.empty() ||
      detected.header.frame_id != camera_info_->header.frame_id ||
      camera_info_->k[0] <= 0.0 || camera_info_->k[4] <= 0.0)
    {
      return;
    }
    const rclcpp::Time markers_stamp(detected.header.stamp, get_clock()->get_clock_type());
    try {
      matched_object_points_.clear();
      matched_image_points_.clear();
      for (const auto & marker : detected.markers) {
        if (marker.id >= marker_indices_.size() || marker_indices_[marker.id] < 0) {
          continue;
        }
        const auto & corners = object_points_[marker_indices_[marker.id]];
        matched_object_points_.insert(matched_object_points_.end(), corners.begin(), corners.end());
        matched_image_points_.emplace_back(marker.c1.x, marker.c1.y);
        matched_image_points_.emplace_back(marker.c2.x, marker.c2.y);
        matched_image_points_.emplace_back(marker.c3.x, marker.c3.y);
        matched_image_points_.emplace_back(marker.c4.x, marker.c4.y);
      }
      const auto matched_markers = matched_object_points_.size() / 4;
      if (matched_markers == 0) {
        return;
      }
      cv::Mat object_points(matched_object_points_), image_points(matched_image_points_);
      cv::Scalar center;
      if (!known_vertical_.empty()) {
        // Solve at the observed corners' centroid so the subsequent tilt correction
        // keeps that point fixed in the image.
        center = cv::mean(object_points);
        cv::subtract(object_points, center, object_points);
      }
      cv::Vec3d rotation, translation;
      if (!cv::solvePnP(object_points, image_points, camera_matrix_, distortion_,
          rotation, translation, false, cv::SOLVEPNP_ITERATIVE) ||
        !std::isfinite(cv::norm(rotation)) || !std::isfinite(cv::norm(translation)) ||
        (!known_vertical_.empty() && translation[2] <= 0.0))
      {
        return;
      }
      geometry_msgs::msg::TransformStamped transform;
      transform.header = detected.header;
      transform.child_frame_id = frame_id_;
      transform.transform.rotation = quaternion_from_rvec(rotation);
      if (const auto vertical = find_vertical(detected.header.frame_id, markers_stamp)) {
        transform.transform.rotation = align_to_vertical(
          transform.transform.rotation, *vertical, flip_vertical_, auto_flip_);
      }
      tf2::Quaternion camera_from_map;
      tf2::fromMsg(transform.transform.rotation, camera_from_map);
      const auto camera_to_map_origin = tf2::Vector3(translation[0], translation[1], translation[2]) -
        tf2::quatRotate(camera_from_map, tf2::Vector3(center[0], center[1], center[2]));
      transform.transform.translation.x = camera_to_map_origin.x();
      transform.transform.translation.y = camera_to_map_origin.y();
      transform.transform.translation.z = camera_to_map_origin.z();
      transform_broadcaster_->sendTransform(transform);

      if (pose_pub_->get_intra_process_subscription_count() > 0 ||
        pose_pub_->get_subscription_count() > 0)
      {
        auto pose = std::make_unique<geometry_msgs::msg::PoseWithCovarianceStamped>();
        pose->header = transform.header;
        pose->pose.pose.position.x = transform.transform.translation.x;
        pose->pose.pose.position.y = transform.transform.translation.y;
        pose->pose.pose.position.z = transform.transform.translation.z;
        pose->pose.pose.orientation = transform.transform.rotation;
        if (put_markers_count_to_covariance_) {
          pose->pose.covariance[0] = static_cast<double>(matched_markers);
        }
        pose_pub_->publish(std::move(pose));
      }
    } catch (const cv::Exception & error) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "OpenCV failed: %s", error.what());
    }
  }

  std::string map_file_, frame_id_, markers_parent_frame_, marker_child_prefix_;
  sensor_msgs::msg::Imu::ConstSharedPtr imu_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  std::string known_vertical_;
  std::string camera_info_topic_, markers_topic_;
  int dictionary_id_{2};
  bool flip_vertical_{false}, auto_flip_{false}, put_markers_count_to_covariance_{false};
  std::vector<int> ids_, marker_indices_;
  std::vector<std::array<cv::Point3f, 4>> object_points_;
  std::vector<cv::Point3f> matched_object_points_;
  std::vector<cv::Point2f> matched_image_points_;
  MarkerArray map_markers_;
#if CLOVER_HAS_MODERN_ARUCO
  cv::aruco::Dictionary dictionary_;
#else
  cv::Ptr<cv::aruco::Dictionary> dictionary_;
#endif
  sensor_msgs::msg::CameraInfo::ConstSharedPtr camera_info_;
  cv::Mat camera_matrix_, distortion_;
  tf2_ros::Buffer tf_buffer_;
  rclcpp::CallbackGroup::SharedPtr tf_callback_group_;
  std::shared_ptr<tf2_ros::TransformListener> transform_listener_;
  std::shared_ptr<tf2_ros::TransformBroadcaster> transform_broadcaster_;
  std::shared_ptr<tf2_ros::StaticTransformBroadcaster> static_transform_broadcaster_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr info_sub_;
  rclcpp::Subscription<MarkerArray>::SharedPtr markers_sub_;
  rclcpp::Publisher<MarkerArray>::SharedPtr markers_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr map_image_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr pose_pub_;
};

}  // namespace aruco_pose

RCLCPP_COMPONENTS_REGISTER_NODE(aruco_pose::ArucoDetectNode)
RCLCPP_COMPONENTS_REGISTER_NODE(aruco_pose::ArucoMapNode)
