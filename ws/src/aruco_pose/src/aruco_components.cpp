#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <type_traits>
#include <message_filters/subscriber.hpp>
#include <message_filters/time_synchronizer.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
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
#include <rcl_interfaces/msg/parameter_descriptor.hpp>
#include <rcl_interfaces/msg/set_parameters_result.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <tf2/LinearMath/Matrix3x3.hpp>
#include <tf2/LinearMath/Quaternion.hpp>
#include <tf2/LinearMath/Transform.hpp>
#include <tf2/time.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/static_transform_broadcaster.hpp>
#include <tf2_ros/transform_broadcaster.hpp>
#include <tf2_ros/transform_listener.hpp>
#include <clover_msgs/msg/marker.hpp>
#include <clover_msgs/msg/marker_array.hpp>
#include <clover_msgs/srv/set_markers.hpp>

namespace aruco_pose
{

using Marker = clover_msgs::msg::Marker;
using MarkerArray = clover_msgs::msg::MarkerArray;

using Image = sensor_msgs::msg::Image;
using Info = sensor_msgs::msg::CameraInfo;
using Visualization = visualization_msgs::msg::MarkerArray;

Visualization visualize(const MarkerArray & markers, bool map)
{
  using Vis = visualization_msgs::msg::Marker;
  Visualization output;
  output.markers.emplace_back().action = Vis::DELETEALL;
  int index = 0;
  for (const auto & marker : markers.markers) {
    Vis vis;
    vis.header = markers.header;
    vis.id = index++;
    vis.ns = map ? "aruco_map_marker" : "aruco_marker";
    vis.type = Vis::CUBE;
    vis.frame_locked = map;
    vis.scale.x = vis.scale.y = marker.length;
    vis.scale.z = 0.001;
    vis.color.r = 1.0F;
    vis.color.b = vis.color.g = map ? 0.5F : 1.0F;
    vis.color.a = map ? 0.8F : 0.9F;
    vis.pose = marker.pose;
    output.markers.push_back(vis);
    if (!map) {
      vis.ns = "aruco_marker_label";
      vis.type = Vis::TEXT_VIEW_FACING;
      vis.scale.z = marker.length * 0.6;
      vis.color.r = vis.color.g = vis.color.b = 0;
      vis.color.a = 1;
      vis.text = std::to_string(marker.id);
      output.markers.push_back(vis);
    }
  }
  return output;
}

// Clip in camera coordinates before projection, as in Clover's draw.cpp.
void draw_axis(cv::Mat & image, const cv::Mat & matrix, const cv::Mat & distortion,
  const cv::Vec3d & rotation, const cv::Vec3d & origin, double length)
{
  cv::Matx33d orientation;
  cv::Rodrigues(rotation, orientation);
  const cv::Scalar colors[] = {{0, 0, 255}, {0, 255, 0}, {255, 0, 0}};
  for (int i = 0; i < 3; ++i) {
    const cv::Vec3d axis(orientation(0, i), orientation(1, i), orientation(2, i));
    cv::Vec3d a = origin, b = a + axis * length;
    if (a[2] < 0.1 && b[2] < 0.1) {
      continue;
    }
    if (a[2] < 0.1 || b[2] < 0.1) {
      const auto cut = a + (b - a) * ((0.1 - a[2]) / (b[2] - a[2]));
      (a[2] < 0.1 ? a : b) = cut;
    }
    std::vector<cv::Point3d> line{cv::Point3d(a), cv::Point3d(b)};
    std::vector<cv::Point2d> points;
    cv::projectPoints(line, cv::Vec3d(), cv::Vec3d(), matrix, distortion, points);
    cv::line(image, points[0], points[1], colors[i], 3);
  }
}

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

std::optional<geometry_msgs::msg::Quaternion> find_vertical(
  rclcpp::Node & node, const tf2_ros::Buffer & buffer, const std::string & camera_frame,
  const std::string & known_vertical, const rclcpp::Time & stamp)
{
  if (known_vertical.empty()) {
    return std::nullopt;
  }
  try {
    if (buffer.canTransform(camera_frame, known_vertical, stamp)) {
      return buffer.lookupTransform(camera_frame, known_vertical, stamp).transform.rotation;
    }
    // The camera stamp can lead MAVROS attitude. Never wait for the next IMU sample.
    const auto latest = buffer.lookupTransform(camera_frame, known_vertical, tf2::TimePointZero);
    const double age = (stamp - rclcpp::Time(latest.header.stamp)).seconds();
    if (std::abs(age) <= 0.5) {
      return latest.transform.rotation;
    }
    RCLCPP_WARN_THROTTLE(node.get_logger(), *node.get_clock(), 5000,
      "Known vertical transform outside camera time window (age %.3f s)", age);
  } catch (const tf2::TransformException & error) {
    RCLCPP_WARN_THROTTLE(node.get_logger(), *node.get_clock(), 5000,
      "Known vertical transform unavailable: %s", error.what());
  }
  return std::nullopt;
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
    // OpenCV's thread pool is shared by every component in the camera container.
    rcl_interfaces::msg::ParameterDescriptor threads_descriptor;
    threads_descriptor.read_only = true;
    const int cv_threads = declare_parameter<int>("cv_threads", 2, threads_descriptor);
    if (cv_threads < 0) {
      throw std::invalid_argument("cv_threads must be nonnegative");
    }
    if (cv_threads > 0) {
      cv::setNumThreads(cv_threads);
    }
    enabled_ = declare_parameter<bool>("enabled", true);
    estimate_poses_ = declare_parameter<bool>("estimate_poses", true);
    estimate_map_marker_poses_ = declare_parameter<bool>("estimate_map_marker_poses", false);
    send_tf_ = declare_parameter<bool>("send_tf", true);
    use_map_markers_ = declare_parameter<bool>("use_map_markers", false);
    waiting_for_map_ = use_map_markers_;
    length_ = declare_parameter<double>("length", 0.22);
    dictionary_id_ = declare_parameter<int>("dictionary", 2);
    frame_prefix_ = declare_parameter<std::string>("frame_id_prefix", "aruco_");
    image_topic_ = declare_parameter<std::string>("image_topic", "/main_camera/image_raw");
    camera_info_topic_ = declare_parameter<std::string>(
      "camera_info_topic", "/main_camera/camera_info");
    known_vertical_ = declare_parameter<std::string>("known_vertical", "");
    flip_vertical_ = declare_parameter<bool>("flip_vertical", false);
    auto_flip_ = declare_parameter<bool>("auto_flip", false);
    declare_parameter<double>("transform_timeout", 0.0);  // Legacy parameter, lookups never wait.
    for (const auto & [name, value] : get_node_parameters_interface()->get_parameter_overrides()) {
      if (name.starts_with("length_override.")) {
        const auto id = std::stoi(name.substr(16));
        const auto length = declare_parameter<double>(name, 0.0);
        if (!std::isfinite(length) || length <= 0) {
          throw std::invalid_argument("Invalid marker length override");
        }
        length_overrides_[id] = length;
      }
    }
    dictionary_ = cv::aruco::getPredefinedDictionary(
      static_cast<cv::aruco::PREDEFINED_DICTIONARY_NAME>(dictionary_id_));
    parameters_.cornerRefinementMethod = cv::aruco::CORNER_REFINE_SUBPIX;
    configure({}, true);

    const auto qos = rclcpp::SensorDataQoS().keep_last(1);
    const auto reliable_qos = rclcpp::QoS(1).transient_local();
    marker_pub_ = create_publisher<MarkerArray>("/aruco_detect/markers", qos);
    debug_pub_ = create_publisher<sensor_msgs::msg::Image>("/aruco_detect/debug", qos);
    marker_map_sub_ = create_subscription<MarkerArray>(
      "/aruco_map/map", reliable_qos,
      [this](MarkerArray::ConstSharedPtr message) { receive_map(*message); });
    vis_pub_ = create_publisher<Visualization>("/aruco_detect/visualization", 1);
    image_sub_.subscribe(this, image_topic_, qos.get_rmw_qos_profile());
    info_sub_.subscribe(this, camera_info_topic_, qos.get_rmw_qos_profile());
    sync_.registerCallback(std::bind(&ArucoDetectNode::detect, this,
      std::placeholders::_1, std::placeholders::_2));
    set_length_service_ = create_service<clover_msgs::srv::SetMarkers>(
      "/aruco_detect/set_length_override",
      [this](clover_msgs::srv::SetMarkers::Request::SharedPtr request,
        clover_msgs::srv::SetMarkers::Response::SharedPtr response) {
        set_marker_lengths(*request, *response);
      });
    transform_listener_ = std::make_shared<tf2_ros::TransformListener>(tf_buffer_, this, true);
    transform_broadcaster_ = std::make_shared<tf2_ros::TransformBroadcaster>(this);
    set_parameters_callback_handle_ = add_on_set_parameters_callback(
      [this](const std::vector<rclcpp::Parameter> & params) {
        rcl_interfaces::msg::SetParametersResult result;
        try {
          configure(params, false);
          result.successful = true;
        } catch (const std::exception & error) {
          result.successful = false;
          result.reason = error.what();
        }
        return result;
      });
    RCLCPP_INFO(get_logger(), "ArUco detector ready with dictionary %d", dictionary_id_);
  }

private:
  void configure(const std::vector<rclcpp::Parameter> & params, bool initial)
  {
    auto p = parameters_;
    auto field = [&](const char * name, auto & value) {
        using T = std::decay_t<decltype(value)>;
        using Param = std::conditional_t<std::is_floating_point_v<T>, double, T>;
        if (initial) {
          value = declare_parameter<Param>(name, value);
        } else {
          for (const auto & parameter : params) {
            if (parameter.get_name() == name) {
              value = parameter.get_value<Param>();
            }
          }
        }
        if (!std::isfinite(value)) {
          throw std::invalid_argument(name);
        }
      };
    field("adaptiveThreshConstant", p.adaptiveThreshConstant);
    field("adaptiveThreshWinSizeMin", p.adaptiveThreshWinSizeMin);
    field("adaptiveThreshWinSizeMax", p.adaptiveThreshWinSizeMax);
    field("adaptiveThreshWinSizeStep", p.adaptiveThreshWinSizeStep);
    field("cornerRefinementMaxIterations", p.cornerRefinementMaxIterations);
    field("cornerRefinementMethod", p.cornerRefinementMethod);
    field("cornerRefinementMinAccuracy", p.cornerRefinementMinAccuracy);
    field("cornerRefinementWinSize", p.cornerRefinementWinSize);
    field("detectInvertedMarker", p.detectInvertedMarker);
    field("errorCorrectionRate", p.errorCorrectionRate);
    field("minCornerDistanceRate", p.minCornerDistanceRate);
    field("markerBorderBits", p.markerBorderBits);
    field("maxErroneousBitsInBorderRate", p.maxErroneousBitsInBorderRate);
    field("minDistanceToBorder", p.minDistanceToBorder);
    field("minMarkerDistanceRate", p.minMarkerDistanceRate);
    field("minMarkerPerimeterRate", p.minMarkerPerimeterRate);
    field("maxMarkerPerimeterRate", p.maxMarkerPerimeterRate);
    field("minOtsuStdDev", p.minOtsuStdDev);
    field("perspectiveRemoveIgnoredMarginPerCell", p.perspectiveRemoveIgnoredMarginPerCell);
    field("perspectiveRemovePixelPerCell", p.perspectiveRemovePixelPerCell);
    field("polygonalApproxAccuracyRate", p.polygonalApproxAccuracyRate);
    field("aprilTagQuadDecimate", p.aprilTagQuadDecimate);
    field("aprilTagQuadSigma", p.aprilTagQuadSigma);
    if (p.cornerRefinementMethod < 0 || p.cornerRefinementMethod > 3 ||
      p.adaptiveThreshWinSizeMin < 3 || p.adaptiveThreshWinSizeMax < p.adaptiveThreshWinSizeMin ||
      p.adaptiveThreshWinSizeStep < 1 || p.cornerRefinementMaxIterations < 1 ||
      p.cornerRefinementWinSize < 1 || p.cornerRefinementMinAccuracy <= 0 ||
      p.markerBorderBits < 1 || p.perspectiveRemovePixelPerCell < 1 ||
      p.minMarkerPerimeterRate < 0 || p.maxMarkerPerimeterRate < p.minMarkerPerimeterRate ||
      p.polygonalApproxAccuracyRate <= 0)
    {
      throw std::invalid_argument("Invalid ArUco detector parameters");
    }
    for (const auto & param : params) {
      if ((param.get_name() == "length" || param.get_name().starts_with("length_override.")) &&
        (!std::isfinite(param.as_double()) || param.as_double() < 0))
      {
        throw std::invalid_argument("Invalid marker length");
      }
    }
#if CLOVER_HAS_MODERN_ARUCO
    detector_ = std::make_unique<cv::aruco::ArucoDetector>(dictionary_, p);
#else
    detector_parameters_ = cv::makePtr<cv::aruco::DetectorParameters>(p);
#endif
    parameters_ = p;
    for (const auto & param : params) {
      if (param.get_name() == "enabled") enabled_ = param.as_bool();
      if (param.get_name() == "length") length_ = param.as_double();
      if (param.get_name() == "estimate_poses") estimate_poses_ = param.as_bool();
      if (param.get_name() == "estimate_map_marker_poses") estimate_map_marker_poses_ = param.as_bool();
      if (param.get_name() == "send_tf") send_tf_ = param.as_bool();
      if (param.get_name().starts_with("length_override.")) {
        length_overrides_[std::stoi(param.get_name().substr(16))] = param.as_double();
      }
    }
  }

  void receive_map(const MarkerArray & map)
  {
    map_ids_.clear();
    map_lengths_.clear();
    for (const auto & marker : map.markers) {
      map_ids_.insert(marker.id);
      if (use_map_markers_) {
        map_lengths_[marker.id] = marker.length;
      }
    }
    waiting_for_map_ = false;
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

  void detect(const Image::ConstSharedPtr & message, const Info::ConstSharedPtr & info)
  {
    if (!enabled_ || waiting_for_map_ || length_ <= 0 || message->header.frame_id != info->header.frame_id) {
      return;
    }
    const bool publish_debug = debug_pub_->get_subscription_count() > 0;
    const bool estimate_pose = estimate_poses_ && info->k[0] > 0 && info->k[4] > 0;
    const bool publish_visualization = estimate_pose && vis_pub_->get_subscription_count() > 0;
    try {
      const auto shared_image = cv_bridge::toCvShare(message, "mono8");
      const auto & grayscale = shared_image->image;
      std::vector<int> ids;
      std::vector<std::vector<cv::Point2f>> corners;
#if CLOVER_HAS_MODERN_ARUCO
      detector_->detectMarkers(grayscale, corners, ids);
#else
      cv::aruco::detectMarkers(grayscale, dictionary_, corners, ids, detector_parameters_);
#endif
      auto output = std::make_unique<MarkerArray>();
      output->header = message->header;
      output->markers.reserve(ids.size());
      // The board solver only needs corners, even with external marker subscribers.
      const bool need_map_poses = estimate_map_marker_poses_ || publish_debug || publish_visualization;
      const auto needs_pose = [&](int id) {
          return estimate_pose && (need_map_poses || !map_ids_.contains(id));
        };
      const bool any_pose = std::any_of(ids.begin(), ids.end(), needs_pose);
      const auto camera = any_pose ? camera_matrix(*info) : cv::Mat{};
      const auto distortion = any_pose ? distortion_coefficients(*info) : cv::Mat{};
      std::optional<geometry_msgs::msg::Quaternion> vertical;
      if (any_pose) {
        vertical = find_vertical(*this, tf_buffer_, message->header.frame_id, known_vertical_,
          rclcpp::Time(message->header.stamp));
      }
      std::vector<geometry_msgs::msg::TransformStamped> transforms;
      std::unordered_set<int> sent;
      cv::Mat debug;
      if (publish_debug) {
        debug = cv_bridge::toCvCopy(message, "bgr8")->image;
        cv::aruco::drawDetectedMarkers(debug, corners, ids);
      }
      for (size_t index = 0; index < ids.size(); ++index) {
        Marker marker;
        marker.id = static_cast<uint32_t>(ids[index]);
        const int id = ids[index];
        marker.length = length_overrides_.contains(id) ? length_overrides_.at(id) :
          (map_lengths_.contains(id) ? map_lengths_.at(id) : length_);
        set_marker_corners(marker, corners[index]);
        cv::Vec3d rotation, translation;
        if (needs_pose(id)) {
          const float half = marker.length / 2.0F;
          const std::array<cv::Point3f, 4> square{{
            {-half, half, 0.0F}, {half, half, 0.0F}, {half, -half, 0.0F}, {-half, -half, 0.0F}}};
          if (!cv::solvePnP(square, corners[index], camera, distortion,
              rotation, translation, false, cv::SOLVEPNP_IPPE_SQUARE) ||
            !std::isfinite(cv::norm(rotation)) || !std::isfinite(cv::norm(translation)) ||
            translation[2] <= 0.0)
          {
            output->markers.push_back(std::move(marker));
            continue;
          }
          marker.pose.position.x = translation[0];
          marker.pose.position.y = translation[1];
          marker.pose.position.z = translation[2];
          marker.pose.orientation = quaternion_from_rvec(rotation);
          if (vertical) {
            marker.pose.orientation = align_to_vertical(
              marker.pose.orientation, *vertical, flip_vertical_, auto_flip_);
          }
          if (send_tf_ && !map_ids_.contains(id) && sent.insert(id).second) {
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
            draw_axis(debug, camera, distortion, rotation, translation, marker.length);
          }
        }
        output->markers.push_back(std::move(marker));
      }
      if (!transforms.empty()) {
        transform_broadcaster_->sendTransform(transforms);
      }
      if (publish_visualization) {
        vis_pub_->publish(visualize(*output, false));
      }
      marker_pub_->publish(std::move(output));
      if (publish_debug) {
        debug_pub_->publish(*cv_bridge::CvImage(message->header, "bgr8", debug).toImageMsg());
      }
    } catch (const cv_bridge::Exception & error) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "Image conversion failed: %s", error.what());
    } catch (const cv::Exception & error) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "OpenCV failed: %s", error.what());
    }
  }

  bool enabled_{true}, estimate_poses_{true}, send_tf_{true}, use_map_markers_{false};
  bool estimate_map_marker_poses_{false};
  bool flip_vertical_{false}, auto_flip_{false};
  bool waiting_for_map_{false};
  double length_{0.22};
  int dictionary_id_{2};
  std::string frame_prefix_, image_topic_, camera_info_topic_;
  std::string known_vertical_;
  std::unordered_set<int> map_ids_;
  std::unordered_map<int, double> length_overrides_;
  std::unordered_map<int, double> map_lengths_;
  cv::aruco::DetectorParameters parameters_;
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
  tf2_ros::Buffer tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> transform_listener_;
  std::shared_ptr<tf2_ros::TransformBroadcaster> transform_broadcaster_;
  message_filters::Subscriber<Image> image_sub_;
  message_filters::Subscriber<Info> info_sub_;
  message_filters::TimeSynchronizer<Image, Info> sync_{image_sub_, info_sub_, 3};
  rclcpp::Publisher<Visualization>::SharedPtr vis_pub_;
  rclcpp::Subscription<MarkerArray>::SharedPtr marker_map_sub_;
  rclcpp::Publisher<MarkerArray>::SharedPtr marker_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr debug_pub_;
  rclcpp::Service<clover_msgs::srv::SetMarkers>::SharedPtr set_length_service_;
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr set_parameters_callback_handle_;
};

class ArucoMapNode final : public rclcpp::Node
{
public:
  explicit ArucoMapNode(const rclcpp::NodeOptions & options)
  : Node("aruco_map", options), tf_buffer_(get_clock())
  {
    map_file_ = declare_parameter<std::string>("map", "");
    enabled_ = declare_parameter<bool>("enabled", true);
    image_axis_ = declare_parameter<bool>("image_axis", true);
    const int width = declare_parameter<int>("image_width", 2000);
    const int height = declare_parameter<int>("image_height", 2000);
    margin_ = declare_parameter<int>("image_margin", 200);
    if (margin_ < 0 || std::min(width, height) <= 2 * margin_) {
      throw std::invalid_argument("Invalid ArUco map image dimensions");
    }
    image_size_ = cv::Size(width, height);
    const auto type = declare_parameter<std::string>("type", "map");
    frame_id_ = declare_parameter<std::string>("frame_id", "aruco_map");
    markers_parent_frame_ = declare_parameter<std::string>("markers.frame_id", frame_id_);
    marker_child_prefix_ = declare_parameter<std::string>("markers.child_frame_id_prefix", "");
    known_vertical_ = declare_parameter<std::string>("known_vertical", "");
    flip_vertical_ = declare_parameter<bool>("flip_vertical", false);
    auto_flip_ = declare_parameter<bool>("auto_flip", false);
    put_markers_count_to_covariance_ = declare_parameter<bool>(
      "put_markers_count_to_covariance", false);
    max_reprojection_error_ = declare_parameter<double>("max_reprojection_error", 5.0);
    const int min_markers = declare_parameter<int>("min_markers", 1);
    if (!std::isfinite(max_reprojection_error_) || max_reprojection_error_ < 0.0 ||
      min_markers < 1)
    {
      throw std::invalid_argument("Expected max_reprojection_error >= 0 and min_markers >= 1");
    }
    min_markers_ = static_cast<size_t>(min_markers);
    dictionary_id_ = declare_parameter<int>("dictionary", 2);
    camera_info_topic_ = declare_parameter<std::string>(
      "camera_info_topic", "/main_camera/camera_info");
    markers_topic_ = declare_parameter<std::string>("markers_topic", "/aruco_detect/markers");
    dictionary_ = cv::aruco::getPredefinedDictionary(
      static_cast<cv::aruco::PREDEFINED_DICTIONARY_NAME>(dictionary_id_));
    if (type == "gridboard") {
      create_grid();
    } else if (type == "map") {
      load_map(map_file_);
    } else {
      throw std::invalid_argument("Unknown ArUco map type");
    }

    const auto qos = rclcpp::SensorDataQoS().keep_last(1);
    markers_pub_ = create_publisher<MarkerArray>(
      "/aruco_map/map", rclcpp::QoS(1).transient_local());
    map_image_pub_ = create_publisher<sensor_msgs::msg::Image>(
      "/aruco_map/image", rclcpp::QoS(1).transient_local());
    pose_pub_ = create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>(
      "/aruco_map/pose", qos);
    vis_pub_ = create_publisher<Visualization>("/aruco_map/visualization", rclcpp::QoS(1).transient_local());
    debug_pub_ = create_publisher<Image>("/aruco_map/debug", qos);
    const auto image_topic = declare_parameter<std::string>("image_topic", "/main_camera/image_raw");
    images_.subscribe(this, image_topic, qos.get_rmw_qos_profile());
    infos_.subscribe(this, camera_info_topic_, qos.get_rmw_qos_profile());
    markers_sub_.subscribe(this, markers_topic_, qos.get_rmw_qos_profile());
    sync_.registerCallback(std::bind(&ArucoMapNode::process, this,
      std::placeholders::_1, std::placeholders::_2, std::placeholders::_3));
    transform_broadcaster_ = std::make_shared<tf2_ros::TransformBroadcaster>(this);
    static_transform_broadcaster_ =
      std::make_shared<tf2_ros::StaticTransformBroadcaster>(this);
    transform_listener_ = std::make_shared<tf2_ros::TransformListener>(tf_buffer_, this, true);
    publish_map();
    publish_map_image();
    params_ = add_on_set_parameters_callback(
      [this, type](const std::vector<rclcpp::Parameter> & params) {
        rcl_interfaces::msg::SetParametersResult result;
        try {
          auto path = map_file_;
          bool axis = image_axis_, enabled = enabled_;
          for (const auto & param : params) {
            if (param.get_name() == "enabled") enabled = param.as_bool();
            if (param.get_name() == "image_axis") axis = param.as_bool();
            if (param.get_name() == "map" && type == "map") path = param.as_string();
          }
          const bool reload = path != map_file_;
          if (reload) {
            load_map(path);
            map_file_ = path;
            publish_map();
          }
          enabled_ = enabled;
          if (reload || image_axis_ != axis) {
            image_axis_ = axis;
            publish_map_image();
          }
          result.successful = true;
        } catch (const std::exception & error) {
          result.successful = false;
          result.reason = error.what();
        }
        return result;
      });
    RCLCPP_INFO(get_logger(), "Loaded %zu ArUco map markers from '%s'",
      map_markers_.markers.size(), map_file_.c_str());
  }

private:
  void create_grid()
  {
    const int width = declare_parameter<int>("markers_x", 10);
    const int height = declare_parameter<int>("markers_y", 10);
    const int first = declare_parameter<int>("first_marker", 0);
    const auto length = declare_parameter<double>("markers_side", 0.0);
    const auto dx = length + declare_parameter<double>("markers_sep_x", 0.0);
    const auto dy = length + declare_parameter<double>("markers_sep_y", 0.0);
    const auto ids = declare_parameter<std::vector<int64_t>>("marker_ids", std::vector<int64_t>{});
    if (width <= 0 || height <= 0 || length <= 0 ||
      (!ids.empty() && ids.size() != static_cast<size_t>(width) * height))
    {
      throw std::invalid_argument("Invalid gridboard dimensions or marker_ids");
    }
    std::stringstream grid;
    grid.precision(17);
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        const int i = y * width + x;
        grid << (ids.empty() ? first + i : ids[i]) << ' ' << length << ' '
             << x * dx << ' ' << (height - y - 1) * dy << '\n';
      }
    }
    read_markers(grid);
  }

  void load_map(const std::string & path)
  {
    std::ifstream input(path);
    if (!input && !path.empty()) {
      throw std::runtime_error("Unable to open ArUco map: " + path);
    }
    read_markers(input);
  }

  void read_markers(std::istream & input)
  {
    ids_.clear();
    object_points_.clear();
    map_markers_.markers.clear();
    board_.reset();
#if CLOVER_HAS_MODERN_ARUCO
    const int dictionary_size = dictionary_.bytesList.rows;
#else
    const int dictionary_size = dictionary_->bytesList.rows;
#endif
    std::unordered_set<int> seen;
    std::string line;
    while (std::getline(input, line)) {
      std::istringstream parser(line);
      int id;
      if (!(parser >> id)) {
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
        !std::isfinite(pitch) || !std::isfinite(roll) || !seen.insert(id).second)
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
      ids_.push_back(id);
      const double half = length / 2.0;
      const std::array<tf2::Vector3, 4> local_points{{
        {-half, half, 0.0}, {half, half, 0.0}, {half, -half, 0.0}, {-half, -half, 0.0}}};
      auto & object_points = object_points_.emplace_back(4);
      const tf2::Transform transform(orientation, tf2::Vector3(x, y, z));
      for (size_t i = 0; i < local_points.size(); ++i) {
        const auto world = transform * local_points[i];
        object_points[i] = cv::Point3f(
          static_cast<float>(world.x()), static_cast<float>(world.y()),
          static_cast<float>(world.z()));
      }
    }
    map_markers_.header.frame_id = frame_id_;
    if (!ids_.empty()) {
#if CLOVER_HAS_MODERN_ARUCO
      board_ = cv::makePtr<cv::aruco::Board>(object_points_, dictionary_, ids_);
#else
      board_ = cv::aruco::Board::create(object_points_, dictionary_, ids_);
#endif
    }
  }

  void publish_map_image()
  {
    if (ids_.empty()) {
      return;
    }
    const auto & first = object_points_.front().front();
    cv::Point2f lower(first.x, first.y), upper = lower;
    for (const auto & corners : object_points_) {
      for (const auto & point : corners) {
        lower.x = std::min(lower.x, point.x);
        lower.y = std::min(lower.y, point.y);
        upper.x = std::max(upper.x, point.x);
        upper.y = std::max(upper.y, point.y);
      }
    }
    const cv::Point2f span = upper - lower;
    const float scale = std::min((image_size_.width - 2 * margin_) / std::max(span.x, 1e-6F),
      (image_size_.height - 2 * margin_) / std::max(span.y, 1e-6F));
    const cv::Point2f offset((image_size_.width - span.x * scale) / 2,
      (image_size_.height - span.y * scale) / 2);
    const auto to_pixel = [&](float wx, float wy) {
        return offset + cv::Point2f(wx - lower.x, upper.y - wy) * scale;
      };
    cv::Mat preview(image_size_, image_axis_ ? CV_8UC3 : CV_8UC1, cv::Scalar::all(255));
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
      const int marker_size = std::max(10, cvRound(cv::norm(target[2] - target[0]) / std::sqrt(2.0)));
      const cv::Point2f source[] = {{-0.5f, -0.5f}, {marker_size - 0.5f, -0.5f},
        {marker_size - 0.5f, marker_size - 0.5f}};
      cv::Mat marker_gray;
#if CLOVER_HAS_MODERN_ARUCO
      cv::aruco::generateImageMarker(dictionary_, ids_[i], marker_size, marker_gray);
#else
      cv::aruco::drawMarker(dictionary_, ids_[i], marker_size, marker_gray);
#endif
      if (image_axis_) {
        cv::cvtColor(marker_gray, marker_gray, cv::COLOR_GRAY2RGB);
      }
      const cv::Point2f fourth = target[0] + target[2] - target[1];
      const auto bounds = cv::boundingRect(std::vector<cv::Point2f>{
        target[0], target[1], target[2], fourth}) & cv::Rect(cv::Point(), image_size_);
      if (bounds.empty()) {
        continue;
      }
      for (auto & point : target) {
        point -= cv::Point2f(bounds.tl());
      }
      cv::Mat roi = preview(bounds);
      cv::warpAffine(marker_gray, roi, cv::getAffineTransform(source, target),
        roi.size(), cv::INTER_LINEAR, cv::BORDER_TRANSPARENT);
    }

    if (image_axis_) {
      const cv::Point center = to_pixel(0, 0);
      const cv::Point axes[] = {{300, 0}, {0, -300}, {-150, 150}};
      const cv::Point labels[] = {{270, 50}, {25, -270}, {-160, 115}};
      const cv::Scalar colors[] = {{255, 0, 0}, {0, 255, 0}, {0, 0, 255}};
      for (int i = 2; i >= 0; --i) {
        const auto end = center + axes[i];
        const cv::Point2d unit = cv::Point2d(axes[i]) / cv::norm(axes[i]);
        const cv::Point side = cv::Point2d(-unit.y, unit.x) * 14;
        const cv::Point tip = cv::Point2d(end) + unit * 55;
        cv::fillConvexPoly(preview, std::vector<cv::Point>{end + side, end - side, tip}, colors[i]);
        cv::putText(preview, std::string(1, "XYZ"[i]), center + labels[i],
          cv::FONT_HERSHEY_SIMPLEX, 1.2, colors[i], 7);
        cv::line(preview, center, end, colors[i], 10);
      }
    }
    auto header = map_markers_.header;
    header.stamp = now();
    const auto encoding = image_axis_ ? "rgb8" : "mono8";
    map_image_pub_->publish(*cv_bridge::CvImage(header, encoding, preview).toImageMsg());
  }

  void publish_map()
  {
    vis_pub_->publish(visualize(map_markers_, true));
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

  void process(const Image::ConstSharedPtr & image, const Info::ConstSharedPtr & info,
    const MarkerArray::ConstSharedPtr & markers)
  {
    if (!enabled_ || !board_ || markers->header.frame_id != info->header.frame_id ||
      info->header.frame_id != image->header.frame_id || info->k[0] <= 0 || info->k[4] <= 0)
    {
      return;
    }
    try {
      camera_matrix_ = camera_matrix(*info);
      distortion_ = distortion_coefficients(*info);
      std::vector<std::vector<cv::Point2f>> corners;
      std::vector<int> ids;
      for (const auto & marker : markers->markers) {
        ids.push_back(marker.id);
        corners.push_back({{marker.c1.x, marker.c1.y}, {marker.c2.x, marker.c2.y},
          {marker.c3.x, marker.c3.y}, {marker.c4.x, marker.c4.y}});
      }
      cv::Vec3d rotation, translation;
      const bool valid = !ids.empty() && estimate(*markers, corners, ids, rotation, translation);
      if (debug_pub_->get_subscription_count() > 0) {
        auto debug = cv_bridge::toCvCopy(image, "bgr8");
        cv::aruco::drawDetectedMarkers(debug->image, corners, ids);
        if (valid) {
          draw_axis(debug->image, camera_matrix_, distortion_, rotation, translation, 1.0);
        }
        debug_pub_->publish(*debug->toImageMsg());
      }
    } catch (const std::exception & error) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "Board pose failed: %s", error.what());
    }
  }

  struct BoardFit
  {
    cv::Vec3d rotation, translation;
    cv::Scalar center;
    double rms{0.0}, worst_marker_rms{0.0};
  };

  static double marker_error_sq(const cv::Mat & projected, const cv::Mat & observed, int start)
  {
    return cv::norm(projected.rowRange(start, start + 4),
      observed.rowRange(start, start + 4), cv::NORM_L2SQR);
  }

  bool fit_board(const cv::Mat & object_points, const cv::Mat & image_points, BoardFit & fit) const
  {
    if (object_points.empty()) {
      return false;
    }
    cv::Mat points;
    if (!known_vertical_.empty()) {
      // Recompute the centroid from the original map coordinates on every fit
      // so tilt correction keeps the observed inliers fixed in the image.
      fit.center = cv::mean(object_points);
      cv::subtract(object_points, fit.center, points);
    } else {
      points = object_points;
    }
    if (!cv::solvePnP(points, image_points, camera_matrix_, distortion_,
        fit.rotation, fit.translation, false, cv::SOLVEPNP_ITERATIVE) ||
      !std::isfinite(cv::norm(fit.rotation)) || !std::isfinite(cv::norm(fit.translation)))
    {
      return false;
    }
    if (max_reprojection_error_ == 0.0) {
      return true;
    }

    cv::Mat projected;
    cv::projectPoints(points, fit.rotation, fit.translation, camera_matrix_, distortion_, projected);
    double sum_sq = 0.0, worst_sq = 0.0;
    for (int i = 0; i < projected.rows; i += 4) {
      const double error_sq = marker_error_sq(projected, image_points, i);
      sum_sq += error_sq;
      worst_sq = std::max(worst_sq, error_sq);
    }
    fit.worst_marker_rms = std::sqrt(worst_sq / 4);
    fit.rms = std::sqrt(sum_sq / points.total());
    return std::isfinite(fit.rms);
  }

  bool retain_inlier_markers(cv::Mat & object_points, cv::Mat & image_points) const
  {
    cv::Vec3d rotation, translation;
    std::vector<int> inliers;
    if (!cv::solvePnPRansac(object_points, image_points, camera_matrix_, distortion_,
        rotation, translation, false, 40, static_cast<float>(max_reprojection_error_),
        0.99, inliers, cv::SOLVEPNP_AP3P))
    {
      return false;
    }

    // Seed the iterative fit only with markers whose four corners agree with RANSAC.
    std::vector<int> counts(object_points.total() / 4);
    for (const int index : inliers) {
      ++counts[index / 4];
    }
    cv::Mat objects, pixels;
    const auto keep_marker = [&](int start) {
        objects.push_back(object_points.rowRange(start, start + 4));
        pixels.push_back(image_points.rowRange(start, start + 4));
      };
    for (int i = 0; i < object_points.rows; i += 4) {
      if (counts[i / 4] == 4) {
        keep_marker(i);
      }
    }

    // One noisy corner may miss the initial hypothesis. Score every original marker
    // against the refined pose, using the same origin as the subset fit.
    BoardFit refined;
    if (!fit_board(objects, pixels, refined)) {
      return false;
    }
    cv::Mat projected;
    cv::projectPoints(object_points - refined.center, refined.rotation, refined.translation,
      camera_matrix_, distortion_, projected);
    objects.resize(0);
    pixels.resize(0);
    for (int i = 0; i < projected.rows; i += 4) {
      const double rms = std::sqrt(marker_error_sq(projected, image_points, i) / 4);
      if (rms <= max_reprojection_error_) {
        keep_marker(i);
      }
    }
    if (objects.total() / 4 < min_markers_) {
      return false;
    }
    object_points = objects;
    image_points = pixels;
    return true;
  }

  bool estimate(const MarkerArray & detected, const std::vector<std::vector<cv::Point2f>> & corners,
    const std::vector<int> & ids, cv::Vec3d & rotation, cv::Vec3d & translation)
  {
    cv::Mat object_points, image_points;
#if CLOVER_HAS_MODERN_ARUCO
    board_->matchImagePoints(corners, ids, object_points, image_points);
#else
    cv::aruco::getBoardObjectAndImagePoints(board_, corners, ids, object_points, image_points);
#endif
    const auto matched_markers = object_points.total() / 4;
    BoardFit fit;
    if (matched_markers < min_markers_ || !fit_board(object_points, image_points, fit)) {
      return false;
    }
    if (max_reprojection_error_ > 0.0 && matched_markers >= 2 &&
      fit.worst_marker_rms > max_reprojection_error_)
    {
      if (!retain_inlier_markers(object_points, image_points) ||
        !fit_board(object_points, image_points, fit))
      {
        return false;
      }
    }
    if (fit.rms > max_reprojection_error_ ||
      (!known_vertical_.empty() && fit.translation[2] <= 0.0))
    {
      return false;
    }
    rotation = fit.rotation;
    const auto markers_stamp = rclcpp::Time(detected.header.stamp);
    geometry_msgs::msg::TransformStamped transform;
    transform.header = detected.header;
    transform.child_frame_id = frame_id_;
    transform.transform.rotation = quaternion_from_rvec(rotation);
    if (const auto vertical = find_vertical(
        *this, tf_buffer_, detected.header.frame_id, known_vertical_, markers_stamp))
    {
      transform.transform.rotation = align_to_vertical(
        transform.transform.rotation, *vertical, flip_vertical_, auto_flip_);
    }
    tf2::Quaternion camera_from_map;
    tf2::fromMsg(transform.transform.rotation, camera_from_map);
    const auto & center = fit.center;
    const auto & t = fit.translation;
    const auto camera_to_map_origin = tf2::Vector3(t[0], t[1], t[2]) -
      tf2::quatRotate(camera_from_map, tf2::Vector3(center[0], center[1], center[2]));
    transform.transform.translation.x = camera_to_map_origin.x();
    transform.transform.translation.y = camera_to_map_origin.y();
    transform.transform.translation.z = camera_to_map_origin.z();
    translation = cv::Vec3d(camera_to_map_origin.x(), camera_to_map_origin.y(), camera_to_map_origin.z());
    if (!frame_id_.empty()) {
      transform_broadcaster_->sendTransform(transform);
    }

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
        pose->pose.covariance[0] = static_cast<double>(object_points.total() / 4);
      }
      pose_pub_->publish(std::move(pose));
    }
    return true;
  }

  std::string map_file_, frame_id_, markers_parent_frame_, marker_child_prefix_;
  bool enabled_, image_axis_;
  int margin_;
  cv::Size image_size_;
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr params_;
  cv::Ptr<cv::aruco::Board> board_;
  std::string known_vertical_;
  std::string camera_info_topic_, markers_topic_;
  int dictionary_id_{2};
  bool flip_vertical_{false}, auto_flip_{false}, put_markers_count_to_covariance_{false};
  double max_reprojection_error_;
  size_t min_markers_;
  std::vector<int> ids_;
  std::vector<std::vector<cv::Point3f>> object_points_;
  MarkerArray map_markers_;
#if CLOVER_HAS_MODERN_ARUCO
  cv::aruco::Dictionary dictionary_;
#else
  cv::Ptr<cv::aruco::Dictionary> dictionary_;
#endif
  cv::Mat camera_matrix_, distortion_;
  tf2_ros::Buffer tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> transform_listener_;
  std::shared_ptr<tf2_ros::TransformBroadcaster> transform_broadcaster_;
  std::shared_ptr<tf2_ros::StaticTransformBroadcaster> static_transform_broadcaster_;
  message_filters::Subscriber<Image> images_;
  message_filters::Subscriber<Info> infos_;
  message_filters::Subscriber<MarkerArray> markers_sub_;
  message_filters::TimeSynchronizer<Image, Info, MarkerArray> sync_{images_, infos_, markers_sub_, 3};
  rclcpp::Publisher<Visualization>::SharedPtr vis_pub_;
  rclcpp::Publisher<Image>::SharedPtr debug_pub_;
  rclcpp::Publisher<MarkerArray>::SharedPtr markers_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr map_image_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr pose_pub_;
};

}  // namespace aruco_pose

RCLCPP_COMPONENTS_REGISTER_NODE(aruco_pose::ArucoDetectNode)
RCLCPP_COMPONENTS_REGISTER_NODE(aruco_pose::ArucoMapNode)
