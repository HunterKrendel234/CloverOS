// Port of Clover v0.24 aruco_pose, Copyright (C) 2018 Copter Express Technologies.
// Distributed under the MIT License (https://opensource.org/licenses/MIT).

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <cv_bridge/cv_bridge.hpp>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <message_filters/subscriber.hpp>
#include <message_filters/time_synchronizer.hpp>
#include <opencv2/core/utility.hpp>
#include <opencv2/imgproc.hpp>
#include <rcl_interfaces/msg/set_parameters_result.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/static_transform_broadcaster.hpp>
#include <tf2_ros/transform_broadcaster.hpp>
#include <tf2_ros/transform_listener.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <clover_msgs/msg/marker.hpp>
#include <clover_msgs/msg/marker_array.hpp>
#include <clover_msgs/srv/set_markers.hpp>

#include "detector_parameters.hpp"
#include "pose.hpp"

namespace aruco_pose
{
using Image = sensor_msgs::msg::Image;
using CameraInfo = sensor_msgs::msg::CameraInfo;
using Marker = clover_msgs::msg::Marker;
using MarkerArray = clover_msgs::msg::MarkerArray;
using VisMarker = visualization_msgs::msg::Marker;
using Visualization = visualization_msgs::msg::MarkerArray;
using Transform = geometry_msgs::msg::TransformStamped;
using Pose = geometry_msgs::msg::PoseWithCovarianceStamped;
using SetMarkers = clover_msgs::srv::SetMarkers;
using Header = std_msgs::msg::Header;

namespace
{
template<class T>
bool subscribed(const std::shared_ptr<rclcpp::Publisher<T>> & publisher)
{
  return publisher->get_subscription_count() || publisher->get_intra_process_subscription_count();
}

struct Calibration
{
  explicit Calibration(const CameraInfo & info)
  : matrix(cv::Mat(info.k, true).reshape(1, 3)), distortion(info.d, true) {}

  // v0.24 uses K and all of D directly, including on the "fisheye_cam" lens.
  cv::Mat matrix, distortion;
};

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

std::optional<tf2::Quaternion> find_vertical(
  rclcpp::Node & node, tf2_ros::Buffer & buffer, const Header & header,
  const std::string & frame, double timeout)
{
  if (frame.empty()) {
    return std::nullopt;
  }
  try {
    const auto tf = buffer.lookupTransform(
      header.frame_id, frame, rclcpp::Time(header.stamp), rclcpp::Duration::from_seconds(timeout));
    tf2::Quaternion rotation;
    tf2::fromMsg(tf.transform.rotation, rotation);
    return rotation;
  } catch (const tf2::TransformException & error) {
    RCLCPP_WARN_THROTTLE(node.get_logger(), *node.get_clock(), 5000,
      "Cannot retrieve known vertical: %s", error.what());
    return std::nullopt;
  }
}

Visualization visualization(const MarkerArray & markers, bool map)
{
  Visualization result;
  result.markers.reserve(map ? markers.markers.size() : 1 + markers.markers.size() * 2);
  if (!map) {
    result.markers.emplace_back().action = VisMarker::DELETEALL;
  }
  int index = 0;
  for (const auto & marker : markers.markers) {
    VisMarker cube;
    cube.header = markers.header;
    cube.id = index++;
    cube.action = VisMarker::ADD;
    cube.ns = map ? "aruco_map_marker" : "aruco_marker";
    cube.type = VisMarker::CUBE;
    cube.scale.x = cube.scale.y = marker.length;
    cube.scale.z = 0.001;
    cube.color.r = 1.0F;
    cube.color.g = cube.color.b = map ? 0.5F : 1.0F;
    cube.color.a = map ? 0.8F : 0.9F;
    cube.frame_locked = map;
    cube.pose = marker.pose;
    result.markers.push_back(cube);
    if (!map) {
      cube.ns = "aruco_marker_label";
      cube.type = VisMarker::TEXT_VIEW_FACING;
      cube.scale.z = marker.length * 0.6;
      cube.color.r = cube.color.g = cube.color.b = 0.0F;
      cube.color.a = 1.0F;
      cube.text = std::to_string(marker.id);
      result.markers.push_back(std::move(cube));
    }
  }
  return result;
}

// Clip in camera space before projecting as in v0.24 draw.cpp. A marker's Z
// axis may cross the camera plane, especially when previewing a board up close.
void draw_axis(cv::Mat & image, const Calibration & camera, const Estimate & pose, float length)
{
  cv::Matx33d rotation;
  cv::Rodrigues(pose.rotation, rotation);
  const cv::Scalar colors[] = {{0, 0, 255}, {0, 255, 0}, {255, 0, 0}};
  for (int axis = 0; axis < 3; ++axis) {
    cv::Point3f a(pose.translation[0], pose.translation[1], pose.translation[2]);
    cv::Point3f b = a + cv::Point3f(
      rotation(0, axis) * length, rotation(1, axis) * length, rotation(2, axis) * length);
    constexpr float plane = 0.1F;
    if (a.z < plane && b.z < plane) {
      continue;
    }
    if ((a.z < plane || b.z < plane) && std::abs(a.z - b.z) >= 0.0001F) {
      const auto intersection = a + (b - a) * ((plane - a.z) / (b.z - a.z));
      (a.z < plane ? a : b) = intersection;
    }
    std::vector<cv::Point2f> pixels;
    cv::projectPoints(std::vector<cv::Point3f>{a, b}, cv::Vec3d(), cv::Vec3d(),
      camera.matrix, camera.distortion, pixels);
    cv::line(image, pixels[0], pixels[1], colors[axis], 3);
  }
}
}  // namespace

class ArucoDetectNode final : public rclcpp::Node
{
public:
  explicit ArucoDetectNode(const rclcpp::NodeOptions & options)
  : Node("aruco_detect", options), buffer_(get_clock())
  {
    cv::setNumThreads(1);
    declare_parameter<bool>("enabled", true);
    declare_parameter<bool>("estimate_poses", true);
    declare_parameter<bool>("send_tf", true);
    declare_parameter<double>("length", 0.22);
    use_map_markers_ = declare_parameter<bool>("use_map_markers", false);
    waiting_for_map_ = use_map_markers_;
    const int dictionary_id = declare_parameter<int>("dictionary", 2);
    dictionary_ = dictionary(dictionary_id);
    frame_prefix_ = declare_parameter<std::string>("frame_id_prefix", "aruco_");
    known_vertical_ = declare_parameter<std::string>(
      "known_vertical", declare_parameter<std::string>("known_tilt", ""));
    // v0.24 only applies the explicit ceiling flip to the board.
    declare_parameter<bool>("flip_vertical", false);
    auto_flip_ = declare_parameter<bool>("auto_flip", false);
    transform_timeout_ = declare_parameter<double>("transform_timeout", 0.1);
    if (!std::isfinite(transform_timeout_) || transform_timeout_ < 0 ||
      !std::isfinite(get_parameter("length").as_double()) || get_parameter("length").as_double() < 0)
    {
      throw std::invalid_argument("Invalid ArUco transform timeout or length");
    }
    load_length_overrides();
    configure_detector();
    const auto qos = rclcpp::SensorDataQoS().keep_last(1);
    marker_pub_ = create_publisher<MarkerArray>("/aruco_detect/markers", qos);
    debug_pub_ = create_publisher<Image>("/aruco_detect/debug", qos);
    vis_pub_ = create_publisher<Visualization>("/aruco_detect/visualization", 1);
    marker_map_sub_ = create_subscription<MarkerArray>(
      "/aruco_map/map", rclcpp::QoS(1).transient_local(),
      [this](MarkerArray::ConstSharedPtr message) { receive_map(*message); });
    set_length_service_ = create_service<SetMarkers>(
      "/aruco_detect/set_length_override",
      [this](SetMarkers::Request::SharedPtr request, SetMarkers::Response::SharedPtr response) {
        set_marker_lengths(*request, *response);
      });
    if (!known_vertical_.empty()) {
      listener_ = std::make_shared<tf2_ros::TransformListener>(buffer_, this, true);
    }
    broadcaster_ = std::make_shared<tf2_ros::TransformBroadcaster>(this);
    image_sub_.subscribe(this, declare_parameter<std::string>("image_topic", "/main_camera/image_raw"),
      qos.get_rmw_qos_profile());
    info_sub_.subscribe(this, declare_parameter<std::string>(
        "camera_info_topic", "/main_camera/camera_info"), qos.get_rmw_qos_profile());
    sync_.registerCallback(std::bind(
      &ArucoDetectNode::detect, this, std::placeholders::_1, std::placeholders::_2));
    validate_ = add_on_set_parameters_callback(
      [this](const std::vector<rclcpp::Parameter> & changes) {
        rcl_interfaces::msg::SetParametersResult result;
        try {
          for (const auto & p : changes) {
            if (p.get_name() == "length" && (!std::isfinite(p.as_double()) || p.as_double() < 0)) {
              throw std::invalid_argument("length must be finite and nonnegative");
            }
          }
          detector_parameters(*this, changes);
          result.successful = true;
        } catch (const std::exception & error) {
          result.successful = false;
          result.reason = error.what();
        }
        return result;
      });
    update_ = add_post_set_parameters_callback(
      [this](const std::vector<rclcpp::Parameter> &) { configure_detector(); });
  }

private:
  void configure_detector()
  {
    length_ = get_parameter("length").as_double();
    enabled_ = get_parameter("enabled").as_bool() && length_ > 0;
    estimate_poses_ = get_parameter("estimate_poses").as_bool();
    send_tf_ = get_parameter("send_tf").as_bool();
    const auto parameters = detector_parameters(*this);
#if CLOVER_HAS_MODERN_ARUCO
    detector_ = std::make_unique<cv::aruco::ArucoDetector>(dictionary_, parameters);
#else
    detector_parameters_ = cv::makePtr<cv::aruco::DetectorParameters>(parameters);
#endif
  }

  void load_length_overrides()
  {
    // ROS 2 flattens the YAML dictionary to length_override.<id>.
    constexpr std::string_view prefix("length_override.");
    for (const auto & [name, value] : get_node_parameters_interface()->get_parameter_overrides()) {
      if (!name.starts_with(prefix)) {
        continue;
      }
      int id;
      const auto end = name.data() + name.size();
      const auto parsed = std::from_chars(name.data() + prefix.size(), end, id);
      const auto length = declare_parameter(name, value).get<double>();
      if (parsed.ec != std::errc{} || parsed.ptr != end || id < 0 || id > 999 ||
        !std::isfinite(length) || length <= 0)
      {
        throw std::invalid_argument("Invalid marker length override: " + name);
      }
      length_overrides_[id] = length;
    }
  }

  float marker_length(int id) const
  {
    const auto it = length_overrides_.find(id);
    return static_cast<float>(it == length_overrides_.end() ? length_ : it->second);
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

  void find_markers(const cv::Mat & image, Corners & corners, std::vector<int> & ids)
  {
#if CLOVER_HAS_MODERN_ARUCO
    detector_->detectMarkers(image, corners, ids);
#else
    try {
      cv::aruco::detectMarkers(image, dictionary_, corners, ids, detector_parameters_);
    } catch (const cv::Exception & error) {
      // The v0.24 vendored detector returns unrefined corners when a contour
      // edge has fewer than two samples. OpenCV 4.6 asserts instead.
      if (detector_parameters_->cornerRefinementMethod != cv::aruco::CORNER_REFINE_CONTOUR ||
        error.code != cv::Error::StsAssert ||
        (error.func != "_interpolate2Dline" && error.func != "_refineCandidateLines"))
      {
        throw;
      }
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
        "OpenCV could not refine a short contour, using unrefined corners for this image");
      const auto unrefined = cv::makePtr<cv::aruco::DetectorParameters>(*detector_parameters_);
      unrefined->cornerRefinementMethod = cv::aruco::CORNER_REFINE_NONE;
      cv::aruco::detectMarkers(image, dictionary_, corners, ids, unrefined);
    }
#endif
  }

  void detect(const Image::ConstSharedPtr & image, const CameraInfo::ConstSharedPtr & info)
  {
    if (!enabled_ || waiting_for_map_) {
      return;
    }
    try {
      Corners corners;
      std::vector<int> ids;
      find_markers(cv_bridge::toCvShare(image)->image, corners, ids);
      auto output = std::make_unique<MarkerArray>();
      output->header = image->header;
      output->markers.reserve(ids.size());

      const Calibration camera(*info);
      const bool estimate = estimate_poses_ && info->k[0] > 0 && info->k[4] > 0;
      std::vector<Estimate> poses(ids.size());
      if (estimate && !ids.empty()) {
        for (size_t i = 0; i < ids.size(); ++i) {
          if (!estimate_marker(corners[i], marker_length(ids[i]),
              camera.matrix, camera.distortion, poses[i]))
          {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Invalid marker pose");
            return;
          }
        }
      }
      const auto vertical = estimate && !ids.empty() ?
        find_vertical(*this, buffer_, image->header, known_vertical_, transform_timeout_) :
        std::nullopt;
      std::vector<Transform> transforms;
      std::unordered_set<int> sent;
      for (size_t i = 0; i < ids.size(); ++i) {
        auto & marker = output->markers.emplace_back();
        marker.id = ids[i];
        marker.length = marker_length(ids[i]);
        set_marker_corners(marker, corners[i]);
        if (!estimate) {
          continue;
        }
        auto rotation = quaternion_from_rvec(poses[i].rotation);
        if (vertical) {
          rotation = align_to_vertical(rotation, *vertical, false, auto_flip_);
        }
        marker.pose.orientation = tf2::toMsg(rotation);
        marker.pose.position.x = poses[i].translation[0];
        marker.pose.position.y = poses[i].translation[1];
        marker.pose.position.z = poses[i].translation[2];
        // Report *every* marker pose, but give each child exactly one TF parent.
        if (send_tf_ && !map_ids_.contains(ids[i]) && sent.insert(ids[i]).second) {
          auto & tf = transforms.emplace_back();
          tf.header = image->header;
          tf.child_frame_id = frame_prefix_ + std::to_string(ids[i]);
          tf.transform = tf2::toMsg(poses[i].transform(rotation));
        }
      }
      if (!transforms.empty()) {
        broadcaster_->sendTransform(transforms);
      }
      if (estimate && subscribed(vis_pub_)) {
        vis_pub_->publish(visualization(*output, false));
      }
      marker_pub_->publish(std::move(output));
      if (subscribed(debug_pub_)) {
        auto debug = cv_bridge::toCvCopy(image, "bgr8");
        cv::aruco::drawDetectedMarkers(debug->image, corners, ids);
        if (estimate) {
          for (size_t i = 0; i < ids.size(); ++i) {
            draw_axis(debug->image, camera, poses[i], marker_length(ids[i]));
          }
        }
        debug_pub_->publish(*debug->toImageMsg());
      }
    } catch (const std::exception & error) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000,
        "ArUco detection failed: %s", error.what());
    }
  }

  bool enabled_, estimate_poses_, send_tf_, use_map_markers_, waiting_for_map_, auto_flip_;
  double length_, transform_timeout_;
  std::string frame_prefix_, known_vertical_;
  std::unordered_set<int> map_ids_;
  std::unordered_map<int, double> length_overrides_;
  Dictionary dictionary_;
#if CLOVER_HAS_MODERN_ARUCO
  std::unique_ptr<cv::aruco::ArucoDetector> detector_;
#else
  cv::Ptr<cv::aruco::DetectorParameters> detector_parameters_;
#endif
  tf2_ros::Buffer buffer_;
  std::shared_ptr<tf2_ros::TransformListener> listener_;
  std::shared_ptr<tf2_ros::TransformBroadcaster> broadcaster_;
  message_filters::Subscriber<Image> image_sub_;
  message_filters::Subscriber<CameraInfo> info_sub_;
  message_filters::TimeSynchronizer<Image, CameraInfo> sync_{image_sub_, info_sub_, 1};
  rclcpp::Subscription<MarkerArray>::SharedPtr marker_map_sub_;
  rclcpp::Publisher<MarkerArray>::SharedPtr marker_pub_;
  rclcpp::Publisher<Image>::SharedPtr debug_pub_;
  rclcpp::Publisher<Visualization>::SharedPtr vis_pub_;
  rclcpp::Service<SetMarkers>::SharedPtr set_length_service_;
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr validate_;
  rclcpp::node_interfaces::PostSetParametersCallbackHandle::SharedPtr update_;
};

class ArucoMapNode final : public rclcpp::Node
{
public:
  explicit ArucoMapNode(const rclcpp::NodeOptions & options)
  : Node("aruco_map", options), buffer_(get_clock())
  {
    cv::setNumThreads(1);
    enabled_ = declare_parameter<bool>("enabled", true);
    frame_id_ = declare_parameter<std::string>("frame_id", "aruco_map");
    markers_parent_frame_ = declare_parameter<std::string>("markers_parent_frame", "");
    marker_child_prefix_ = declare_parameter<std::string>("markers_child_frame_prefix", "");
    known_vertical_ = declare_parameter<std::string>(
      "known_vertical", declare_parameter<std::string>("known_tilt", ""));
    flip_vertical_ = declare_parameter<bool>("flip_vertical", false);
    auto_flip_ = declare_parameter<bool>("auto_flip", false);
    put_markers_count_to_covariance_ = declare_parameter<bool>(
      "put_markers_count_to_covariance", false);
    dictionary_ = dictionary(declare_parameter<int>("dictionary", 2));
    image_axis_ = declare_parameter<bool>("image_axis", true);
    width_ = declare_parameter<int>("image_width", 2000);
    height_ = declare_parameter<int>("image_height", 2000);
    margin_ = declare_parameter<int>("image_margin", 100);
    if (std::min(width_, height_) < 40 || margin_ < 0 ||
      margin_ >= std::min(width_, height_) / 2)
    {
      throw std::invalid_argument("Invalid ArUco map image size or margin");
    }

    const auto qos = rclcpp::SensorDataQoS().keep_last(1);
    const auto retained = rclcpp::QoS(1).transient_local();
    markers_pub_ = create_publisher<MarkerArray>("/aruco_map/map", retained);
    map_image_pub_ = create_publisher<Image>("/aruco_map/image", retained);
    vis_pub_ = create_publisher<Visualization>("/aruco_map/visualization", retained);
    debug_pub_ = create_publisher<Image>("/aruco_map/debug", qos);
    pose_pub_ = create_publisher<Pose>("/aruco_map/pose", qos);
    transform_broadcaster_ = std::make_shared<tf2_ros::TransformBroadcaster>(this);
    static_transform_broadcaster_ = std::make_shared<tf2_ros::StaticTransformBroadcaster>(this);
    if (!known_vertical_.empty()) {
      listener_ = std::make_shared<tf2_ros::TransformListener>(buffer_, this, true);
    }
    const auto type = declare_parameter<std::string>("type", "map");
    if (type == "map") {
      load_map(declare_parameter<std::string>("map", ""));
    } else if (type == "gridboard") {
      create_grid();
    } else {
      throw std::invalid_argument("Unknown ArUco map type: " + type);
    }
    publish_map();

    image_sub_.subscribe(this, declare_parameter<std::string>("image_topic", "/main_camera/image_raw"),
      qos.get_rmw_qos_profile());
    info_sub_.subscribe(this, declare_parameter<std::string>(
        "camera_info_topic", "/main_camera/camera_info"), qos.get_rmw_qos_profile());
    markers_sub_.subscribe(this, declare_parameter<std::string>(
        "markers_topic", "/aruco_detect/markers"), qos.get_rmw_qos_profile());
    sync_.registerCallback(std::bind(&ArucoMapNode::process, this,
      std::placeholders::_1, std::placeholders::_2, std::placeholders::_3));

    update_ = add_post_set_parameters_callback(
      [this](const std::vector<rclcpp::Parameter> & changes) {
        bool map_changed = false;
        bool image_changed = false;
        for (const auto & p : changes) {
          if (p.get_name() == "enabled") {
            enabled_ = p.as_bool();
          } else if (p.get_name() == "map") {
            load_map(p.as_string());
            map_changed = true;
          } else if (p.get_name() == "image_axis") {
            image_axis_ = p.as_bool();
            image_changed = true;
          }
        }
        if (map_changed) {
          publish_map();
        } else if (image_changed) {
          publish_map_image();
        }
      });
  }

private:
  void clear_map()
  {
    map_markers_.header.frame_id = frame_id_;
    map_markers_.markers.clear();
    ids_.clear();
    object_points_.clear();
    board_.reset();
  }

  void add_marker(int id, double length, double x, double y, double z = 0.0,
    double yaw = 0.0, double pitch = 0.0, double roll = 0.0)
  {
#if CLOVER_HAS_MODERN_ARUCO
    const int size = dictionary_.bytesList.rows;
#else
    const int size = dictionary_->bytesList.rows;
#endif
    if (id < 0 || id >= size || !std::isfinite(length) || length <= 0 ||
      !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || !std::isfinite(yaw) ||
      !std::isfinite(pitch) || !std::isfinite(roll) ||
      std::find(ids_.begin(), ids_.end(), id) != ids_.end())
    {
      RCLCPP_ERROR(get_logger(), "Skipping invalid or duplicate map marker %d", id);
      return;
    }
    auto & marker = map_markers_.markers.emplace_back();
    marker.id = id;
    marker.length = length;
    marker.pose.position.x = x;
    marker.pose.position.y = y;
    marker.pose.position.z = z;
    tf2::Quaternion rotation;
    rotation.setRPY(roll, pitch, yaw);
    marker.pose.orientation = tf2::toMsg(rotation);
    ids_.push_back(id);
    object_points_.push_back(marker_corners(
      length, tf2::Transform(rotation, tf2::Vector3(x, y, z))));
  }

  void load_map(const std::string & path)
  {
    clear_map();
    if (path.empty()) {
      return;
    }
    std::ifstream input(path);
    if (!input) {
      RCLCPP_ERROR(get_logger(), "Unable to open ArUco map: %s", path.c_str());
      return;
    }
    std::string line;
    while (std::getline(input, line)) {
      std::istringstream parser(line);
      parser >> std::ws;
      if (parser.eof() || parser.peek() == '#') {
        continue;
      }
      if (parser.peek() < '0' || parser.peek() > '9') {
        RCLCPP_ERROR(get_logger(), "Malformed map line: %s", line.c_str());
        clear_map();
        return;
      }
      int id;
      double length, x, y, z = 0.0, yaw = 0.0, pitch = 0.0, roll = 0.0;
      if (!(parser >> id >> length >> x >> y)) {
        RCLCPP_ERROR(get_logger(), "Incomplete map line: %s", line.c_str());
        continue;
      }
      parser >> z >> yaw >> pitch >> roll;
      add_marker(id, length, x, y, z, yaw, pitch, roll);
    }
  }

  void create_grid()
  {
    clear_map();
    const int nx = declare_parameter<int>("markers_x", 10);
    const int ny = declare_parameter<int>("markers_y", 10);
    const int first = declare_parameter<int>("first_marker", 0);
    const double side = declare_parameter<double>("markers_side", 0.0);
    const double dx = declare_parameter<double>("markers_sep_x", 0.0);
    const double dy = declare_parameter<double>("markers_sep_y", 0.0);
    const auto ids = declare_parameter<std::vector<int64_t>>("marker_ids", std::vector<int64_t>{});
    if (nx <= 0 || ny <= 0 || side <= 0 ||
      (!ids.empty() && ids.size() != static_cast<size_t>(nx) * ny))
    {
      throw std::invalid_argument("Invalid ArUco gridboard parameters");
    }
    for (int y = 0; y < ny; ++y) {
      for (int x = 0; x < nx; ++x) {
        const int i = y * nx + x;
        add_marker(ids.empty() ? first + i : ids[i], side,
          x * (side + dx), (ny - 1 - y) * (side + dy));
      }
    }
  }

  void publish_map_image()
  {
    auto header = map_markers_.header;
    header.stamp = now();
    if (ids_.empty()) {
      const cv::Mat blank(height_, width_, CV_8UC1, cv::Scalar(255));
      map_image_pub_->publish(*cv_bridge::CvImage(header, "mono8", blank).toImageMsg());
      return;
    }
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
    // Keep the dashboard's world-to-image transform (clover_web/map_data.py).
    const float scale = std::min((width_ - 2 * margin_) / std::max(span.x, 0.1f),
      (height_ - 2 * margin_) / std::max(span.y, 0.1f));
    const cv::Point2f offset((width_ - span.x * scale) / 2.0f,
      (height_ - span.y * scale) / 2.0f);
    const auto to_pixel = [&](float wx, float wy) {
      return offset + cv::Point2f(wx - lower.x, upper.y - wy) * scale;
    };
    const cv::Point2f source[] = {{-0.5f, -0.5f}, {marker_size - 0.5f, -0.5f},
      {marker_size - 0.5f, marker_size - 0.5f}};
    cv::Mat preview(height_, width_, CV_8UC3, cv::Scalar(255, 255, 255));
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
        target[0], target[1], target[2], fourth}) & cv::Rect(0, 0, width_, height_);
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

    if (!image_axis_) {
      cv::Mat gray;
      cv::cvtColor(preview, gray, cv::COLOR_BGR2GRAY);
      map_image_pub_->publish(*cv_bridge::CvImage(header, "mono8", gray).toImageMsg());
      return;
    }

    // Draw coordinate frame axes (X red, Y green, Z blue) at map origin (0, 0).
    // Soft alpha blending keeps axes vivid while preserving OpenCV marker border detection.
    const cv::Point2f origin_f = to_pixel(0.0f, 0.0f);
    const cv::Point origin(
      std::clamp(static_cast<int>(std::lround(origin_f.x)), 20, width_ - 20),
      std::clamp(static_cast<int>(std::lround(origin_f.y)), 20, height_ - 20));
    const int axis_len = static_cast<int>(std::lround(std::clamp(0.45f * scale, 110.0f, 300.0f)));
    const cv::Point x_end(std::min(width_ - 55, origin.x + axis_len), origin.y);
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
      cv::Point(std::min(width_ - 45, x_end.x + 12), std::min(height_ - 16, origin.y + 14)),
      cv::FONT_HERSHEY_SIMPLEX, 1.4, red_bgr, 3, cv::LINE_AA);
    cv::putText(
      overlay, "Y",
      cv::Point(std::min(width_ - 45, origin.x + 14), std::max(44, y_end.y + 12)),
      cv::FONT_HERSHEY_SIMPLEX, 1.4, green_bgr, 3, cv::LINE_AA);
    cv::putText(
      overlay, "Z",
      cv::Point(std::max(14, origin.x - 48), std::min(height_ - 16, origin.y + 44)),
      cv::FONT_HERSHEY_SIMPLEX, 1.4, blue_bgr, 3, cv::LINE_AA);
    cv::addWeighted(overlay, 0.72, preview, 0.28, 0.0, preview);

    map_image_pub_->publish(*cv_bridge::CvImage(header, "bgr8", preview).toImageMsg());
  }

  void publish_map()
  {
    if (!ids_.empty()) {
      board_ = make_board(object_points_, dictionary_, ids_);
    }
    markers_pub_->publish(map_markers_);
    vis_pub_->publish(visualization(map_markers_, true));
    publish_map_image();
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

  void process(
    const Image::ConstSharedPtr & image, const CameraInfo::ConstSharedPtr & info,
    const MarkerArray::ConstSharedPtr & detected)
  {
    if (!enabled_ || detected->markers.empty() || info->k[0] <= 0 || info->k[4] <= 0) {
      return;
    }
    try {
      const Calibration camera(*info);
      Corners corners;
      std::vector<int> ids;
      for (const auto & m : detected->markers) {
        ids.push_back(m.id);
        corners.push_back({cv::Point2f(m.c1.x, m.c1.y), cv::Point2f(m.c2.x, m.c2.y),
          cv::Point2f(m.c3.x, m.c3.y), cv::Point2f(m.c4.x, m.c4.y)});
      }
      Estimate estimate;
      const bool valid = estimate_board(board_, corners, ids, camera.matrix, camera.distortion,
        !known_vertical_.empty(), estimate);
      if (valid) {
        auto rotation = quaternion_from_rvec(estimate.rotation);
        if (const auto vertical = find_vertical(*this, buffer_, detected->header, known_vertical_, 0.02)) {
          rotation = align_to_vertical(rotation, *vertical, flip_vertical_, auto_flip_);
        }
        const auto observation = estimate.transform(rotation);
        const auto & origin = observation.getOrigin();
        if (!frame_id_.empty()) {
          Transform tf;
          tf.header = detected->header;
          tf.child_frame_id = frame_id_;
          tf.transform = tf2::toMsg(observation);
          transform_broadcaster_->sendTransform(tf);
        }
        auto pose = std::make_unique<Pose>();
        pose->header = detected->header;
        pose->pose.pose.position.x = origin.x();
        pose->pose.pose.position.y = origin.y();
        pose->pose.pose.position.z = origin.z();
        pose->pose.pose.orientation = tf2::toMsg(rotation);
        if (put_markers_count_to_covariance_) {
          pose->pose.covariance[0] = estimate.matched;
        }
        pose_pub_->publish(std::move(pose));
        estimate.translation = cv::Vec3d(origin.x(), origin.y(), origin.z());
      }
      if (subscribed(debug_pub_)) {
        auto debug = cv_bridge::toCvCopy(image, "bgr8");
        cv::aruco::drawDetectedMarkers(debug->image, corners, ids);
        if (valid) {
          draw_axis(debug->image, camera, estimate, 1.0F);
        }
        debug_pub_->publish(*debug->toImageMsg());
      }
    } catch (const std::exception & error) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000,
        "ArUco map estimation failed: %s", error.what());
    }
  }

  std::string frame_id_, markers_parent_frame_, marker_child_prefix_, known_vertical_;
  bool enabled_, flip_vertical_, auto_flip_, put_markers_count_to_covariance_, image_axis_;
  int width_, height_, margin_;
  std::vector<int> ids_;
  ObjectPoints object_points_;
  MarkerArray map_markers_;
  Dictionary dictionary_;
  cv::Ptr<cv::aruco::Board> board_;
  tf2_ros::Buffer buffer_;
  std::shared_ptr<tf2_ros::TransformListener> listener_;
  std::shared_ptr<tf2_ros::TransformBroadcaster> transform_broadcaster_;
  std::shared_ptr<tf2_ros::StaticTransformBroadcaster> static_transform_broadcaster_;
  message_filters::Subscriber<Image> image_sub_;
  message_filters::Subscriber<CameraInfo> info_sub_;
  message_filters::Subscriber<MarkerArray> markers_sub_;
  message_filters::TimeSynchronizer<Image, CameraInfo, MarkerArray> sync_{
    image_sub_, info_sub_, markers_sub_, 10};
  rclcpp::Publisher<MarkerArray>::SharedPtr markers_pub_;
  rclcpp::Publisher<Image>::SharedPtr map_image_pub_, debug_pub_;
  rclcpp::Publisher<Visualization>::SharedPtr vis_pub_;
  rclcpp::Publisher<Pose>::SharedPtr pose_pub_;
  rclcpp::node_interfaces::PostSetParametersCallbackHandle::SharedPtr update_;
};

}  // namespace aruco_pose

RCLCPP_COMPONENTS_REGISTER_NODE(aruco_pose::ArucoDetectNode)
RCLCPP_COMPONENTS_REGISTER_NODE(aruco_pose::ArucoMapNode)
