#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <tf2/LinearMath/Quaternion.hpp>
#include <tf2/LinearMath/Transform.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2/utils.hpp>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/static_transform_broadcaster.hpp>
#include <tf2_ros/transform_listener.hpp>

using namespace std::chrono_literals;

namespace clover_core
{

class VpePublisherNode final : public rclcpp::Node
{
public:
  explicit VpePublisherNode(const rclcpp::NodeOptions & options)
  : Node("vpe_publisher", options), tf_buffer_(get_clock())
  {
    frame_id_ = declare_parameter<std::string>("frame_id", "");
    offset_frame_id_ = declare_parameter<std::string>("offset_frame_id", "");
    local_frame_id_ = declare_parameter<std::string>("local_frame", "map");
    child_frame_id_ = declare_parameter<std::string>("child_frame", "base_link");
    const auto offset_timeout = declare_parameter<double>("offset_timeout", 3.0);
    offset_init_samples_ = declare_parameter<int64_t>("offset_init_samples", 3);
    offset_init_max_jump_ = declare_parameter<double>("offset_init_max_jump", 0.35);
    offset_init_max_yaw_jump_ = declare_parameter<double>("offset_init_max_yaw_jump", 0.35);
    offset_init_max_gap_ = declare_parameter<double>("offset_init_max_gap", 0.5);
    max_pose_jump_ = declare_parameter<double>("max_pose_jump", 0.30);
    max_jump_speed_ = declare_parameter<double>("max_jump_speed", 3.5);
    max_yaw_jump_ = declare_parameter<double>("max_yaw_jump", 0.35);
    max_yaw_rate_ = declare_parameter<double>("max_yaw_rate", 4.0);
    max_latency_ = declare_parameter<double>("max_latency", 0.0);
    if (!std::isfinite(max_latency_) || max_latency_ < 0.0) {
      throw std::invalid_argument("max_latency must be finite and nonnegative");
    }
    if (offset_init_samples_ < 1 ||
      !std::isfinite(offset_timeout) || offset_timeout <= 0.0 ||
      !std::isfinite(offset_init_max_jump_) || offset_init_max_jump_ <= 0.0 ||
      !std::isfinite(offset_init_max_yaw_jump_) || offset_init_max_yaw_jump_ <= 0.0 ||
      !std::isfinite(offset_init_max_gap_) || offset_init_max_gap_ <= 0.0)
    {
      throw std::invalid_argument(
        "Offset timeout and initialization parameters must be finite and positive");
    }
    if (!std::isfinite(max_pose_jump_) || max_pose_jump_ < 0.0 ||
      !std::isfinite(max_jump_speed_) || max_jump_speed_ < 0.0 ||
      !std::isfinite(max_yaw_jump_) || max_yaw_jump_ < 0.0 ||
      !std::isfinite(max_yaw_rate_) || max_yaw_rate_ < 0.0)
    {
      throw std::invalid_argument("Position and yaw jump limits must be finite and nonnegative");
    }
    offset_timeout_ = rclcpp::Duration::from_seconds(offset_timeout);
    const bool force_init = declare_parameter<bool>(
      "force_init", declare_parameter<bool>("publish_zero", false));
    timeout_ = declare_parameter<double>("force_init_timeout", 5.0);
    duration_ = declare_parameter<double>("force_init_duration", 5.0);
    const auto xy_variance = declare_parameter<double>("xy_variance", 0.005);
    const auto z_variance = declare_parameter<double>("z_variance", 0.01);
    const auto rpy_variance = declare_parameter<double>("rpy_variance", 0.01);
    const auto yaw_variance = declare_parameter<double>("yaw_variance", 0.01);
    const std::array diagonal{xy_variance, xy_variance, z_variance,
      rpy_variance, rpy_variance, yaw_variance};
    if (!std::all_of(diagonal.begin(), diagonal.end(), [](double value) {
        return std::isfinite(value) && value >= 0.0;
      }))
    {
      throw std::invalid_argument("Pose variances must be finite and nonnegative");
    }
    for (size_t i = 0; i < diagonal.size(); ++i) {
      covariance_[i * 7] = diagonal[i];
    }

    const auto qos = rclcpp::SensorDataQoS().keep_last(1);
    const auto output_topic = declare_parameter<std::string>(
      "output_topic", "/vpe_publisher/vpe");
    const auto output_cov_topic = declare_parameter<std::string>(
      "output_cov_topic", "/vpe_publisher/vpe_cov");
    const auto output_qos = rclcpp::QoS(1).reliable();
    if (declare_parameter<bool>("publish_pose_cov", false)) {
      covariance_publisher_ = create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>(
        output_cov_topic, output_qos);
    } else {
      publisher_ = create_publisher<geometry_msgs::msg::PoseStamped>(output_topic, output_qos);
    }
    pose_sub_ = create_subscription<geometry_msgs::msg::PoseStamped>(
      "/vpe_publisher/pose", qos,
      [this](geometry_msgs::msg::PoseStamped::ConstSharedPtr message) {
        publish_pose(message->header, message->pose);
      });
    pose_cov_sub_ = create_subscription<geometry_msgs::msg::PoseWithCovarianceStamped>(
      "/vpe_publisher/pose_cov", qos,
      [this](geometry_msgs::msg::PoseWithCovarianceStamped::ConstSharedPtr message) {
        publish_pose(message->header, message->pose.pose);
      });
    listener_ = std::make_shared<tf2_ros::TransformListener>(tf_buffer_, this, true);
    static_transform_broadcaster_ =
      std::make_shared<tf2_ros::StaticTransformBroadcaster>(this);
    reset_service_ = create_service<std_srvs::srv::Trigger>(
      "/vpe_publisher/reset",
      [this](const std_srvs::srv::Trigger::Request::SharedPtr,
        std_srvs::srv::Trigger::Response::SharedPtr response) {
        reset_ = true;
        clear_pending();
        response->success = true;
      });
    if (force_init) {
      local_sub_ = create_subscription<Pose>(
        "/mavros/local_position/pose", qos, [this](Pose::ConstSharedPtr pose) {
          local_stamp_ = rclcpp::Time(pose->header.stamp);
        });
      zero_timer_ = create_wall_timer(100ms, [this]() { publish_zero(); });
    }
  }

private:
  using Pose = geometry_msgs::msg::PoseStamped;
  using PoseCov = geometry_msgs::msg::PoseWithCovarianceStamped;
  using RawPose = geometry_msgs::msg::Pose;

  static bool valid_pose(const RawPose & raw)
  {
    const auto & p = raw.position;
    const auto & q = raw.orientation;
    const double norm_sq = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z) &&
           std::isfinite(norm_sq) && norm_sq > 0.0;
  }

  static double distance(const RawPose & a, const RawPose & b)
  {
    return std::hypot(
      a.position.x - b.position.x, a.position.y - b.position.y, a.position.z - b.position.z);
  }

  static double yaw_distance(const RawPose & a, const RawPose & b)
  {
    return std::abs(std::remainder(
      tf2::getYaw(a.orientation) - tf2::getYaw(b.orientation), 2.0 * std::numbers::pi));
  }

  void clear_pending()
  {
    pending_count_ = 0;
    pending_stamp_.reset();
  }

  bool confirm_offset(const RawPose & raw, const rclcpp::Time & stamp)
  {
    if (offset_init_samples_ <= 1) {
      return true;
    }
    if (pending_stamp_) {
      const double gap = (stamp - *pending_stamp_).seconds();
      const double jump = distance(raw, pending_raw_pose_);
      const double yaw_jump = yaw_distance(raw, pending_raw_pose_);
      if (gap < 0.0 || gap > offset_init_max_gap_ || jump > offset_init_max_jump_ ||
        yaw_jump > offset_init_max_yaw_jump_)
      {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
          "Restarting VPE offset confirmation (gap %.3f s, jump %.3f m, yaw %.3f rad)",
          gap, jump, yaw_jump);
        clear_pending();
      }
    }
    pending_raw_pose_ = raw;
    pending_stamp_ = stamp;
    ++pending_count_;
    return pending_count_ >= offset_init_samples_;
  }

  void lock_offset(const RawPose & raw, const rclcpp::Time & stamp, const rclcpp::Duration & wait)
  {
    if (!frame_id_.empty()) {
      offset_ = tf_buffer_.lookupTransform(local_frame_id_, frame_id_, stamp, wait);
    } else {
      offset_ = tf_buffer_.lookupTransform(local_frame_id_, child_frame_id_, stamp, wait);
      tf2::Transform local, vision;
      tf2::fromMsg(offset_.transform, local);
      tf2::fromMsg(raw, vision);
      tf2::Quaternion yaw;
      yaw.setRPY(0, 0, tf2::getYaw(local.getRotation()));
      local.setRotation(yaw);
      offset_.transform = tf2::toMsg(vision.inverseTimes(local));
      offset_.header.stamp = stamp;
    }
    offset_.child_frame_id = offset_frame_id_;
    static_transform_broadcaster_->sendTransform(offset_);
    reset_ = false;
    clear_pending();
    const auto & t = offset_.transform.translation;
    RCLCPP_INFO(get_logger(), "Locked VPE offset %s -> %s: (%.3f, %.3f, %.3f) m, yaw %.3f rad",
      local_frame_id_.c_str(), offset_frame_id_.c_str(), t.x, t.y, t.z,
      tf2::getYaw(offset_.transform.rotation));
  }

  bool reject_jump(const RawPose & raw, const rclcpp::Time & stamp)
  {
    if (!vpe_stamp_ || (max_pose_jump_ == 0.0 && max_yaw_jump_ == 0.0)) {
      return false;
    }
    const double dt = (stamp - *vpe_stamp_).seconds();
    if (dt < 0.0) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Dropping out-of-order VPE pose");
      return true;
    }
    if (dt > offset_timeout_.seconds()) {
      return false;
    }
    const double jump = distance(raw, last_raw_pose_);
    const double limit = max_pose_jump_ + max_jump_speed_ * dt;
    if (max_pose_jump_ > 0.0 && jump > limit) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
        "Dropping VPE jump of %.3f m in %.3f s (limit %.3f m)", jump, dt, limit);
      return true;
    }
    const double yaw_jump = yaw_distance(raw, last_raw_pose_);
    const double yaw_limit = max_yaw_jump_ + max_yaw_rate_ * dt;
    if (max_yaw_jump_ > 0.0 && yaw_jump > yaw_limit) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
        "Dropping VPE yaw jump of %.3f rad in %.3f s (limit %.3f rad)", yaw_jump, dt, yaw_limit);
      return true;
    }
    return false;
  }

  void publish_estimate(const geometry_msgs::msg::PoseStamped & pose)
  {
    if (covariance_publisher_) {
      geometry_msgs::msg::PoseWithCovarianceStamped output;
      output.header = pose.header;
      output.pose.pose = pose.pose;
      output.pose.covariance = covariance_;
      covariance_publisher_->publish(output);
    } else {
      publisher_->publish(pose);
    }
  }

  void publish_zero()
  {
    const auto current = now();
    if (vpe_stamp_ && (current - *vpe_stamp_).seconds() < timeout_) {
      return;
    }
    if (local_stamp_ && local_stamp_->nanoseconds() &&
      (current - *local_stamp_).seconds() < timeout_)
    {
      if (!got_local_) {
        got_local_ = current;
      }
      if ((current - *got_local_).seconds() > duration_) {
        return;
      }
    } else {
      got_local_.reset();
    }
    Pose zero;
    zero.header.frame_id = local_frame_id_;
    zero.header.stamp = current;
    zero.pose.orientation.w = 1.0;
    publish_estimate(zero);
  }

  bool stale_pose(double latency)
  {
    if (max_latency_ > 0.0 && latency > max_latency_) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
        "Dropping stale VPE pose (latency %.1f ms > %.1f ms)", latency * 1000.0, max_latency_ * 1000.0);
      return true;
    }
    return false;
  }

  void publish_pose(const std_msgs::msg::Header & header, const geometry_msgs::msg::Pose & pose)
  {
    const rclcpp::Time stamp(header.stamp);
    // Exclude stale observations from offset confirmation before waiting for TF.
    if (stale_pose((now() - stamp).seconds())) {
      return;
    }
    try {
      RawPose raw;
      if (frame_id_.empty()) {
        raw = pose;
      } else {
        // The map broadcasts this transform just before the pose. Allow for listener delivery.
        const auto wait = tf_buffer_.canTransform(frame_id_, child_frame_id_, stamp) ?
          rclcpp::Duration::from_nanoseconds(0) : rclcpp::Duration::from_seconds(0.005);
        const auto tf = tf_buffer_.lookupTransform(frame_id_, child_frame_id_, stamp, wait);
        raw.position.x = tf.transform.translation.x;
        raw.position.y = tf.transform.translation.y;
        raw.position.z = tf.transform.translation.z;
        raw.orientation = tf.transform.rotation;
      }
      if (!valid_pose(raw)) {
        clear_pending();
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Dropping invalid raw VPE pose");
        return;
      }
      // Keep re-locking after a timeout even if the next candidate arrives out of order.
      if (!offset_frame_id_.empty() &&
        (reset_ || !vpe_stamp_ || stamp - *vpe_stamp_ > offset_timeout_))
      {
        reset_ = true;
        if (!confirm_offset(raw, stamp)) {
          return;
        }
        lock_offset(raw, stamp, rclcpp::Duration::from_seconds(0.02));
      } else if (reject_jump(raw, stamp)) {
        return;
      }
      Pose vpe;
      if (offset_frame_id_.empty()) {
        vpe.pose = raw;
      } else {
        tf2::doTransform(raw, vpe.pose, offset_);
      }
      vpe.header.frame_id = local_frame_id_;
      vpe.header.stamp = stamp;
      // TF lookups can consume the remaining latency budget.
      const double latency = (now() - stamp).seconds();
      if (stale_pose(latency)) {
        return;
      }
      if (latency > 0.090) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
          "High VPE latency: %.1f ms", latency * 1000.0);
      }
      publish_estimate(vpe);
      vpe_stamp_ = stamp;
      last_raw_pose_ = raw;
    } catch (const tf2::TransformException & error) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "%s", error.what());
    }
  }

  std::string frame_id_, offset_frame_id_, local_frame_id_, child_frame_id_;
  rclcpp::Duration offset_timeout_{0, 0};
  int64_t offset_init_samples_, pending_count_{0};
  double offset_init_max_jump_, offset_init_max_yaw_jump_, offset_init_max_gap_;
  double max_pose_jump_, max_jump_speed_, max_yaw_jump_, max_yaw_rate_;
  std::optional<rclcpp::Time> pending_stamp_;
  RawPose pending_raw_pose_, last_raw_pose_;
  double timeout_, duration_, max_latency_;
  bool reset_{true};
  std::optional<rclcpp::Time> local_stamp_, got_local_, vpe_stamp_;
  geometry_msgs::msg::TransformStamped offset_;
  std::array<double, 36> covariance_{};
  tf2_ros::Buffer tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> listener_;
  std::shared_ptr<tf2_ros::StaticTransformBroadcaster> static_transform_broadcaster_;
  rclcpp::Publisher<Pose>::SharedPtr publisher_;
  rclcpp::Publisher<PoseCov>::SharedPtr covariance_publisher_;
  rclcpp::Subscription<Pose>::SharedPtr pose_sub_, local_sub_;
  rclcpp::Subscription<PoseCov>::SharedPtr pose_cov_sub_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr reset_service_;
  rclcpp::TimerBase::SharedPtr zero_timer_;
};

}  // namespace clover_core

RCLCPP_COMPONENTS_REGISTER_NODE(clover_core::VpePublisherNode)
