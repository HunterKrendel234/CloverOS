#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <memory>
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
    offset_timeout_ = rclcpp::Duration::from_seconds(
      declare_parameter<double>("offset_timeout", 3.0));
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

  void publish_pose(const std_msgs::msg::Header & header, const geometry_msgs::msg::Pose & pose)
  {
    const rclcpp::Time stamp(header.stamp);
    const auto wait = rclcpp::Duration::from_seconds(0.02);
    try {
      Pose vpe;
      if (frame_id_.empty()) {
        vpe.pose = pose;
      } else {
        const auto tf = tf_buffer_.lookupTransform(frame_id_, child_frame_id_, stamp, wait);
        vpe.pose.position.x = tf.transform.translation.x;
        vpe.pose.position.y = tf.transform.translation.y;
        vpe.pose.position.z = tf.transform.translation.z;
        vpe.pose.orientation = tf.transform.rotation;
      }
      if (!offset_frame_id_.empty()) {
        if (reset_ || !vpe_stamp_ || stamp - *vpe_stamp_ > offset_timeout_) {
          if (!frame_id_.empty()) {
            offset_ = tf_buffer_.lookupTransform(local_frame_id_, frame_id_, stamp, wait);
          } else {
            offset_ = tf_buffer_.lookupTransform(local_frame_id_, child_frame_id_, stamp, wait);
            tf2::Transform local, vision;
            tf2::fromMsg(offset_.transform, local);
            tf2::fromMsg(vpe.pose, vision);
            tf2::Quaternion yaw;
            yaw.setRPY(0, 0, tf2::getYaw(local.getRotation()));
            local.setRotation(yaw);
            offset_.transform = tf2::toMsg(vision.inverseTimes(local));
            offset_.header.stamp = stamp;
          }
          offset_.child_frame_id = offset_frame_id_;
          static_transform_broadcaster_->sendTransform(offset_);
          reset_ = false;
        }
        tf2::doTransform(vpe.pose, vpe.pose, offset_);
      }
      vpe.header.frame_id = local_frame_id_;
      vpe.header.stamp = stamp;
      publish_estimate(vpe);
      vpe_stamp_ = stamp;
    } catch (const tf2::TransformException & error) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "%s", error.what());
    }
  }

  std::string frame_id_, offset_frame_id_, local_frame_id_, child_frame_id_;
  rclcpp::Duration offset_timeout_{0, 0};
  double timeout_, duration_;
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
