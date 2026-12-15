#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

#include <cv_bridge/cv_bridge.hpp>
#include <opencv2/core/utility.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/region_of_interest.hpp>

#include "camera_timing.hpp"

namespace clover_core
{

class CameraSplitterNode final : public rclcpp::Node
{
public:
  explicit CameraSplitterNode(const rclcpp::NodeOptions & options)
  : Node("camera_splitter_node", options)
  {
    cv::setNumThreads(1);
    const auto input_image_topic = declare_parameter<std::string>(
      "input_image_topic", "/main_camera/image_raw_original");
    const auto input_camera_info_topic = declare_parameter<std::string>(
      "input_camera_info_topic", "/main_camera/camera_info_original");
    const auto output_image_topic = declare_parameter<std::string>(
      "output_image_topic", "/main_camera/image_raw");
    const auto output_camera_info_topic = declare_parameter<std::string>(
      "output_camera_info_topic", "/main_camera/camera_info");
    const auto throttled_image_topic = declare_parameter<std::string>(
      "throttled_image_topic", "/main_camera/image_raw_throttled");
    output_width_ = declare_parameter<int>("output_width", 320);
    output_height_ = declare_parameter<int>("output_height", 240);
    output_fps_ = declare_parameter<double>("output_fps", 40.0);
    throttled_fps_ = declare_parameter<double>("throttled_fps", 5.0);
    jpeg_quality_ = declare_parameter<int>("jpeg_quality", 80);

    if (output_width_ <= 0 || output_height_ <= 0) {
      throw std::invalid_argument("output_width and output_height must be positive");
    }
    if (jpeg_quality_ < 0 || jpeg_quality_ > 100) {
      throw std::invalid_argument("jpeg_quality must be between 0 and 100");
    }
    if (!std::isfinite(output_fps_) || output_fps_ <= 0.0 || output_fps_ > 1e9 ||
      !std::isfinite(throttled_fps_) || throttled_fps_ <= 0.0 || throttled_fps_ > 1e9)
    {
      throw std::invalid_argument("output_fps and throttled_fps must be finite and positive");
    }

    const auto qos = rclcpp::SensorDataQoS().keep_last(1);
    image_publisher_ = create_publisher<sensor_msgs::msg::Image>(output_image_topic, qos);
    camera_info_publisher_ = create_publisher<sensor_msgs::msg::CameraInfo>(
      output_camera_info_topic, qos);
    throttled_publisher_ = create_publisher<sensor_msgs::msg::Image>(
      throttled_image_topic, qos);
    compressed_throttled_publisher_ = create_publisher<sensor_msgs::msg::CompressedImage>(
      throttled_image_topic + "/compressed", qos);

    camera_info_subscription_ = create_subscription<sensor_msgs::msg::CameraInfo>(
      input_camera_info_topic, qos,
      [this](sensor_msgs::msg::CameraInfo::ConstSharedPtr message) {
        pending_info_ = std::move(message);
        process_pair();
      });
    image_subscription_ = create_subscription<sensor_msgs::msg::Image>(
      input_image_topic, qos,
      [this](sensor_msgs::msg::Image::UniquePtr message) {
        pending_image_ = std::move(message);
        process_pair();
      });
    hd_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    hd_timer_ = create_wall_timer(
      std::chrono::milliseconds(10), [this]() { publish_hd_frame(); }, hd_group_);

    RCLCPP_INFO(
      get_logger(), "Splitting camera stream to %dx%d at up to %.1f FPS and %.1f FPS HD",
      output_width_, output_height_, output_fps_, throttled_fps_);
  }

private:
  template<typename Message>
  static bool has_subscribers(const std::shared_ptr<rclcpp::Publisher<Message>> & publisher)
  {
    return publisher->get_intra_process_subscription_count() > 0 ||
           publisher->get_subscription_count() > 0;
  }

  static void scale_roi(sensor_msgs::msg::RegionOfInterest & roi, double scale_x, double scale_y)
  {
    roi.x_offset = static_cast<std::uint32_t>(std::lround(roi.x_offset * scale_x));
    roi.y_offset = static_cast<std::uint32_t>(std::lround(roi.y_offset * scale_y));
    roi.width = static_cast<std::uint32_t>(std::lround(roi.width * scale_x));
    roi.height = static_cast<std::uint32_t>(std::lround(roi.height * scale_y));
  }

  sensor_msgs::msg::CameraInfo::UniquePtr scaled_camera_info(
    const sensor_msgs::msg::CameraInfo & source,
    double scale_x,
    double scale_y) const
  {
    auto scaled = std::make_unique<sensor_msgs::msg::CameraInfo>(source);
    scaled->width = static_cast<std::uint32_t>(output_width_);
    scaled->height = static_cast<std::uint32_t>(output_height_);
    // Match cv_camera's rescale_camera_info for the v0.24 calibration.
    scaled->k[0] *= scale_x;
    scaled->k[2] *= scale_x;
    scaled->k[4] *= scale_y;
    scaled->k[5] *= scale_y;
    scaled->p[0] *= scale_x;
    scaled->p[2] *= scale_x;
    scaled->p[5] *= scale_y;
    scaled->p[6] *= scale_y;
    scale_roi(scaled->roi, scale_x, scale_y);
    return scaled;
  }

  void queue_hd_frame(sensor_msgs::msg::Image::UniquePtr message, int64_t stamp_ns)
  {
    if ((has_subscribers(throttled_publisher_) || has_subscribers(compressed_throttled_publisher_)) &&
      hd_cadence_.due(stamp_ns, throttled_fps_))
    {
      std::lock_guard<std::mutex> lock(hd_mutex_);
      pending_hd_ = std::move(message);
    }
  }

  void publish_hd_frame()
  {
    sensor_msgs::msg::Image::UniquePtr message;
    {
      std::lock_guard<std::mutex> lock(hd_mutex_);
      message = std::move(pending_hd_);
    }
    if (!message) {
      return;
    }
    const bool raw_requested = has_subscribers(throttled_publisher_);
    const bool jpeg_requested = has_subscribers(compressed_throttled_publisher_);
    if (!raw_requested && !jpeg_requested) {
      return;
    }
    if (jpeg_requested) {
      try {
        const auto encoding = sensor_msgs::image_encodings::isMono(message->encoding) ?
          sensor_msgs::image_encodings::MONO8 : sensor_msgs::image_encodings::BGR8;
        const auto image = cv_bridge::toCvShare(*message, {}, encoding);
        auto compressed = std::make_unique<sensor_msgs::msg::CompressedImage>();
        compressed->header = message->header;
        compressed->format = "jpeg";
        if (!cv::imencode(".jpg", image->image, compressed->data, {cv::IMWRITE_JPEG_QUALITY, jpeg_quality_})) {
          throw std::runtime_error("OpenCV JPEG encoding failed");
        }
        compressed_throttled_publisher_->publish(std::move(compressed));
      } catch (const std::exception & error) {
        RCLCPP_ERROR_THROTTLE(
          get_logger(), *get_clock(), 5000, "Could not encode throttled camera frame: %s", error.what());
      }
    }
    if (raw_requested) {
      throttled_publisher_->publish(std::move(message));
    }
  }

  void process_pair()
  {
    // Either callback may arrive first. Retain ownership of one image for
    // the HD branch and never stamp an earlier calibration with a new image.
    if (!pending_image_ || !pending_info_ ||
      pending_image_->header.stamp != pending_info_->header.stamp)
    {
      return;
    }
    auto message = std::move(pending_image_);
    const auto info = std::move(pending_info_);
    if (message->width == 0U || message->height == 0U) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Ignoring an empty camera frame");
      return;
    }

    const auto stamp_ns = rclcpp::Time(message->header.stamp).nanoseconds();
    if (fast_cadence_.due(stamp_ns, output_fps_)) {
      const bool image_requested = has_subscribers(image_publisher_);
      const bool info_requested = has_subscribers(camera_info_publisher_);
      try {
        auto scaled_message = image_requested ? resize_image(*message) : nullptr;
        if (info_requested) {
          publish_camera_info(*message, *info);
        }
        if (scaled_message) {
          image_publisher_->publish(std::move(scaled_message));
        }
      } catch (const cv_bridge::Exception & error) {
        RCLCPP_ERROR_THROTTLE(
          get_logger(), *get_clock(), 5000, "Could not convert camera frame: %s", error.what());
      } catch (const cv::Exception & error) {
        RCLCPP_ERROR_THROTTLE(
          get_logger(), *get_clock(), 5000, "Could not resize camera frame: %s", error.what());
      }
    }

    queue_hd_frame(std::move(message), stamp_ns);
  }

  sensor_msgs::msg::Image::UniquePtr resize_image(const sensor_msgs::msg::Image & message) const
  {
    const auto input = cv_bridge::toCvShare(message, {}, message.encoding);
    auto output = std::make_unique<sensor_msgs::msg::Image>();
    output->header = message.header;
    output->encoding = message.encoding;
    output->is_bigendian = std::endian::native == std::endian::big;
    output->width = static_cast<std::uint32_t>(output_width_);
    output->height = static_cast<std::uint32_t>(output_height_);
    output->step = output_width_ * input->image.elemSize();
    output->data.resize(static_cast<size_t>(output->step) * output_height_);
    cv::Mat resized(output_height_, output_width_, input->image.type(),
      output->data.data(), output->step);
    const bool downscale = output_width_ < input->image.cols && output_height_ < input->image.rows;
    cv::resize(input->image, resized, resized.size(), 0.0, 0.0,
      downscale ? cv::INTER_AREA : cv::INTER_LINEAR);
    return output;
  }

  void publish_camera_info(
    const sensor_msgs::msg::Image & message, const sensor_msgs::msg::CameraInfo & info)
  {
    if (info.header.frame_id == message.header.frame_id &&
      static_cast<std::uint64_t>(info.width) * message.height ==
      static_cast<std::uint64_t>(info.height) * message.width)
    {
      const auto width = info.width > 0U ? info.width : message.width;
      const auto height = info.height > 0U ? info.height : message.height;
      camera_info_publisher_->publish(scaled_camera_info(info,
        static_cast<double>(output_width_) / width, static_cast<double>(output_height_) / height));
      return;
    }
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
      "Camera calibration and capture have different frames or aspect ratios");
    auto fallback_info = std::make_unique<sensor_msgs::msg::CameraInfo>();
    fallback_info->header = message.header;
    fallback_info->width = static_cast<std::uint32_t>(output_width_);
    fallback_info->height = static_cast<std::uint32_t>(output_height_);
    camera_info_publisher_->publish(std::move(fallback_info));
  }

  int output_width_;
  int output_height_;
  int jpeg_quality_;
  double output_fps_;
  double throttled_fps_;
  CameraCadence fast_cadence_, hd_cadence_;
  std::mutex hd_mutex_;
  sensor_msgs::msg::Image::UniquePtr pending_hd_;
  rclcpp::CallbackGroup::SharedPtr hd_group_;
  rclcpp::TimerBase::SharedPtr hd_timer_;
  sensor_msgs::msg::Image::UniquePtr pending_image_;
  sensor_msgs::msg::CameraInfo::ConstSharedPtr pending_info_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr image_publisher_;
  rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr camera_info_publisher_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr throttled_publisher_;
  rclcpp::Publisher<sensor_msgs::msg::CompressedImage>::SharedPtr compressed_throttled_publisher_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr camera_info_subscription_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_subscription_;
};

}  // namespace clover_core

RCLCPP_COMPONENTS_REGISTER_NODE(clover_core::CameraSplitterNode)
