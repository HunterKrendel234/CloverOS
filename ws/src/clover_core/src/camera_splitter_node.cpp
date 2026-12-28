#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

#include <message_filters/subscriber.hpp>
#include <message_filters/time_synchronizer.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/region_of_interest.hpp>
#include <std_msgs/msg/header.hpp>

namespace clover_core
{

class CameraSplitterNode final : public rclcpp::Node
{
public:
  using Image = sensor_msgs::msg::Image;
  using Info = sensor_msgs::msg::CameraInfo;

  explicit CameraSplitterNode(const rclcpp::NodeOptions & options)
  : Node("camera_splitter_node", options)
  {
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
    output_fps_ = declare_parameter<double>("output_fps", 30.0);
    timestamp_offset_ = declare_parameter<double>("timestamp_offset", 0.0);
    throttled_fps_ = declare_parameter<double>("throttled_fps", 5.0);
    jpeg_quality_ = declare_parameter<int>("jpeg_quality", 80);

    if (output_width_ <= 0 || output_height_ <= 0 || output_width_ % 2) {
      throw std::invalid_argument("output_width and output_height must be positive with an even width");
    }
    if (!std::isfinite(timestamp_offset_)) {
      throw std::invalid_argument("timestamp_offset must be finite");
    }
    if (jpeg_quality_ < 0 || jpeg_quality_ > 100) {
      throw std::invalid_argument("jpeg_quality must be between 0 and 100");
    }
    if (!std::isfinite(output_fps_) || output_fps_ <= 0.0 ||
      !std::isfinite(throttled_fps_) || throttled_fps_ <= 0.0)
    {
      throw std::invalid_argument("output_fps and throttled_fps must be finite and positive");
    }

    const auto qos = rclcpp::SensorDataQoS().keep_last(1);
    image_publisher_ = create_publisher<Image>(output_image_topic, qos);
    camera_info_publisher_ = create_publisher<Info>(output_camera_info_topic, qos);
    throttled_publisher_ = create_publisher<Image>(throttled_image_topic, qos);
    compressed_throttled_publisher_ = create_publisher<sensor_msgs::msg::CompressedImage>(
      throttled_image_topic + "/compressed", qos);

    images_.subscribe(this, input_image_topic, qos.get_rmw_qos_profile());
    infos_.subscribe(this, input_camera_info_topic, qos.get_rmw_qos_profile());
    sync_.registerCallback([this](const Image::ConstSharedPtr & msg, const Info::ConstSharedPtr & info,
      const auto & ...) {
      try {
        split(msg, *info);
      } catch (const std::exception & error) {
        RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "%s", error.what());
      }
    });
    hd_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    hd_timer_ = create_wall_timer(
      std::chrono::milliseconds(1), [this]() { publish_hd_frame(); }, hd_group_, false);

    RCLCPP_INFO(
      get_logger(), "Splitting camera stream to %dx%d at up to %.1f FPS and %.1f FPS HD",
      output_width_, output_height_, output_fps_, throttled_fps_);
  }

private:
  static bool due(double & deadline, double stamp, double fps)
  {
    const double period = 1.0 / fps;
    if (stamp < deadline - period || stamp > deadline + period) {
      deadline = stamp;
    }
    if (stamp + 0.0005 < deadline) {
      return false;
    }
    deadline = std::max(deadline, stamp - period / 2) + period;
    return true;
  }

  static void scale_roi(sensor_msgs::msg::RegionOfInterest & roi, double scale_x, double scale_y)
  {
    roi.x_offset = static_cast<std::uint32_t>(std::lround(roi.x_offset * scale_x));
    roi.y_offset = static_cast<std::uint32_t>(std::lround(roi.y_offset * scale_y));
    roi.width = static_cast<std::uint32_t>(std::lround(roi.width * scale_x));
    roi.height = static_cast<std::uint32_t>(std::lround(roi.height * scale_y));
  }

  Info::UniquePtr scaled_camera_info(
    const Info & source, const std_msgs::msg::Header & header, double scale_x, double scale_y) const
  {
    auto scaled = std::make_unique<sensor_msgs::msg::CameraInfo>(source);
    scaled->header = header;
    scaled->width = static_cast<std::uint32_t>(output_width_);
    scaled->height = static_cast<std::uint32_t>(output_height_);
    for (size_t column = 0; column < 3; ++column) {
      scaled->k[column] *= scale_x;
      scaled->k[3 + column] *= scale_y;
    }
    for (size_t column = 0; column < 4; ++column) {
      scaled->p[column] *= scale_x;
      scaled->p[4 + column] *= scale_y;
    }
    // Distortion acts on normalized coordinates. D and R are resolution independent.
    scale_roi(scaled->roi, scale_x, scale_y);
    return scaled;
  }

  static bool yuyv(const Image & msg)
  {
    return msg.encoding == "yuv422_yuy2" || msg.encoding == "yuyv" || msg.encoding == "YUYV";
  }

  static cv::Mat pixels(const Image::ConstSharedPtr & msg)
  {
    const bool packed = yuyv(*msg);
    if (!packed && msg->encoding != "bgr8" && msg->encoding != "rgb8") {
      throw std::invalid_argument("Unsupported camera encoding " + msg->encoding);
    }
    if (!msg->width || !msg->height || (packed && msg->width % 2) ||
      msg->step < msg->width * (packed ? 2UL : 3UL) ||
      msg->data.size() < static_cast<size_t>(msg->step) * msg->height)
    {
      throw std::invalid_argument("Invalid camera dimensions or row stride");
    }
    // Read-only view. libcamera can pad rows beyond the active pixel width.
    return cv::Mat(msg->height, msg->width, packed ? CV_8UC2 : CV_8UC3,
      const_cast<uint8_t *>(msg->data.data()), msg->step);
  }

  static Image::UniquePtr bgr(const std_msgs::msg::Header & header, int width, int height)
  {
    auto output = std::make_unique<Image>();
    output->header = header;
    output->encoding = "bgr8";
    output->width = width;
    output->height = height;
    output->step = width * 3;
    output->data.resize(static_cast<size_t>(output->step) * height);
    return output;
  }

  void split(const Image::ConstSharedPtr & msg, const Info & info)
  {
    const rclcpp::Time capture(msg->header.stamp);
    const double stamp = capture.seconds();
    const bool raw = throttled_publisher_->get_subscription_count() +
      throttled_publisher_->get_intra_process_subscription_count() > 0;
    const bool jpeg = compressed_throttled_publisher_->get_subscription_count() +
      compressed_throttled_publisher_->get_intra_process_subscription_count() > 0;
    if ((raw || jpeg) && due(next_hd_, stamp, throttled_fps_)) {
      std::lock_guard<std::mutex> lock(hd_mutex_);
      pending_hd_ = msg;
      hd_timer_->reset();
    }
    if (!due(next_fast_, stamp, output_fps_)) {
      return;
    }
    if (info.header.frame_id != msg->header.frame_id || info.width != msg->width ||
      info.height != msg->height || !(info.k[0] > 0 && info.k[4] > 0))
    {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Invalid or mismatched camera calibration");
      return;
    }
    // Shift only the synchronized fast pair to mid-frame exposure. HD and pacing use capture time.
    auto header = msg->header;
    if (timestamp_offset_ != 0.0) {
      header.stamp = capture + rclcpp::Duration::from_seconds(timestamp_offset_);
    }
    if (camera_info_publisher_->get_subscription_count() +
      camera_info_publisher_->get_intra_process_subscription_count() > 0)
    {
      camera_info_publisher_->publish(scaled_camera_info(info, header,
        static_cast<double>(output_width_) / info.width, static_cast<double>(output_height_) / info.height));
    }
    if (image_publisher_->get_subscription_count() +
      image_publisher_->get_intra_process_subscription_count() == 0)
    {
      return;
    }
    const auto src = pixels(msg);
    auto output = bgr(header, output_width_, output_height_);
    cv::Mat dst(output_height_, output_width_, CV_8UC3, output->data.data(), output->step);
    if (yuyv(*msg)) {
      if (src.cols == 3 * dst.cols && src.rows == 3 * dst.rows) {
        // Each six-pixel strip gives two 3x3 luminance blocks and one chroma pair.
        pairs_.create(dst.rows, dst.cols / 2, CV_8UC4);
        for (int y = 0; y < dst.rows; ++y) {
          auto * out = pairs_.ptr<cv::Vec4b>(y);
          for (int x = 0; x < pairs_.cols; ++x) {
            int left = 0, right = 0, u = 0, v = 0;
            for (int row = 0; row < 3; ++row) {
              const auto * p = src.ptr<uint8_t>(3 * y + row) + 12 * x;
              left += p[0] + p[2] + p[4];
              right += p[6] + p[8] + p[10];
              u += p[1] + p[5] + p[9];
              v += p[3] + p[7] + p[11];
            }
            out[x] = cv::Vec4b((left + 4) / 9, (u + 4) / 9, (right + 4) / 9, (v + 4) / 9);
          }
        }
      } else {
        cv::resize(src.reshape(4), pairs_, cv::Size(dst.cols / 2, dst.rows), 0, 0, cv::INTER_AREA);
      }
      cv::cvtColor(pairs_.reshape(2), dst, cv::COLOR_YUV2BGR_YUY2);
    } else {
      cv::resize(src, dst, dst.size(), 0, 0, cv::INTER_AREA);
      if (msg->encoding == "rgb8") {
        cv::cvtColor(dst, dst, cv::COLOR_RGB2BGR);
      }
    }
    image_publisher_->publish(std::move(output));
  }

  void publish_hd_frame()
  {
    Image::ConstSharedPtr msg;
    {
      std::lock_guard<std::mutex> lock(hd_mutex_);
      hd_timer_->cancel();
      msg = std::move(pending_hd_);
    }
    const bool raw = throttled_publisher_->get_subscription_count() +
      throttled_publisher_->get_intra_process_subscription_count() > 0;
    const bool jpeg = compressed_throttled_publisher_->get_subscription_count() +
      compressed_throttled_publisher_->get_intra_process_subscription_count() > 0;
    if (!msg || (!raw && !jpeg)) {
      return;
    }
    try {
      cv::Mat frame = pixels(msg);
      Image::UniquePtr output;
      if (msg->encoding != "bgr8") {
        output = bgr(msg->header, msg->width, msg->height);
        cv::Mat dst(msg->height, msg->width, CV_8UC3, output->data.data(), output->step);
        cv::cvtColor(frame, dst, yuyv(*msg) ? cv::COLOR_YUV2BGR_YUY2 : cv::COLOR_RGB2BGR);
        frame = dst;
      }
      if (jpeg) {
        auto compressed = std::make_unique<sensor_msgs::msg::CompressedImage>();
        compressed->header = msg->header;
        compressed->format = "jpeg";
        if (cv::imencode(".jpg", frame, compressed->data, {cv::IMWRITE_JPEG_QUALITY, jpeg_quality_})) {
          compressed_throttled_publisher_->publish(std::move(compressed));
        }
      }
      if (raw) {
        if (output) {
          throttled_publisher_->publish(std::move(output));
        } else {
          throttled_publisher_->publish(*msg);
        }
      }
    } catch (const std::exception & error) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "%s", error.what());
    }
  }

  int output_width_, output_height_, jpeg_quality_;
  double output_fps_, throttled_fps_, timestamp_offset_;
  cv::Mat pairs_;
  double next_fast_{}, next_hd_{};
  std::mutex hd_mutex_;
  Image::ConstSharedPtr pending_hd_;
  rclcpp::CallbackGroup::SharedPtr hd_group_;
  rclcpp::TimerBase::SharedPtr hd_timer_;
  rclcpp::Publisher<Image>::SharedPtr image_publisher_, throttled_publisher_;
  rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr camera_info_publisher_;
  rclcpp::Publisher<sensor_msgs::msg::CompressedImage>::SharedPtr compressed_throttled_publisher_;
  message_filters::Subscriber<Image> images_;
  message_filters::Subscriber<Info> infos_;
  message_filters::TimeSynchronizer<Image, Info> sync_{images_, infos_, 2};
};

}  // namespace clover_core

RCLCPP_COMPONENTS_REGISTER_NODE(clover_core::CameraSplitterNode)
