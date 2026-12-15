// Clover v0.24 optical flow, Copyright (C) 2018 Copter Express Technologies
// Author: Oleg Kalachev <okalachev@gmail.com>, MIT license.
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <tf2/LinearMath/Quaternion.hpp>

namespace clover_core::flow
{

inline cv::Rect roi(
  cv::Size size, int pixels, double radians, const cv::Matx33d & k, const cv::Mat & distortion)
{
  if (radians != 0.0) {
    const auto xy = static_cast<float>(std::sin(radians / 2));
    const auto z = static_cast<float>(std::cos(radians / 2));
    const std::vector<cv::Point3f> rays{{-xy, -xy, z}, {xy, xy, z}};
    std::vector<cv::Point2f> corners;
    cv::projectPoints(rays, cv::Vec3d(0, 0, 0), cv::Vec3d(0, 0, 0), k, distortion, corners);
    return cv::Rect(
      cv::Point2i(std::lround(corners[0].x), std::lround(corners[0].y)),
      cv::Point2i(std::lround(corners[1].x), std::lround(corners[1].y)));
  }
  if (pixels != 0) {
    return {size.width / 2 - pixels / 2, size.height / 2 - pixels / 2, pixels, pixels};
  }
  return {cv::Point(), size};
}

inline tf2::Vector3 camera_rotation(
  cv::Point2d shift, cv::Size size, const cv::Matx33d & k, const cv::Mat & distortion)
{
  // Displace a single point at the full image center, even for an off-center ROI.
  const cv::Point2d center(size.width / 2, size.height / 2);
  const std::vector<cv::Point2d> distorted{center + shift};
  std::vector<cv::Point2d> rectified;
  cv::undistortPoints(distorted, rectified, k, distortion, cv::noArray(), k);
  const auto pixels = rectified.front() - center;
  const double flow_x = std::atan2(pixels.x, k(0, 0));
  const double flow_y = std::atan2(pixels.y, k(1, 1));
  return {flow_y, -flow_x, 0.0};
}

inline tf2::Vector3 gyro(const tf2::Quaternion & previous, const tf2::Quaternion & current)
{
  // Both rotations transform local-frame vectors into the optical frame.
  const auto delta = ((current - previous) * previous.inverse()) * 2.0;
  return {-delta.x(), -delta.y(), -delta.z()};
}

inline uint8_t quality(double response)
{
  // Truncate before conversion to the v0.24 byte, including responses just above 1.
  return static_cast<uint8_t>(static_cast<int>(response * 255));
}

inline uint32_t integration_us(int64_t elapsed_ns)
{
  // A stale pair primes the next calculation. A nonpositive dt cannot encode a rate.
  if (elapsed_ns < 1000 || elapsed_ns > 100'000'000) {
    return 0;
  }
  return static_cast<uint32_t>(elapsed_ns / 1000);
}

}  // namespace clover_core::flow
