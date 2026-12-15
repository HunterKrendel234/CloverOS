// Port of Clover v0.24 aruco_pose, Copyright (C) 2018 Copter Express Technologies.
// Distributed under the MIT License (https://opensource.org/licenses/MIT).
#pragma once

#include <cmath>
#include <vector>

#include <opencv2/aruco.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/core/version.hpp>
#if CV_VERSION_MAJOR > 4 || (CV_VERSION_MAJOR == 4 && CV_VERSION_MINOR >= 7)
#include <opencv2/objdetect/aruco_detector.hpp>
#define CLOVER_HAS_MODERN_ARUCO 1
#else
#define CLOVER_HAS_MODERN_ARUCO 0
#endif
#include <tf2/LinearMath/Matrix3x3.hpp>
#include <tf2/LinearMath/Quaternion.hpp>
#include <tf2/LinearMath/Transform.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>

namespace aruco_pose
{
using Corners = std::vector<std::vector<cv::Point2f>>;
using ObjectPoints = std::vector<std::vector<cv::Point3f>>;
#if CLOVER_HAS_MODERN_ARUCO
using Dictionary = cv::aruco::Dictionary;
#else
using Dictionary = cv::Ptr<cv::aruco::Dictionary>;
#endif

inline Dictionary dictionary(int id)
{
#if CLOVER_HAS_MODERN_ARUCO
  return cv::aruco::getPredefinedDictionary(static_cast<cv::aruco::PredefinedDictionaryType>(id));
#else
  return cv::aruco::getPredefinedDictionary(static_cast<cv::aruco::PREDEFINED_DICTIONARY_NAME>(id));
#endif
}

// Top left, top right, bottom right, bottom left. Z points out of the marker.
inline std::vector<cv::Point3f> marker_corners(double length, const tf2::Transform & pose)
{
  const double half = length / 2.0;
  std::vector<cv::Point3f> corners;
  corners.reserve(4);
  for (const auto & point : {
      tf2::Vector3(-half, half, 0), tf2::Vector3(half, half, 0),
      tf2::Vector3(half, -half, 0), tf2::Vector3(-half, -half, 0)})
  {
    const auto world = pose * point;
    corners.emplace_back(world.x(), world.y(), world.z());
  }
  return corners;
}

inline tf2::Quaternion quaternion_from_rvec(const cv::Vec3d & rvec)
{
  const double angle = cv::norm(rvec);
  if (angle == 0.0) {
    return tf2::Quaternion::getIdentity();
  }
  return tf2::Quaternion(tf2::Vector3(rvec[0], rvec[1], rvec[2]), angle);
}

inline tf2::Quaternion align_to_vertical(
  const tf2::Quaternion & orientation, tf2::Quaternion vertical,
  bool flip_vertical, bool auto_flip)
{
  double roll, pitch, yaw;
  tf2::Matrix3x3(orientation).getRPY(roll, pitch, yaw);
  if (flip_vertical || (auto_flip && std::abs(pitch) <= CV_PI / 2 &&
    std::abs(roll) <= CV_PI / 2))
  {
    tf2::Quaternion flip;
    flip.setRPY(CV_PI, 0, 0);
    vertical *= flip;
  }
  // The reference extracts yaw of the vertical frame expressed in the observed frame.
  const auto relative = tf2::Matrix3x3(orientation).transposeTimes(tf2::Matrix3x3(vertical));
  relative.getRPY(roll, pitch, yaw);
  tf2::Quaternion heading;
  heading.setRPY(0, 0, -yaw);
  return vertical * heading;
}

struct Estimate
{
  cv::Vec3d rotation, translation;
  cv::Scalar center{};
  int matched = 0;

  tf2::Transform transform(const tf2::Quaternion & orientation) const
  {
    // Restore the map origin *after* applying known vertical at the centroid.
    const tf2::Vector3 offset(center[0], center[1], center[2]);
    const tf2::Vector3 origin(translation[0], translation[1], translation[2]);
    return tf2::Transform(orientation, origin - tf2::quatRotate(orientation, offset));
  }
};

inline bool estimate_marker(
  const std::vector<cv::Point2f> & corners, float length,
  const cv::Mat & matrix, const cv::Mat & distortion, Estimate & pose)
{
  // estimatePoseSingleMarkers uses iterative solvePnP with a centered CCW square.
  const auto square = marker_corners(length, tf2::Transform::getIdentity());
  return cv::solvePnP(square, corners, matrix, distortion, pose.rotation, pose.translation) &&
         std::isfinite(cv::norm(pose.rotation)) && std::isfinite(cv::norm(pose.translation));
}

inline cv::Ptr<cv::aruco::Board> make_board(
  const ObjectPoints & points, const Dictionary & dict, const std::vector<int> & ids)
{
#if CLOVER_HAS_MODERN_ARUCO
  return cv::makePtr<cv::aruco::Board>(points, dict, ids);
#else
  return cv::aruco::Board::create(points, dict, ids);
#endif
}

inline bool estimate_board(
  const cv::Ptr<cv::aruco::Board> & board, const Corners & corners,
  const std::vector<int> & ids, const cv::Mat & matrix, const cv::Mat & distortion,
  bool known_vertical, Estimate & pose)
{
  if (!board || ids.empty()) {
    return false;
  }
  cv::Mat objects, images;
#if CLOVER_HAS_MODERN_ARUCO
  board->matchImagePoints(corners, ids, objects, images);
#else
  cv::aruco::getBoardObjectAndImagePoints(board, corners, ids, objects, images);
#endif
  if (objects.empty()) {
    return false;
  }
  pose.matched = static_cast<int>(objects.total() / 4);
  pose.center = known_vertical ? cv::mean(objects) : cv::Scalar();
  if (known_vertical) {
    cv::subtract(objects, pose.center, objects);
  }
  // Equivalent to estimatePoseBoard if known_vertical is empty.
  return cv::solvePnP(objects, images, matrix, distortion, pose.rotation, pose.translation) &&
         std::isfinite(cv::norm(pose.rotation)) && std::isfinite(cv::norm(pose.translation));
}
}  // namespace aruco_pose
