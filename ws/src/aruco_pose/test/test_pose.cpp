#include <gtest/gtest.h>
#include "pose.hpp"

namespace aruco_pose
{
namespace
{
const cv::Mat k = (cv::Mat_<double>(3, 3) << 332.47884746, 0, 320, 0, 333.17618479, 240, 0, 0, 1);
const cv::Mat d = (cv::Mat_<double>(1, 8) <<
  0.215356885, -0.117472846, -0.000306197672, -0.000109444025,
  -0.00453657258, 0.573090623, -0.127574577, -0.0286125589);
const cv::Vec3d rvec(-2.87, 0.18, 0.07);
const cv::Vec3d tvec(-0.2, 0.3, 2.4);

TEST(ArUco, Clover024BasicFixture)
{
  // v0.24 aruco_pose/test/{basic.py,basic.txt,camera_info.yaml,map.png}.
  // These measured SUBPIX corners let CI run without the gitignored reference tree.
  const cv::Mat matrix = (cv::Mat_<double>(3, 3) <<
    643.229809, 0, 356.811289, 0, 644.318982, 299.150067, 0, 0, 1);
  const cv::Mat distortion = (cv::Mat_<double>(1, 5) <<
    -0.422907, 0.202567, 0.000781, 0.000447, 0);
  const auto box = [](float x1, float y1, float x2, float y2) {
      return std::vector<cv::Point2f>{{x1, y1}, {x2, y1}, {x2, y2}, {x1, y2}};
    };
  const Corners corners{
    box(415.55774F, 335.55774F, 509.44226F, 429.44226F),
    box(129.55772F, 335.55774F, 223.44228F, 429.44226F),
    box(52.557724F, 205.55772F, 113.442276F, 265.44226F),
    box(415.55774F, 49.557724F, 509.44226F, 143.44228F),
    box(129.55772F, 49.557724F, 223.44228F, 143.44228F)};
  Estimate estimate;
  ASSERT_TRUE(estimate_marker(corners[4], 0.1F, matrix, distortion, estimate));
  EXPECT_LT(cv::norm(estimate.translation - cv::Vec3d(-0.180517, -0.200697, 0.585768)), 1e-4);
  EXPECT_NEAR(quaternion_from_rvec(estimate.rotation).x(), -0.961738, 1e-4);
  ASSERT_TRUE(estimate_marker(corners[2], 0.33F, matrix, distortion, estimate));
  EXPECT_NEAR(quaternion_from_rvec(estimate.rotation).w(), -0.150094, 1e-4);

  ObjectPoints objects;
  for (int i = 0; i < 4; ++i) {
    objects.push_back(marker_corners(0.33,
      tf2::Transform(tf2::Quaternion::getIdentity(), tf2::Vector3(i % 2, i / 2, 0))));
  }
  const auto board = make_board(objects, dictionary(2), {1, 2, 3, 4});
  ASSERT_TRUE(estimate_board(board, corners, {2, 1, 100, 4, 3}, matrix, distortion, false, estimate));
  EXPECT_EQ(estimate.matched, 4);
  EXPECT_LT(cv::norm(estimate.translation - cv::Vec3d(-0.629168, 0.293823, 2.126413)), 1e-4);
  const auto orientation = quaternion_from_rvec(estimate.rotation);
  EXPECT_NEAR(orientation.x(), -0.998384, 1e-4);
  EXPECT_NEAR(orientation.y(), -0.0000052, 1e-4);
  EXPECT_NEAR(orientation.z(), -0.030086, 1e-4);
  EXPECT_NEAR(orientation.w(), 0.048214, 1e-4);
}

TEST(ArUco, MarkerCornerOrderAndPose)
{
  const auto corners = marker_corners(0.2, tf2::Transform::getIdentity());
  EXPECT_EQ(corners, (std::vector<cv::Point3f>{
    {-0.1F, 0.1F, 0}, {0.1F, 0.1F, 0}, {0.1F, -0.1F, 0}, {-0.1F, -0.1F, 0}}));
  std::vector<cv::Point2f> pixels;
  cv::projectPoints(corners, rvec, tvec, k, d, pixels);
  Estimate estimate;
  ASSERT_TRUE(estimate_marker(pixels, 0.2F, k, d, estimate));
  EXPECT_LT(cv::norm(estimate.rotation - rvec), 1e-4);
  EXPECT_LT(cv::norm(estimate.translation - tvec), 1e-4);
  // Preserve the angle-axis sign, even for rotations close to -pi.
  EXPECT_LT(quaternion_from_rvec(estimate.rotation).x(), 0.0);
  ASSERT_TRUE(estimate_marker(pixels, 0.1F, k, d, estimate));
  EXPECT_LT(cv::norm(estimate.translation - tvec * 0.5), 1e-4);
}

TEST(ArUco, MapAndDetectedBoardFrames)
{
  tf2::Quaternion rotated;
  rotated.setRPY(0, 0, CV_PI / 2);
  const ObjectPoints objects{
    marker_corners(0.2, tf2::Transform::getIdentity()),
    marker_corners(0.4, tf2::Transform(rotated, tf2::Vector3(1, 0.8, 0)))};
  EXPECT_FLOAT_EQ(objects[1][0].x, 0.8F);
  EXPECT_FLOAT_EQ(objects[1][0].y, 0.6F);
  const auto board = make_board(objects, dictionary(2), {1, 2});
  Corners corners(3);
  cv::projectPoints(objects[0], rvec, tvec, k, d, corners[1]);
  cv::projectPoints(objects[1], rvec, tvec, k, d, corners[0]);
  corners[2] = corners[0];
  Estimate estimate;
  EXPECT_FALSE(estimate_board(board, corners, {5, 6, 7}, k, d, false, estimate));

  // Matching is by ID; ignore the foreign marker.
  ASSERT_TRUE(estimate_board(board, corners, {2, 1, 7}, k, d, false, estimate));
  EXPECT_EQ(estimate.matched, 2);
  EXPECT_LT(cv::norm(estimate.rotation - rvec), 1e-4);
  EXPECT_LT(cv::norm(estimate.translation - tvec), 1e-4);

  ASSERT_TRUE(estimate_board(board, corners, {2, 1, 7}, k, d, true, estimate));
  EXPECT_NEAR(estimate.center[0], 0.5, 1e-6);
  EXPECT_NEAR(estimate.center[1], 0.4, 1e-6);
  const auto observed = quaternion_from_rvec(estimate.rotation);
  const auto pose = estimate.transform(observed);
  EXPECT_NEAR(pose.getOrigin().x(), tvec[0], 1e-4);
  EXPECT_NEAR(pose.getOrigin().y(), tvec[1], 1e-4);
  EXPECT_NEAR(pose.getOrigin().z(), tvec[2], 1e-4);

  tf2::Quaternion vertical;
  vertical.setRPY(CV_PI, 0, 0);
  const auto corrected = estimate.transform(align_to_vertical(observed, vertical, false, false));
  const tf2::Vector3 center(0.5, 0.4, 0);
  EXPECT_LT((corrected * center - pose * center).length(), 1e-6);
  EXPECT_NEAR(corrected.getBasis()[2][2], -1, 1e-6);
}

TEST(ArUco, VerticalPreservesYawAndFlipsCeiling)
{
  tf2::Quaternion observed;
  observed.setRPY(0, 0, 0.65);
  const auto vertical = tf2::Quaternion::getIdentity();
  const auto floor = align_to_vertical(observed, vertical, false, false);
  EXPECT_NEAR(floor.dot(observed), 1, 1e-6);
  const auto ceiling = align_to_vertical(observed, vertical, true, false);
  const auto automatic = align_to_vertical(observed, vertical, false, true);
  EXPECT_NEAR(ceiling.dot(automatic), 1, 1e-6);
  EXPECT_NEAR(tf2::Matrix3x3(ceiling)[2][2], -1, 1e-6);
}
}  // namespace
}  // namespace aruco_pose
