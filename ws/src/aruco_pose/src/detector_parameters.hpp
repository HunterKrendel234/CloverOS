// Detector.cfg and aruco.launch from Clover v0.24, expressed as ROS 2 parameters.
#pragma once

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/aruco.hpp>
#include <rclcpp/rclcpp.hpp>

namespace aruco_pose
{
inline cv::aruco::DetectorParameters detector_parameters(
  rclcpp::Node & node, const std::vector<rclcpp::Parameter> & changes = {})
{
  // Use one table for initial declaration and atomic runtime reconfiguration.
  const auto read = [&node, &changes]<typename T>(
      const std::string & name, T initial, double minimum, double maximum) {
      rclcpp::Parameter value = node.has_parameter(name) ?
        node.get_parameter(name) : rclcpp::Parameter(name, node.declare_parameter<T>(name, initial));
      for (const auto & change : changes) {
        if (change.get_name() == name) {
          value = change;
        }
      }
      const T result = value.get_value<T>();
      if (!std::isfinite(result) || result < minimum || result > maximum) {
        throw std::invalid_argument("Invalid detector parameter " + name);
      }
      return result;
    };
  cv::aruco::DetectorParameters p;
  p.adaptiveThreshConstant = read("adaptive_thresh_constant", 7.0, 0, 100);
  p.adaptiveThreshWinSizeMin = read("adaptive_thresh_win_size_min", 3, 3, 100);
  p.adaptiveThreshWinSizeMax = read("adaptive_thresh_win_size_max", 23, p.adaptiveThreshWinSizeMin, 100);
  p.adaptiveThreshWinSizeStep = read("adaptive_thresh_win_size_step", 10, 1, 100);
  p.cornerRefinementMaxIterations = read("corner_refinement_max_iterations", 30, 1, 1000);
  p.cornerRefinementMethod = read("corner_refinement_method", 2, 0, 3);
  p.cornerRefinementMinAccuracy = read("corner_refinement_min_accuracy", 0.1, 0, 1);
  p.cornerRefinementWinSize = read("corner_refinement_win_size", 5, 1, 100);
  p.detectInvertedMarker = read("detect_inverted_marker", false, 0, 1);
  p.errorCorrectionRate = read("error_correction_rate", 0.6, 0, 1);
  p.minCornerDistanceRate = read("min_corner_distance_rate", 0.05, 0, 0.25);
  p.markerBorderBits = read("marker_border_bits", 1, 1, 10);
  p.maxErroneousBitsInBorderRate = read("max_erroneous_bits_in_border_rate", 0.35, 0, 1);
  p.minDistanceToBorder = read("min_distance_to_border", 3, 0, 1000);
  p.minMarkerDistanceRate = read("min_marker_distance_rate", 0.05, 0, 1);
  p.minMarkerPerimeterRate = read("min_marker_perimeter_rate", 0.075, 0, 4);
  p.maxMarkerPerimeterRate = read("max_marker_perimeter_rate", 4.0, p.minMarkerPerimeterRate, 4);
  p.minOtsuStdDev = read("min_otsu_std_dev", 5.0, 0, 100);
  p.perspectiveRemoveIgnoredMarginPerCell =
    read("perspective_remove_ignored_margin_per_cell", 0.13, 0, 1);
  p.perspectiveRemovePixelPerCell = read("perspective_remove_pixel_per_cell", 4, 1, 100);
  p.polygonalApproxAccuracyRate = read("polygonal_approx_accuracy_rate", 0.03, 0, 1);
  p.aprilTagQuadDecimate = read("april_tag_quad_decimate", 0.0, 0, 1000);
  p.aprilTagQuadSigma = read("april_tag_quad_sigma", 0.0, 0, 1000);
  if (p.minMarkerPerimeterRate <= 0 || p.polygonalApproxAccuracyRate <= 0 ||
    (p.cornerRefinementMethod == cv::aruco::CORNER_REFINE_SUBPIX &&
    p.cornerRefinementMinAccuracy <= 0))
  {
    throw std::invalid_argument("Nonpositive ArUco perimeter, approximation or refinement accuracy");
  }
  return p;
}
}  // namespace aruco_pose
