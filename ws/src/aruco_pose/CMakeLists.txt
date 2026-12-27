cmake_minimum_required(VERSION 3.8)
project(aruco_pose)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(clover_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc calib3d aruco)
find_package(message_filters REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(tf2_ros REQUIRED)

add_library(aruco_pose_components SHARED
  src/aruco_components.cpp
)
target_compile_features(aruco_pose_components PUBLIC cxx_std_20)
target_include_directories(aruco_pose_components PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(aruco_pose_components ${OpenCV_LIBRARIES})
ament_target_dependencies(aruco_pose_components
  cv_bridge
  clover_msgs
  geometry_msgs
  rclcpp
  message_filters
  visualization_msgs
  rclcpp_components
  sensor_msgs
  tf2
  tf2_geometry_msgs
  tf2_ros
)
rclcpp_components_register_nodes(aruco_pose_components
  "aruco_pose::ArucoDetectNode"
  "aruco_pose::ArucoMapNode"
)

install(TARGETS aruco_pose_components
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

install(PROGRAMS
  scripts/genmap.py
  scripts/genmap
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_ros REQUIRED)
  ament_add_ros_isolated_pytest_test(aruco_map test/test_aruco_map.py TIMEOUT 90)
endif()

ament_export_dependencies(cv_bridge clover_msgs rclcpp rclcpp_components sensor_msgs)
ament_package()
