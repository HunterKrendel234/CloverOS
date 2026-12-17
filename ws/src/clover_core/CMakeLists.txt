cmake_minimum_required(VERSION 3.8)
project(clover_core)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(mavros_msgs REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc calib3d imgcodecs)
find_package(rclcpp REQUIRED)
find_package(rcl_interfaces REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(clover_msgs REQUIRED)
list(APPEND CMAKE_MODULE_PATH "/usr/share/cmake/geographiclib")
find_package(GeographicLib REQUIRED)

function(add_clover_component target source plugin)
  add_library(${target} SHARED ${source})
  target_compile_features(${target} PUBLIC cxx_std_20)
  target_include_directories(${target} PRIVATE ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(${target} ${OpenCV_LIBRARIES})
  ament_target_dependencies(${target}
    cv_bridge
    geometry_msgs
    mavros_msgs
    rclcpp
    rclcpp_components
    sensor_msgs
    std_msgs
    std_srvs
    tf2
    tf2_geometry_msgs
    tf2_ros
    clover_msgs
  )
  rclcpp_components_register_nodes(${target} "${plugin}")
  install(TARGETS ${target}
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
  )
endfunction()

add_clover_component(
  camera_splitter_node
  src/camera_splitter_node.cpp
  "clover_core::CameraSplitterNode"
)
add_clover_component(
  optical_flow_node
  src/optical_flow_node.cpp
  "clover_core::OpticalFlowNode"
)
add_clover_component(
  vpe_publisher_node
  src/vpe_publisher_node.cpp
  "clover_core::VpePublisherNode"
)

add_executable(simple_offboard src/simple_offboard_node.cpp)
target_compile_features(simple_offboard PUBLIC cxx_std_20)
ament_target_dependencies(simple_offboard
  rcl_interfaces
  builtin_interfaces
  clover_msgs
  geometry_msgs
  mavros_msgs
  rclcpp
  sensor_msgs
  std_msgs
  std_srvs
  tf2
  tf2_geometry_msgs
  tf2_ros
)
target_include_directories(simple_offboard PRIVATE ${GeographicLib_INCLUDE_DIRS})
target_link_libraries(simple_offboard ${GeographicLib_LIBRARIES})
install(TARGETS simple_offboard DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_flow_timing test/test_flow_timing.cpp)
  target_compile_features(test_flow_timing PRIVATE cxx_std_20)
  target_include_directories(test_flow_timing PRIVATE src)
  foreach(test IN ITEMS test_height_guard test_px4_height)
    ament_add_gtest(${test} test/${test}.cpp)
    target_compile_features(${test} PRIVATE cxx_std_20)
    target_include_directories(${test} PRIVATE src)
  endforeach()
  ament_add_gtest(test_offboard_command test/test_offboard_command.cpp)
  ament_target_dependencies(test_offboard_command mavros_msgs)
  target_compile_features(test_offboard_command PRIVATE cxx_std_20)
  target_include_directories(test_offboard_command PRIVATE src)
endif()

ament_export_dependencies(cv_bridge rclcpp rclcpp_components sensor_msgs std_msgs)
ament_package()
