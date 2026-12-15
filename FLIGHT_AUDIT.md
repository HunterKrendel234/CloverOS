# CloverOS 1.8 flight stack audit

This port uses the local `reference/clover-0.24/clover-0.24/` snapshot for Clover behavior. The v0.25 documentation target, message definitions, compatibility library, dashboard, Clever Show, Wi-Fi, LED, autocalibration and CI files are unchanged. No FCU parameters were written. No aircraft was connected or armed.

**Release status** — Unverified on the Pi and both FCUs. The observations below identify code differences and possible failure paths. They cannot establish why either aircraft lost position control. That requires matching camera, flow, TF, range, vision and FCU logs from the same interval. A successful stationary check cannot establish safe flight.

## PX4 event 2186304

On stock PX4 1.13.3 this is **an emergency battery warning**. The [commander source](https://github.com/PX4/PX4-Autopilot/blob/v1.13.3/src/modules/commander/state_machine_helper.cpp#L912-L923) emits `commander_bat_emerg` in the emergency branch with no scheduled battery action. The [PX4 event hash](https://github.com/PX4/PX4-Autopilot/blob/v1.13.3/platforms/common/include/px4_platform_common/events.h#L54-L100) and [MAVROS 24-bit mask](https://github.com/mavlink/mavros/blob/2.16.0/mavros/src/plugins/sys_status.cpp#L994-L1003) give 2186304. The [unavailable-mode event](https://github.com/PX4/PX4-Autopilot/blob/v1.13.3/src/modules/commander/Commander.cpp#L3228-L3236) gives 10503063. The reported event alone does not identify the cause of the switch back to STABILIZED.

Keep the aircraft disarmed. Review the matching ULog battery voltage, current, remaining charge, warning level, estimator validity and navigation state together. Confirm battery condition and power-monitor readings before any further flight. Selfcheck fails if it observes either emergency battery event (2186304 or 3227715) during its run. A later clean check cannot rule out an earlier battery emergency.

## Findings and changes

| File or path under `ws/src` | Before the port | Restored behavior and limits |
|---|---|---|
| `clover_core/src/optical_flow_node.cpp` | A contrast gate, DFT bias correction, different window handling, quality clamping, IMU integration and optional TF fallback departed from `clover/src/optical_flow.cpp`. Launch allowed flow alongside recent VPE. | Pair image and calibration by capture stamp. Use the projected 0.8 rad ROI, mono float images, Hann-windowed phase correlation, displaced image center, K/D undistortion, focal lengths, response × 255 byte conversion and stamped TF gyro. Retain the previous successful frame for the actual pair interval in µs. A gap over 100 ms primes a new pair. Duplicate, reversed or sub-µs intervals cannot yield a useful rate. Missing attitude TF leaves the configured NaNs, which selfcheck reports. Publish shift, angular velocity and debug. The CloverOS `velocity` alias carries angular velocity in rad/s. |
| `clover_core/src/vpe_publisher_node.cpp` | Extra offset invalidation, cached estimates, jump gating and fixed covariance values could change which observations reached PX4. | Use the board stamp to look up `aruco_map_detected ← base_link` with the original 20 ms wait. Recompute the static `map → aruco_map` offset on first success, explicit reset or a gap **over 3 s** since the last successful observation. A real gap can still reset it in flight. Direct input uses local yaw when forming the offset. Use PoseStamped by default for both estimators. Force-init and its legacy alias use the 10 Hz zero timer and 5 s timeout/duration. |
| `aruco_pose/src/aruco_components.cpp` | Detector and overlay rate caps, subpixel refinement, image/calibration pairing, override handling, tilt correction, map parsing, TF and visualization differed from the two v0.24 nodes. | Use dictionary 2, contour refinement, perimeter fraction 0.075, off-map length 0.22 m, map lengths and explicit overrides. Match stamps for input, board estimation and vertical TF. Preserve floor/ceiling behavior, per-marker and board poses, retained map, debug and visualization. Mapped IDs belong to the static map. Avoid duplicate dynamic children. Use the reference OpenCV pinhole K/D path. A lens named “fisheye” does not select an equidistant camera model here. |
| `clover_core/src/simple_offboard_node.cpp` | Telemetry and setpoints used different TF times, XY and altitude updates were coupled in some paths, and global azimuth, terrain, target and transition behavior differed from `simple_offboard.cpp`. | Restore stamped telemetry and yaw-only body, range-derived terrain, frame-relative targets, independent XY/Z/velocity/yaw transforms and NaN holds. Use GeographicLib destination azimuth, speed default 0.5 m/s, 30 Hz setpoints, one mode request and state confirmation. Cover telemetry, local/global navigation, position, velocity, attitude, rates, altitude, yaw, yaw rate, land and release. A 3 s state timeout is the default. Preserve State and NavTarget. POSCTL is controlled by PX4. These service changes do not diagnose a POSCTL rejection. |
| `clover_core/src/camera_splitter_node.cpp`, `clover_bringup/camera_info/` | The 30 Hz capture request, 35 Hz output limit, manual exposure and calibration handling differed from `main_camera.launch`. Previously an image could receive an older calibration with a new stamp. | Request 40 Hz as in v0.24. Keep the existing 4:3 960×720 source and 1296:972 sensor mode for the calibrated field of view and 5 Hz web stream. Scale to 320×240, preserve capture stamps, match either callback order and scale K/P without adding a pixel offset. All four YAML files use the reference `plumb_bob` metadata and eight effective D coefficients. Actual mode, exposure, frequency, MJPEG and memory use need Pi verification. |
| `clover_peripherals/clover_peripherals/vl53l1x_node.py` | Valid readings below 5 cm were diverted to the autocalibration topic. Status 7 was excluded. | Use mode 3, 100 ms budget, 104 ms initial intermeasurement period, 100 Hz readiness polling, 0.4 MCPS and 0–4 m. Restore the launch allowlist 0, 6, 7, 11. Send valid close readings on the flight topic too. Status 3 remains ground-only below 5 cm. Never invent or replay a range. Invalid samples can still mean silence. **Status 7 is a wrap-target failure** and can cause outliers. The driver logs it and reports rejected samples. Strict reference acceptance cannot guarantee low variance. |
| `clover_bringup/launch/clover.launch.py`, `config/clover.yaml` | Detector was off even with the master flag on. Vision-frame defaults, force-init alias handling, flow suppression and fallback GCS settings differed. | Preserve the master switch off by default. Launch detection when enabled, use the detected frame for map VPE, the physical map frame for marker geometry, and the original TCP default. Preserve USB auto-detection and the Pi UART fallback at 921600. Keep non-flight settings. |
| `clover_bringup/config/mavros_px4.yaml`, `config/mavros_plugins.yaml` | Extra rangefinder plugin, custom 100-sample convergence window and implicit global positioning settings. | Restore the active v0.24 list, adapt `vision_pose_estimate` to `vision_pose`, use the 500-sample default and explicit global frame settings. See the transport audit below. |
| `clover_peripherals/clover_peripherals/selfcheck.py` | Limited checks could miss outgoing flow gaps, unmatched board poses, bad TF and estimator source mismatches. | Check outgoing stamps, quality and finite gyro, range stamps/rate/spread, source-matched board and VPE, pose/yaw differences, stamped TF, IMU, level, stationary velocity and the selected estimator’s cached parameters. A zero initialization pose cannot count as a measured board. The original LPE selfcheck tested bit 1 twice. The gyro check now uses [PX4 bit 6](https://github.com/PX4/PX4-Autopilot/blob/v1.13.3/src/modules/local_position_estimator/BlockLocalPositionEstimator.hpp). |

## Transport audit

The snapshot supplies `clover/launch/mavros.launch` and `mavros_config.yaml`. The ROS 1 MAVROS binary and external sensor driver are outside the snapshot. [MAVROS 1.20.1](https://github.com/mavlink/mavros/tree/1.20.1) serves as a Noetic comparison point. Neither vehicle’s installed MAVROS version is known. The ROS 2 checks used [MAVROS 2.16.0](https://github.com/mavlink/mavros/tree/2.16.0) and [2.18.0](https://github.com/mavlink/mavros/tree/2.18.0) sources. The installed version still needs the loopback check.

* For undistorted angular pixel shifts `(a,b)`, Clover forms optical `(b,−a,0)`. The down/backward mount gives body FLU `(a,−b,0)`. [px4flow](https://github.com/mavlink/mavros/blob/2.18.0/mavros_extras/src/plugins/px4flow.cpp) converts FLU to FRD once, yielding `(a,b)` on the wire and `(gx,−gy,−gz)` for the body gyro. [PX4 1.13.3](https://github.com/PX4/PX4-Autopilot/blob/v1.13.3/src/modules/mavlink/mavlink_receiver.cpp#L744-L795) applies the configured flow rotation to both. Rotation 0 is identity. [LPE](https://github.com/PX4/PX4-Autopilot/blob/v1.13.3/src/modules/local_position_estimator/sensors/flow.cpp) uses the compensated Y and negative X components with height and integration time. [EKF2](https://github.com/PX4/PX4-Autopilot/blob/v1.13.3/src/modules/ekf2/EKF2.cpp) converts signs internally. No estimator-specific sign reversal belongs in Clover.
* Measure the outgoing `/mavros/px4flow/raw/send` stream. PX4’s [separate return stream](https://github.com/PX4/PX4-Autopilot/blob/v1.13.3/src/modules/mavlink/streams/OPTICAL_FLOW_RAD.hpp) can report 33,307 µs samples at 10 Hz. Substituting 100,000 µs would misrepresent a 33 ms pair. Distance −1, distance age 0 and populated gyro fields agree with Clover. Flow pauses while the latest stamped PoseStamped is less than 100 ms old. This includes startup zeros. Repeated flow timeout with active vision is therefore possible by design.
* [Vision pose](https://github.com/mavlink/mavros/blob/2.18.0/mavros_extras/src/plugins/vision_pose_estimate.cpp) uses the literal key `tf/listen` set false. The plugin handles ENU→NED position, body basis and attitude. [Local position](https://github.com/mavlink/mavros/blob/2.18.0/mavros/src/plugins/local_position.cpp) owns `map → base_link` and converts local NED to ENU. [IMU](https://github.com/mavlink/mavros/blob/2.18.0/mavros/src/plugins/imu.cpp) supplies the ROS body attitude and rates. Global TF is disabled. Neither `std nan nan` nor the yaw warning establishes an extrinsic error. Compare the actual aligned poses, yaw, covariance availability and estimator logs.
* [Distance sensor](https://github.com/mavlink/mavros/blob/2.18.0/mavros_extras/src/plugins/distance_sensor.cpp) takes a YAML string. ID 1 subscribes to `/rangefinder/range`, PITCH_270, covariance 1 cm². The plugin converts metres to centimetres. Its outgoing FOV ratios default to zero. ID 0 publishes the distinct FCU range, FOV 0.5 rad. The 6.8° PX4Flow ranger setting is independent. See the [upstream VL53L1X driver](https://github.com/okalachev/vl53l1x_ros/blob/master/vl53l1x/src/vl53l1x.cpp), [statuses](https://github.com/okalachev/vl53l1x_ros/blob/master/vl53l1x/msg/MeasurementData.msg) and [LPE lidar initialization](https://github.com/PX4/PX4-Autopilot/blob/v1.13.3/src/modules/local_position_estimator/sensors/lidar.cpp). LPE computes initialization spread from readings. A covariance setting cannot remove a real 152 cm spread.
* [Position](https://github.com/mavlink/mavros/blob/2.18.0/mavros/src/plugins/setpoint_position.cpp), [velocity](https://github.com/mavlink/mavros/blob/2.18.0/mavros/src/plugins/setpoint_velocity.cpp), [attitude](https://github.com/mavlink/mavros/blob/2.18.0/mavros/src/plugins/setpoint_attitude.cpp) and [raw setpoints](https://github.com/mavlink/mavros/blob/2.18.0/mavros/src/plugins/setpoint_raw.cpp) handle the MAVLink world and body conversions. Local vectors use ROS ENU, yaw maps to π/2 − yaw, yaw rate changes sign and body rates use FLU→FRD. Thrust scaling is 1. Camera and sensor topics use best effort. Reliable publishers match the MAVROS flow and vision command subscribers.
* [Time synchronization](https://github.com/mavlink/mavros/blob/2.18.0/mavros/src/plugins/sys_time.cpp) retains TIMESYNC 10 Hz, SYSTEM_TIME 1 Hz and the 10 ms RTT limit. The stale ROS 1 averaging key has no direct Jazzy equivalent. [System status](https://github.com/mavlink/mavros/blob/2.18.0/mavros/src/plugins/sys_status.cpp) can request version information using command 512. [Command handling](https://github.com/mavlink/mavros/blob/2.18.0/mavros/src/plugins/command.cpp) need not have an outstanding request for every broadcast ACK. No evidence ties the observed result 4 or 1960 ms RTT to a specific YAML error. Both remain open.

### Reading the fault messages

* [LPE flow](https://github.com/PX4/PX4-Autopilot/blob/v1.13.3/src/modules/local_position_estimator/sensors/flow.cpp#L34-L107) checks estimated height and quality before accepting a measurement. A stream can continue on ROS while LPE stops accepting samples near the floor. When gyro compensation is active, verify finite gyro values on the outgoing stream.
* [LPE vision](https://github.com/PX4/PX4-Autopilot/blob/v1.13.3/src/modules/local_position_estimator/sensors/vision.cpp#L22-L104) prints standard deviations of its initialization samples. A `std nan` in that line does not identify a bad MAVLink covariance field. The position and flow beta tests compare residuals against estimated uncertainty. Compare stamped measurements, local estimates and estimator innovations at the same time before attributing the faults to an axis or offset.
* [LPE lidar](https://github.com/PX4/PX4-Autopilot/blob/v1.13.3/src/modules/local_position_estimator/sensors/lidar.cpp#L30-L49) checks a 1 cm margin inside the advertised limits. A Pi sample on the ROS topic may still be outside that interval after centimetre conversion.

## Intentional adaptations

* ROS 2 components, message filters, callback groups, QoS, parameter callbacks and retained TF/map publishers replace ROS 1 nodelets, dynamic reconfigure and latched topics. The camera splitter, 5 Hz web images and registered interfaces remain. The full-field stream is 960×720 as in this checkout, despite the generic 1280×720 goal in AGENTS.md.
* Standalone detection can run without waiting for an absent map. With map support active, it waits for map metadata when `use_map_markers` is true. Keep the dashboard's BGR8 map. For the [OpenCV 4.6 short-contour assertion](https://github.com/opencv/opencv_contrib/blob/4.6.0/modules/aruco/src/aruco.cpp#L748-L750), retry that image without refinement. The original workaround was per contour.
* Preserve CloverOS's fresh connected/disarmed heartbeat requirement for synthetic zeros. It does not gate measured estimates. Retain optional covariance output for compatibility. Only untransformed direct input can pass through its supplied covariance. There is no invented fixed estimate of uncertainty.
* Retain existing offboard takeover, stale-heartbeat and disarm handling, including monotonic receipt timing, plus NavTarget reporting. Preserve asynchronous I²C reads, stale-sample rejection, bounds checks and the auxiliary near-ground channel. No new flight filter or PX4 tuning is applied.

## Disarmed bench checks

Use a propeller-free aircraft with the normal Clover service already running. Keep it disarmed throughout. Repeat the checks with each FCU separately. Start level and motionless over a well-lit textured surface at a measured height, with a working range return. Do not start a second MAVROS instance.

```bash
source /opt/ros/jazzy/setup.bash
source /home/clover/clover_ws/install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://$(ros2 pkg prefix --share clover_bringup)/config/cyclonedds.xml"
ros2 topic echo --once --qos-reliability best_effort /mavros/state
ros2 param get /mavros/param SYS_MC_EST_GROUP
ros2 topic echo --once --qos-reliability best_effort /mavros/timesync_status
timeout 6s ros2 run tf2_ros tf2_echo base_link main_camera_optical
timeout 6s ros2 run tf2_ros tf2_echo base_link rangefinder
```

Expect `connected: true`, `armed: false`, estimator group 1 (LPE) or 2 (EKF2) after the MAVROS parameter cache fills, and consistently low RTT. Check camera XYZ (0.05, 0, −0.07) m and RPY (π, 0, −π/2). Rangefinder XYZ is (0, 0, −0.05) m with pitch π/2. Equivalent Euler representations are possible. A timeout ends a continuous command normally for this checklist.

### Flow and range

Use the default flow-only profile. Wait for a valid local pose and for force-init zeros to stop. If vision is enabled, use a separate flow-only run. A recent vision pose suppresses flow by design.

```bash
ros2 run clover_peripherals selfcheck --require-flow --timeout 30
timeout 8s ros2 topic hz /main_camera/image_raw
timeout 8s ros2 topic hz /mavros/px4flow/raw/send
ros2 topic echo --once --qos-reliability best_effort /mavros/px4flow/raw/send
timeout 8s ros2 topic hz /rangefinder/range
ros2 topic echo --once --qos-reliability best_effort /rangefinder/range
ros2 topic echo --once --qos-reliability best_effort /mavros/local_position/pose
```

Expect fresh camera and outgoing flow samples at similar rates on a steady feed, about 25,000 µs per 40 Hz pair or 33,333 µs per 30 Hz pair. Selfcheck compares actual consecutive stamps. Require finite flow and gyro, usable quality, and no repeated gaps. Check that range tracks a ruler at several heights, normally around 9–10 Hz with valid returns. Repeat near the floor. An excluded reading should have a diagnostic. Check for sudden metre-scale changes or status 7 warnings. Do not infer sensor health from an average rate alone.

### Board vision and local position

Use the map profile with `features.aruco`, `aruco_detect`, `aruco_map` and `aruco_vpe` enabled, a matching physical map in view, and the same camera mounting. The default profile does not produce measured board VPE. Run selfcheck while still, then inspect the streams while moving slowly by hand.

```bash
ros2 run clover_peripherals selfcheck --require-vision --timeout 30
ros2 topic echo --once --qos-reliability best_effort /aruco_map/pose
ros2 topic echo --once --qos-reliability best_effort /mavros/vision_pose/pose
timeout 6s ros2 run tf2_ros tf2_echo map aruco_map
timeout 6s ros2 run tf2_ros tf2_echo aruco_map_detected base_link
timeout 8s ros2 topic echo --qos-reliability best_effort /mavros/local_position/pose
journalctl -u clover.service --since "5 minutes ago" --no-pager | grep -Ei 'EVENT (2186304|3227715|10503063)|battery|offset reset|fault|timeout|yaw estimate|time.?sync|RTT|command 512|wrap-target|excluded from flight range'
```

Expect fresh pairs with matching acquisition stamps, finite `map` poses, no unexplained resets while tracking continuously and a stable offset. Independently issued echo commands can sample different frames. Selfcheck matches stamps and compares local and vision position and yaw (0.5 m horizontal and vertical, 8°). A zero bootstrap pose on its own fails that check. At rest the reference level and velocity limits are 2°, 0.1 m/s and 0.1 rad/s. Lift briefly while keeping the board visible. Both ENU poses should rise and range should increase. Verify lateral displacement and heading follow the same direction in both poses. Stop and investigate drift, repeated faults, resets, missing or nonfinite data, large RTT or preflight errors. Do not proceed to flight based on these checks alone.

## Verification on this checkout

| Check | Result and coverage |
|---|---|
| Static checks | Python compilation, changed YAML and package manifests, modified-file list and Git whitespace checks passed. |
| ARM64 build | Cross-compiled and linked the five production C++ targets against Ubuntu 24.04 ARM64, Jazzy headers and OpenCV 4.6 using Clang and LLD. Generated Clover interfaces locally. This bypasses colcon and package installation. |
| C++ tests | 11 GoogleTests passed under QEMU ARM64 Linux, including the reference board pose, camera cadence, flow and VPE math. |
| Python tests | 119 host tests passed, including 10 launch/Wi-Fi tests. All nine ROS-dependent dashboard tests skipped on the host passed separately in the guest. All 42 ARM64 peripheral tests passed, including the estimator, battery-event and VL53L1X cases. Some diagnostic tests ran on both platforms. |
| Component tests | Tested the actual C++ targets with Jazzy, Cyclone DDS, simulated messages and no external network. The guest used direct component loading, a pre-rendered ArUco test image and a host-computed OpenCV expected shift. The ArUco, camera splitter, flow, VPE anchor and offboard service assertions passed. No arming service or FCU was used. |
| MAVROS 2.16.0 ARM64 | The real Jazzy MAVROS executable loaded both shipped YAML files and the GeographicLib EGM96 geoid in the isolated guest. Runtime parameter queries passed. UDP loopback captured messages 106 (flow, gyro, timing and distance), 84 (position, velocity and yaw), 82 (body rates and thrust), 132 (5 cm, laser, ID 1, orientation 25, covariance 1) and 102 (ENU X 0.5 m → NED Y 0.5 m, yaw π/2). Each matched the expected fields. No live FCU time synchronization or estimator fusion was exercised. |
| Remaining verification | Windows colcon stopped on `clover_msgs` because `VisualStudioVersion` was unset. The test invocation had no installed workspace. The minimal ARM64 guest ran cross-linked binaries directly. A complete Jazzy colcon build, the packaged launch/graph runs and two hardware benches are still required. CI was not run. |

## Reproducing the remaining build and graph checks

Run in a separate Ubuntu 24.04 Jazzy environment with the CI dependencies, the workspace Cyclone DDS backport and GeographicLib datasets installed. Use a disconnected test environment with no FCU, Clover service or other vehicle graph. The graph tests publish synthetic state and setpoints. The MAVROS branch uses loopback only.

```bash
cd ws
source /opt/ros/jazzy/setup.bash
colcon build --event-handlers console_direct+
source install/setup.bash
colcon test --return-code-on-test-failure --event-handlers console_direct+
colcon test-result --verbose
python3 -m unittest discover -s src/clover_bringup/tests
python3 src/clover_bringup/tests/check_graph.py
python3 src/clover_bringup/tests/check_graph.py --pose-cov
python3 src/clover_bringup/tests/check_graph.py --mavros
```

## Files changed

```text
FLIGHT_AUDIT.md
ws/src/aruco_pose/CMakeLists.txt
ws/src/aruco_pose/package.xml
ws/src/aruco_pose/src/aruco_components.cpp
ws/src/aruco_pose/src/detector_parameters.hpp
ws/src/aruco_pose/src/pose.hpp
ws/src/aruco_pose/test/test_components.py
ws/src/aruco_pose/test/test_pose.cpp
ws/src/clover_bringup/camera_info/fisheye_cam_1280x960.yaml
ws/src/clover_bringup/camera_info/fisheye_cam_640x480.yaml
ws/src/clover_bringup/camera_info/fisheye_cam_800x600.yaml
ws/src/clover_bringup/camera_info/fisheye_cam_960x720.yaml
ws/src/clover_bringup/config/clover.yaml
ws/src/clover_bringup/config/mavros_plugins.yaml
ws/src/clover_bringup/config/mavros_px4.yaml
ws/src/clover_bringup/launch/clover.launch.py
ws/src/clover_bringup/tests/check_graph.py
ws/src/clover_bringup/tests/test_launch.py
ws/src/clover_core/CMakeLists.txt
ws/src/clover_core/package.xml
ws/src/clover_core/src/camera_splitter_node.cpp
ws/src/clover_core/src/camera_timing.hpp
ws/src/clover_core/src/optical_flow.hpp
ws/src/clover_core/src/optical_flow_node.cpp
ws/src/clover_core/src/simple_offboard_node.cpp
ws/src/clover_core/src/vision_pose.hpp
ws/src/clover_core/src/vpe_publisher_node.cpp
ws/src/clover_core/test/test_vision.cpp
ws/src/clover_peripherals/clover_peripherals/flight_checks.py
ws/src/clover_peripherals/clover_peripherals/selfcheck.py
ws/src/clover_peripherals/clover_peripherals/vl53l1x_node.py
ws/src/clover_peripherals/package.xml
ws/src/clover_peripherals/tests/test_flight_checks.py
ws/src/clover_peripherals/tests/test_peripherals.py
```
