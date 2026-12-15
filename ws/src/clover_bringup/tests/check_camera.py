"""Loopback-only CSI substitute for the installed splitter, detector and map."""

from contextlib import ExitStack
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
import cv2
from clover_msgs.msg import MarkerArray
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, TransformStamped
from mavros_msgs.msg import OpticalFlowRad, State
import numpy as np
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, Imu
from tf2_msgs.msg import TFMessage
from tf2_ros import StaticTransformBroadcaster
import yaml

from check_graph import component_container, spin_for, spin_until


def load_pipeline(node, cleanup, share):
    load = component_container(node, cleanup, "test_camera")
    configs = yaml.safe_load((share / "config/clover.yaml").read_text())
    board = configs["aruco_map"]
    board["map"] = str(share / "maps" / board.pop("map_file"))
    board["frame_id"] = "aruco_map_detected"
    for package, plugin, params in (
        ("clover_core", "CameraSplitterNode", configs["camera_splitter"]),
        ("aruco_pose", "ArucoMapNode", board),
        ("aruco_pose", "ArucoDetectNode", configs["aruco_detect"]),
        ("clover_core", "OpticalFlowNode", configs["optical_flow"]),
    ):
        load(package, plugin, dict(params, use_sim_time=True), intra_process=True)
    vpe = dict(configs["vpe_publisher"], frame_id=board["frame_id"], use_sim_time=True)
    load("clover_core", "VpePublisherNode", vpe, intra_process=True, remaps=[
        "/vpe_publisher/pose_cov:=/aruco_map/pose", "/vpe_publisher/vpe:=/mavros/vision_pose/pose"])


def check_camera(node, share):
    sensor = qos_profile_sensor_data
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    images = node.create_publisher(Image, "/main_camera/image_raw_original", sensor)
    calibration = node.create_publisher(CameraInfo, "/main_camera/camera_info_original", sensor)
    clock = node.create_publisher(Clock, "/clock", sensor)
    state = node.create_publisher(State, "/mavros/state", 1)
    position = node.create_publisher(PoseStamped, "/mavros/local_position/pose", sensor)
    imu = node.create_publisher(Imu, "/mavros/imu/data", sensor)
    estimates, flow = [], []
    node.create_subscription(PoseStamped, "/mavros/vision_pose/pose", estimates.append, 1)
    node.create_subscription(OpticalFlowRad, "/mavros/px4flow/raw/send", flow.append, 1)
    fast, infos, boards, detected, debug, static, dynamic = [], [], [], [], [], [], []
    node.create_subscription(Image, "/main_camera/image_raw", fast.append, sensor)
    node.create_subscription(CameraInfo, "/main_camera/camera_info", infos.append, sensor)
    node.create_subscription(MarkerArray, "/aruco_detect/markers", detected.append, sensor)
    node.create_subscription(Image, "/aruco_detect/debug", debug.append, sensor)
    node.create_subscription(PoseWithCovarianceStamped, "/aruco_map/pose", boards.append, sensor)
    node.create_subscription(TFMessage, "/tf_static", lambda msg: static.extend(msg.transforms), latched)
    node.create_subscription(TFMessage, "/tf", lambda msg: dynamic.extend(msg.transforms), 10)
    inputs = (images, calibration, clock, state, position, imu)
    spin_until(node, lambda: static and all(pub.get_subscription_count() for pub in inputs),
               "Camera inputs or retained map transforms missing")
    assert {t.child_frame_id for t in static if t.header.frame_id == "aruco_map"} == {
        "aruco_1", "aruco_2", "aruco_3", "aruco_4"}
    model = yaml.safe_load((share / "camera_info/fisheye_cam_960x720.yaml").read_text())
    info = CameraInfo(width=960, height=720, distortion_model=model["distortion_model"])
    info.header.frame_id = "main_camera_optical"
    info.k = model["camera_matrix"]["data"]
    info.d = model["distortion_coefficients"]["data"]
    info.p = model["projection_matrix"]["data"]
    extrinsic = TransformStamped()
    extrinsic.header.frame_id = "base_link"
    extrinsic.child_frame_id = info.header.frame_id
    extrinsic.transform.translation.x = 0.05
    extrinsic.transform.translation.z = -0.07
    extrinsic.transform.rotation.x = np.sqrt(0.5)
    extrinsic.transform.rotation.y = -np.sqrt(0.5)
    extrinsic.transform.rotation.w = 0.0
    broadcaster = StaticTransformBroadcaster(node)
    broadcaster.sendTransform(extrinsic)
    stamp = Time(seconds=10).to_msg()
    clock.publish(Clock(clock=stamp))
    calibration.publish(info)
    spin_for(node, 0.1)
    heartbeat = State(connected=True, armed=True, mode="OFFBOARD")
    heartbeat.header.stamp = stamp
    state.publish(heartbeat)
    spin_for(node, 0.1)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)

    def frame(markers):
        pixels = np.full((720, 960), 255, np.uint8)
        for marker_id, x in markers:
            pixels[279:441, x-81:x+81] = cv2.aruco.drawMarker(dictionary, marker_id, 162)
        image = Image(width=960, height=720, encoding="mono8", step=960, data=pixels.tobytes())
        image.header.frame_id = info.header.frame_id
        # Replay capture times independently of CPU/emulator throughput.
        image.header.stamp = Time(seconds=10, nanoseconds=(len(fast) + 1) * 33_333_000).to_msg()
        clock.publish(Clock(clock=image.header.stamp))
        spin_for(node, 0.05)
        local = PoseStamped()
        local.header.frame_id = "map"
        local.header.stamp = image.header.stamp
        local.pose.position.z = 1.07
        position.publish(local)
        sample = Imu()
        sample.header.frame_id = "base_link"
        sample.header.stamp = image.header.stamp
        imu.publish(sample)
        spin_for(node, 0.05)
        images.publish(image)
        spin_until(node, lambda: fast and infos and fast[-1].header == infos[-1].header == image.header,
                   "Fast frame and calibration did not retain the capture header")
        spin_until(node, lambda: detected and detected[-1].header == image.header, "Missing detection result")
        spin_for(node, 0.12)
        return detected[-1].markers

    visible = [(1, 480)]
    frame(visible)
    frame(visible)
    frame(visible)
    spin_until(node, lambda: estimates and flow, "Map VPE and flow were not active together")
    assert estimates[-1].header.stamp == flow[-1].header.stamp == fast[-1].header.stamp
    assert abs(estimates[-1].pose.position.z - 1.07) < 1e-5
    assert flow[-1].integration_time_us == 33333
    assert (fast[-1].width, fast[-1].height) == (320, 240)
    scale = np.array([[1/3, 0, -1/3], [0, 1/3, -1/3], [0, 0, 1]])
    for matrix, scaled in ((info.k, infos[-1].k), (info.p, infos[-1].p)):
        np.testing.assert_allclose(scale @ matrix.reshape(3, -1), scaled.reshape(3, -1))
    np.testing.assert_array_equal(info.d, infos[-1].d)
    spin_until(node, lambda: boards and debug, "Missing board pose or detector debug image")
    assert boards[-1].header == debug[-1].header == fast[-1].header
    assert abs(boards[-1].pose.pose.position.z - 1.0) < 0.05
    count, sent = len(boards), len(estimates)
    assert not frame([])
    assert len(boards) == count and len(estimates) == sent, "Blank image reused the previous board"
    hd, jpeg = [], []
    node.create_subscription(Image, "/main_camera/image_raw_throttled", hd.append, sensor)
    node.create_subscription(CompressedImage, "/main_camera/image_raw_throttled/compressed", jpeg.append, sensor)
    spin_for(node, 0.1)
    marker, = frame(visible)
    spin_until(node, lambda: hd and jpeg and len(boards) > count, "HD or reacquired pose missing")
    assert hd[-1].header == jpeg[-1].header == fast[-1].header == boards[-1].header
    assert estimates[-1].header.stamp == hd[-1].header.stamp
    assert (hd[-1].width, hd[-1].height) == (960, 720)
    assert cv2.imdecode(np.frombuffer(jpeg[-1].data, np.uint8), 0).shape == (720, 960)
    assert not any(t.child_frame_id == "aruco_1" for t in dynamic), "Duplicate static and moving TF"
    assert marker.id == 1 and abs(marker.length - 0.33) < 1e-6
    pair = frame([(17, 300), (17, 660)])
    assert [m.id for m in pair] == [17, 17]
    children = [t for t in dynamic if t.child_frame_id == "aruco_17"]
    # A camera switch must not produce metric poses using the previous camera's intrinsics.
    raw = node.create_publisher(Image, "/main_camera/image_raw", sensor)
    spin_until(node, raw.get_subscription_count, "Detector not listening")
    other = fast[-1]
    other.header.frame_id = "other_camera"
    other.header.stamp = Time(seconds=10, nanoseconds=(len(fast) + 1) * 33_333_000).to_msg()
    raw.publish(other)
    spin_for(node, 0.25)
    wrong = [t for t in dynamic if t.header.frame_id == "other_camera"]
    assert abs(marker.pose.position.z - 1.0) < 0.05 and len(children) == 1 and not wrong, (
        "Expected metric map marker, unique TF per child and no TF with mismatched calibration",
        marker.pose.position.z, len(children), len(wrong))


def main():
    rclpy.init()
    with ExitStack() as cleanup:
        cleanup.callback(rclpy.try_shutdown)
        node = rclpy.create_node("clover_camera_test")
        cleanup.callback(node.destroy_node)
        share = Path(get_package_share_directory("clover_bringup"))
        load_pipeline(node, cleanup, share)
        check_camera(node, share)


if __name__ == "__main__":
    main()
