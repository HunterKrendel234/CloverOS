from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction, RegisterEventHandler, SetEnvironmentVariable
from launch.event_handlers import OnShutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode


GCS_BRIDGE_URLS = {
    "udp-pb": "udp-pb://0.0.0.0:14555@:14550",
    "udp-b": "udp-b://0.0.0.0:14555@:14550",
    "udp": "udp://0.0.0.0:14550@",
    "tcp": "tcp-l://0.0.0.0:5760",
}


def _resolve_gcs_url(config: dict) -> str:
    value = config.get("gcs_url", config.get("gcs_bridge", "udp-pb"))
    if value is False or value is None:
        return ""
    if isinstance(value, str):
        value = value.strip()
        if not value or value.lower() == "false":
            return ""
        if value.lower() in GCS_BRIDGE_URLS:
            return GCS_BRIDGE_URLS[value.lower()]
        if "://" in value:
            return value
    raise ValueError(f"Unknown MAVROS GCS bridge: {value!r}")


def _resolve_map_path(map_name: str, bringup_share: Path) -> str:
    candidate = Path(map_name).expanduser()
    if candidate.is_absolute():
        return str(candidate)
    return str(bringup_share / "maps" / map_name)


def _resolve_camera_info_url(camera_cfg: dict, bringup_share: Path) -> str:
    explicit_url = str(camera_cfg.get("camera_info_url") or "").strip()
    if explicit_url:
        return explicit_url
    default_info_file = {
        (1280, 960): "fisheye_cam_1280x960.yaml",
        (800, 600): "fisheye_cam_800x600.yaml",
        (640, 480): "fisheye_cam_640x480.yaml",
    }.get(
        (camera_cfg.get("width"), camera_cfg.get("height")),
        "fisheye_cam_960x720.yaml",
    )
    info_file = str(camera_cfg.get("camera_info_file") or default_info_file).strip()
    if not info_file:
        return ""
    if "://" in info_file:
        return info_file
    candidate = Path(info_file).expanduser()
    if not candidate.is_absolute():
        candidate = bringup_share / "camera_info" / info_file
    return candidate.resolve().as_uri()


def _resolve_fcu_url(config: dict) -> str:
    url = config.get("fcu_url")
    if url and url.strip().lower() not in ("", "auto"):
        return url

    mode = str(config.get("fcu_conn", "auto")).strip().lower()
    if mode not in ("auto", "usb", "uart"):
        raise ValueError(f"Unknown mavros.fcu_conn: {mode!r}")

    device = "/dev/ttyAMA0"
    if mode in ("auto", "usb"):
        usb_device = next(
            (path for path in ("/dev/ttyACM0", "/dev/ttyUSB0") if Path(path).exists()),
            None,
        )
        if usb_device or mode == "usb":
            device = usb_device or "/dev/ttyACM0"
    return f"serial://{device}:{int(config.get('fcu_baud', 921600))}"


def _mavros_config_for_range_topic(path: Path, range_topic: str, actions: list) -> Path:
    if range_topic == "/rangefinder/range":
        return path
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    parameters = config["/**/distance_sensor"]["ros__parameters"]
    sensors = yaml.safe_load(parameters["config"])
    if range_topic in sensors:
        raise ValueError(f"Rangefinder input conflicts with MAVROS output: {range_topic}")
    sensors[range_topic] = sensors.pop("/rangefinder/range")
    parameters["config"] = yaml.safe_dump(sensors)
    with NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".yaml", delete=False) as stream:
        yaml.safe_dump(config, stream)
        generated = Path(stream.name)

    def cleanup(_context):
        generated.unlink(missing_ok=True)

    actions.append(RegisterEventHandler(OnShutdown(on_shutdown=[OpaqueFunction(function=cleanup)])))
    return generated


def _launch_camera(context, *args, **kwargs):
    del args, kwargs
    config_path = Path(LaunchConfiguration("config_file").perform(context))
    with config_path.open("r", encoding="utf-8") as config_stream:
        config = yaml.safe_load(config_stream) or {}

    features = config.get("features", {}) or {}
    aruco_common = config.get("aruco", {}) or {}
    actions = []
    components = []

    camera_enabled = bool(features.get("camera", True))
    aruco_enabled = bool(features.get("aruco", False))
    aruco_detect_enabled = aruco_enabled and bool(features.get("aruco_detect", True))
    aruco_map_enabled = aruco_enabled and bool(features.get("aruco_map", False))
    # Prefer aruco_vpe and keep vpe_publisher as a fallback for older configs.
    vpe_enabled = (
        camera_enabled
        and aruco_enabled
        and aruco_map_enabled
        and bool(features.get("aruco_vpe", features.get("vpe_publisher", False)))
    )
    vpe = dict(config.get("vpe_publisher", {}) or {})
    force_init = bool(vpe.get("force_init", vpe.get("publish_zero", False)))
    vpe["force_init"] = force_init
    optical_flow_enabled = bool(features.get("optical_flow", True))

    led_nodes = []
    if features.get("leds", False):
        led_nodes.append(Node(
            package="clover_peripherals",
            executable="led_node",
            name="led_node",
            output="screen",
            parameters=[config.get("led", {})],
        ))
    led_mode = LaunchConfiguration("led_mode").perform(context)
    if led_mode == "only":
        return led_nodes
    if led_mode == "inline":
        actions.extend(led_nodes)

    range_topic = (config.get("rangefinder") or {}).get("topic", "/rangefinder/range")
    if features.get("mavros", True):
        mavros_config = config.get("mavros", {}) or {}
        config_dir = Path(get_package_share_directory("clover_bringup")) / "config"
        config_file = _mavros_config_for_range_topic(config_dir / "mavros_px4.yaml", range_topic, actions)
        actions.append(Node(
            package="mavros",
            executable="mavros_node",
            namespace="/mavros",
            # 2.16 uses the UAS node's full name as the plugin namespace.
            # Keep that node at /mavros while 2.17+ uses the process namespace.
            ros_arguments=["-r", "mavros:__ns:=/"],
            output="screen",
            respawn=True,
            parameters=[
                {
                    "fcu_url": _resolve_fcu_url(mavros_config),
                    "gcs_url": _resolve_gcs_url(mavros_config),
                    "tgt_system": int(mavros_config.get("tgt_system", 1)),
                    "tgt_component": int(mavros_config.get("tgt_component", 1)),
                    "fcu_protocol": "v2.0",
                },
                str(config_dir / "mavros_plugins.yaml"),
                str(config_file),
            ],
        ))

    if features.get("web", True):
        actions.append(Node(
            package="web_video_server",
            executable="web_video_server",
            output="screen",
            parameters=[{"address": "127.0.0.1", "default_qos_profile": "sensor_data"}],
        ))

    if camera_enabled:
        camera_tf = config.get("camera_tf", {}) or {}
        camera_ros_params = dict(config.get("camera_ros", {}) or {})
        camera_frame = camera_ros_params.setdefault(
            "frame_id", camera_tf.get("child_frame", "main_camera_optical")
        )
        actions.append(
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="main_camera_frame",
                arguments=[
                    "--x", str(camera_tf.get("x", 0.05)),
                    "--y", str(camera_tf.get("y", 0.0)),
                    "--z", str(camera_tf.get("z", -0.07)),
                    "--roll", str(camera_tf.get("roll", 3.1415926)),
                    "--pitch", str(camera_tf.get("pitch", 0.0)),
                    "--yaw", str(camera_tf.get("yaw", -1.5707963)),
                    "--frame-id", camera_tf.get("parent_frame", "base_link"),
                    "--child-frame-id", camera_frame,
                ],
                output="screen",
            )
        )
        bringup_share = Path(get_package_share_directory("clover_bringup"))
        camera_ros_params.setdefault("width", 960)
        camera_ros_params.setdefault("height", 720)
        camera_ros_params.setdefault("format", "YUYV")
        camera_ros_params.setdefault("FrameDurationLimits", [33333, 33333])
        camera_ros_params.setdefault("use_node_time", False)
        camera_info_url = _resolve_camera_info_url(camera_ros_params, bringup_share)
        camera_ros_params.pop("camera_info_file", None)
        if camera_info_url:
            camera_ros_params["camera_info_url"] = camera_info_url
        components.extend(
            [
                ComposableNode(
                    package="camera_ros",
                    plugin="camera::CameraNode",
                    name="camera",
                    namespace="main_camera",
                    parameters=[camera_ros_params],
                    remappings=[
                        ("/main_camera/camera/image_raw", "/main_camera/image_raw_original"),
                        ("/main_camera/camera/camera_info", "/main_camera/camera_info_original"),
                    ],
                    extra_arguments=[{"use_intra_process_comms": True}],
                ),
                ComposableNode(
                    package="clover_core",
                    plugin="clover_core::CameraSplitterNode",
                    name="camera_splitter_node",
                    parameters=[config.get("camera_splitter", {})],
                    extra_arguments=[{"use_intra_process_comms": True}],
                ),
            ]
        )

        placement = str(aruco_common.get("placement", "floor")).strip().lower()
        ceiling_flip = placement == "ceiling"

        if aruco_map_enabled:
            bringup_share = Path(get_package_share_directory("clover_bringup"))
            aruco_map = dict(config.get("aruco_map", {}) or {})
            map_name = str(
                aruco_common.get("map")
                or aruco_map.get("map")
                or aruco_map.get("map_file")
                or "map.txt"
            )
            aruco_map["map"] = _resolve_map_path(map_name, bringup_share)
            aruco_map.pop("map_file", None)
            if "dictionary" in aruco_common:
                aruco_map["dictionary"] = int(aruco_common["dictionary"])
            if "known_vertical" in aruco_common:
                aruco_map["known_vertical"] = str(aruco_common["known_vertical"])
            if ceiling_flip:
                aruco_map["flip_vertical"] = True
            known_vertical_vpe = aruco_map.pop(
                "known_vertical_vpe", aruco_map.get("known_vertical", "map")
            )
            if vpe_enabled:
                aruco_map["frame_id"] = "aruco_map_detected"
                aruco_map["known_vertical"] = str(known_vertical_vpe or "")
            else:
                aruco_map.setdefault("frame_id", "aruco_map")
            if placement == "unknown":
                aruco_map["known_vertical"] = ""
            components.append(
                ComposableNode(
                    package="aruco_pose",
                    plugin="aruco_pose::ArucoMapNode",
                    name="aruco_map",
                    parameters=[aruco_map],
                    extra_arguments=[{"use_intra_process_comms": True}],
                )
            )

        if aruco_detect_enabled:
            aruco_detect = dict(config.get("aruco_detect", {}) or {})
            if "dictionary" in aruco_common:
                aruco_detect["dictionary"] = int(aruco_common["dictionary"])
            if "length" in aruco_common:
                aruco_detect["length"] = float(aruco_common["length"])
            if "known_vertical" in aruco_common:
                aruco_detect["known_vertical"] = str(aruco_common["known_vertical"])
            if placement == "unknown":
                aruco_detect["known_vertical"] = ""
            if ceiling_flip:
                aruco_detect["flip_vertical"] = True
            aruco_detect.setdefault("cornerRefinementMethod", 1)
            aruco_detect.setdefault("minMarkerPerimeterRate", 0.075)
            aruco_detect.setdefault("transform_timeout", 0.1)
            aruco_detect["use_map_markers"] = aruco_map_enabled and aruco_detect.get("use_map_markers", True)
            components.append(
                ComposableNode(
                    package="aruco_pose",
                    plugin="aruco_pose::ArucoDetectNode",
                    name="aruco_detect",
                    parameters=[aruco_detect],
                    extra_arguments=[{"use_intra_process_comms": True}],
                )
            )

        if optical_flow_enabled:
            optical_flow = dict(config.get("optical_flow", {}) or {})
            optical_flow.setdefault("disable_on_vpe", True)
            optical_flow.setdefault("calc_flow_gyro", True)
            optical_flow.setdefault("roi_rad", 0.8)
            components.append(
                ComposableNode(
                    package="clover_core",
                    plugin="clover_core::OpticalFlowNode",
                    name="optical_flow",
                    parameters=[optical_flow],
                    extra_arguments=[{"use_intra_process_comms": True}],
                )
            )

    if features.get("rangefinder", False):
        rangefinder_tf = config.get("rangefinder_tf", {}) or {}
        actions.append(
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="rangefinder_frame",
                arguments=[
                    "--x", str(rangefinder_tf.get("x", 0.0)),
                    "--y", str(rangefinder_tf.get("y", 0.0)),
                    "--z", str(rangefinder_tf.get("z", -0.05)),
                    "--roll", str(rangefinder_tf.get("roll", 0.0)),
                    "--pitch", str(rangefinder_tf.get("pitch", 1.5707963268)),
                    "--yaw", str(rangefinder_tf.get("yaw", 0.0)),
                    "--frame-id", rangefinder_tf.get("parent_frame", "base_link"),
                    "--child-frame-id", rangefinder_tf.get("child_frame", "rangefinder"),
                ],
                output="screen",
            )
        )
        actions.append(
            Node(
                package="clover_peripherals",
                executable="vl53l1x_node",
                name="vl53l1x_node",
                output="screen",
                parameters=[config.get("rangefinder", {})],
            )
        )

    if vpe_enabled or force_init:
        vpe_remappings = [
            ("/vpe_publisher/vpe", "/mavros/vision_pose/pose"),
            ("/vpe_publisher/vpe_cov", "/mavros/vision_pose/pose_cov"),
        ]
        if vpe_enabled:
            vpe_remappings.append(("/vpe_publisher/pose_cov", "/aruco_map/pose"))
            vpe["frame_id"] = "aruco_map_detected"
        else:
            vpe["frame_id"] = ""
        vpe.setdefault("offset_frame_id", "aruco_map")
        components.append(
            ComposableNode(
                package="clover_core",
                plugin="clover_core::VpePublisherNode",
                name="vpe_publisher",
                parameters=[vpe],
                remappings=vpe_remappings,
                extra_arguments=[{"use_intra_process_comms": True}],
            )
        )

    if components:
        actions.append(
            ComposableNodeContainer(
                name="clover_camera_container",
                namespace="",
                package="rclcpp_components",
                executable="component_container_mt",
                composable_node_descriptions=components,
                output="screen",
            )
        )
    elif not camera_enabled:
        actions.append(LogInfo(msg=f"Camera pipeline disabled by {config_path}"))

    offboard = dict(config.get("simple_offboard") or {})
    offboard.setdefault("range_topic", range_topic)
    actions.append(
        Node(
            package="clover_core",
            executable="simple_offboard",
            name="simple_offboard",
            output="screen",
            parameters=[offboard],
        )
    )
    return actions


def generate_launch_description():
    package_share = Path(get_package_share_directory("clover_bringup"))
    default_config = str(package_share / "config" / "clover.yaml")
    cyclone_config = (package_share / "config" / "cyclonedds.xml").as_uri()
    return LaunchDescription(
        [
            SetEnvironmentVariable(name="RMW_IMPLEMENTATION", value="rmw_cyclonedds_cpp"),
            SetEnvironmentVariable(name="CYCLONEDDS_URI", value=cyclone_config),
            DeclareLaunchArgument("led_mode", default_value="inline", choices=["inline", "external", "only"]),
            DeclareLaunchArgument(
                "config_file",
                default_value=default_config,
                description="Path to the shared CloverOS feature and camera configuration.",
            ),
            OpaqueFunction(function=_launch_camera),
        ]
    )
