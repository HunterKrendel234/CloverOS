"""Clover ArUco map parsing, image bounds math, and offline SVG preview rendering."""

from __future__ import annotations

from dataclasses import dataclass
import html
import math
from pathlib import Path
from typing import Any, Iterator

from .transforms import Quaternion, quaternion_normalize, quaternion_rotate, quaternion_to_euler


@dataclass(frozen=True)
class Marker:
    marker_id: int
    length: float
    x: float
    y: float
    z: float
    yaw: float
    pitch: float
    roll: float
    quaternion: Quaternion | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.marker_id,
            "length": self.length,
            "x": self.x,
            "y": self.y,
            "z": self.z,
            "yaw": self.yaw,
            "pitch": self.pitch,
            "roll": self.roll,
            "quaternion": self.quaternion,
            "position": {"x": self.x, "y": self.y, "z": self.z},
            "orientation": {"yaw": self.yaw, "pitch": self.pitch, "roll": self.roll},
        }


def parse_map_text(text: str) -> list[Marker]:
    """Parse Clover rows: id length x y [z [yaw [pitch [roll]]]]."""
    markers: list[Marker] = []
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        fields = line.split()
        if not (4 <= len(fields) <= 8):
            raise ValueError(f"line {line_number}: expected 4 to 8 fields, got {len(fields)}")
        try:
            marker_id = int(fields[0])
            parsed = [float(value) for value in fields[1:]]
        except ValueError as exc:
            raise ValueError(f"line {line_number}: invalid marker value") from exc
        while len(parsed) < 7:
            parsed.append(0.0)
        length, x, y, z, yaw, pitch, roll = parsed[:7]
        values = (length, x, y, z, yaw, pitch, roll)
        if not all(math.isfinite(value) for value in values) or length <= 0.0:
            raise ValueError(f"line {line_number}: marker values must be finite and length positive")
        markers.append(Marker(marker_id, *values))
    return markers


def load_map_file(path: Path) -> list[Marker]:
    return parse_map_text(path.read_text(encoding="utf-8"))


def markers_from_ros_msg(marker_array: Any) -> list[Marker]:
    """Convert a live clover_msgs/msg/MarkerArray into Marker dataclasses."""
    markers: list[Marker] = []
    for item in getattr(marker_array, "markers", []) or []:
        pos = item.pose.position
        ori = item.pose.orientation
        point = (float(pos.x), float(pos.y), float(pos.z))
        rotation = (float(ori.x), float(ori.y), float(ori.z), float(ori.w))
        length = float(item.length)
        if not (length > 0.0 and all(map(math.isfinite, (*point, length)))
                and 1e-12 <= math.hypot(*rotation) < math.inf):
            continue
        rotation = quaternion_normalize(rotation)
        roll, pitch, yaw = quaternion_to_euler(rotation)
        markers.append(
            Marker(
                marker_id=int(item.id),
                length=length,
                x=point[0],
                y=point[1],
                z=point[2],
                yaw=yaw,
                pitch=pitch,
                roll=roll,
                quaternion=rotation,
            )
        )
    return markers


def _map_corners(markers: list[Marker]) -> Iterator[tuple[float, float]]:
    """Project the same transformed marker corners as ArucoMapNode::read_markers()."""
    for marker in markers:
        half = marker.length / 2.0
        if marker.quaternion is not None:
            xx, yx, _ = quaternion_rotate(marker.quaternion, (1.0, 0.0, 0.0))
            xy, yy, _ = quaternion_rotate(marker.quaternion, (0.0, 1.0, 0.0))
        else:
            # XY components of the marker's local axes after roll, pitch and yaw.
            cy, sy = math.cos(marker.yaw), math.sin(marker.yaw)
            cp, sp = math.cos(marker.pitch), math.sin(marker.pitch)
            cr, sr = math.cos(marker.roll), math.sin(marker.roll)
            xx, yx = cy * cp, sy * cp
            xy, yy = cy * sp * sr - sy * cr, sy * sp * sr + cy * cr
        for dx, dy in ((-half, half), (half, half), (half, -half), (-half, -half)):
            yield marker.x + dx * xx + dy * xy, marker.y + dx * yx + dy * yy


def compute_map_image_bounds(
    markers: list[Marker],
    *,
    width: int = 2000,
    height: int = 2000,
    margin: int = 200,
) -> dict[str, float] | None:
    """Compute the world-space extent of ArucoMapNode::publish_map_image()."""
    if margin < 0 or min(width, height) <= 2 * margin:
        raise ValueError("Invalid ArUco map image dimensions")
    if not markers:
        return None
    corners = _map_corners(markers)
    min_x, min_y = max_x, max_y = next(corners)
    for x, y in corners:
        min_x, max_x = min(min_x, x), max(max_x, x)
        min_y, max_y = min(min_y, y), max(max_y, y)
    scale = min(
        (width - 2 * margin) / max(max_x - min_x, 1e-6),
        (height - 2 * margin) / max(max_y - min_y, 1e-6),
    )
    return {
        "center_x": (min_x + max_x) / 2.0,
        "center_y": (min_y + max_y) / 2.0,
        "world_width": width / scale,
        "world_height": height / scale,
        "world_size": width / scale,
        "min_x": min_x,
        "max_x": max_x,
        "min_y": min_y,
        "max_y": max_y,
    }


def apply_live_markers(map_info: dict[str, Any], live_markers: list[Marker] | None) -> dict[str, Any]:
    """Overlay live /aruco_map/map markers so dashboard counts and 3D stay in sync after map edits."""
    if live_markers is None:
        return map_info
    sizes = sorted({round(marker.length, 6) for marker in live_markers})
    updated = dict(map_info)
    updated["marker_count"] = len(live_markers)
    updated["marker_size_m"] = float(sizes[0]) if sizes else float(updated.get("marker_size_m", 0.0))
    updated["marker_sizes_m"] = sizes
    parameters = map_info.get("parameters", {})
    updated["image_bounds"] = compute_map_image_bounds(
        live_markers,
        width=parameters.get("image_width", 2000),
        height=parameters.get("image_height", 2000),
        margin=parameters.get("image_margin", 200),
    )
    updated["markers"] = [marker.to_dict() for marker in live_markers]
    return updated


def resolve_map_path(config: dict[str, Any], maps_dir: Path) -> Path:
    aruco_common = config.get("aruco", {}) or {}
    map_settings = config.get("aruco_map", {}) or {}
    filename = str(
        aruco_common.get("map")
        or map_settings.get("map")
        or map_settings.get("map_file")
        or "map.txt"
    )
    base = maps_dir.resolve()
    raw_path = Path(filename).expanduser()
    path = raw_path if raw_path.is_absolute() else base / raw_path
    if not raw_path.is_absolute() and not path.resolve().is_relative_to(base):
        raise ValueError("configured ArUco map must stay within the maps directory")
    return path


def load_map_info(config: dict[str, Any], maps_dir: Path) -> dict[str, Any]:
    path = resolve_map_path(config, maps_dir)
    aruco_common = config.get("aruco", {}) or {}
    map_settings = config.get("aruco_map", {}) or {}
    frame_id = str(map_settings.get("frame_id", "aruco_map"))
    detect_settings = config.get("aruco_detect", {}) or {}
    dictionary = int(
        aruco_common.get("dictionary", map_settings.get("dictionary", detect_settings.get("dictionary", 2)))
    )
    default_length = float(aruco_common.get("length", detect_settings.get("length", 0.33)))
    features = config.get("features", {}) or {}
    enabled = all(features.get(name, default) for name, default in (
        ("camera", True), ("aruco", False), ("aruco_map", False),
    ))
    markers = load_map_file(path) if enabled and path.is_file() else []
    info = {
        "enabled": enabled,
        "filename": path.name,
        "frame_id": frame_id,
        "dictionary": dictionary,
        "marker_size_m": default_length,
        "parameters": {
            "dictionary": dictionary,
            "image_width": int(map_settings.get("image_width", 2000)),
            "image_height": int(map_settings.get("image_height", 2000)),
            "image_margin": int(map_settings.get("image_margin", 200)),
            "markers_parent_frame": str(
                map_settings.get("markers_parent_frame")
                or (map_settings.get("markers") or {}).get("frame_id")
                or frame_id
            ),
            "flip_vertical": bool(map_settings.get("flip_vertical", False)),
            "auto_flip": bool(map_settings.get("auto_flip", False)),
            "estimate_poses": bool(detect_settings.get("estimate_poses", True)),
            "send_tf": bool(detect_settings.get("send_tf", True)),
        },
    }
    return apply_live_markers(info, markers)


def render_map_svg(map_info: dict[str, Any], width: int = 720, height: int = 440) -> str:
    """Render a top-down preview with yaw-rotated marker squares and labels."""
    markers = map_info.get("markers", [])
    padding = 44.0
    coordinates = []
    for marker in markers:
        half = float(marker["length"]) / 2.0
        yaw = float(marker["yaw"])
        for dx, dy in ((-half, -half), (half, -half), (half, half), (-half, half)):
            coordinates.append(
                (
                    float(marker["x"]) + dx * math.cos(yaw) - dy * math.sin(yaw),
                    float(marker["y"]) + dx * math.sin(yaw) + dy * math.cos(yaw),
                )
            )
    if coordinates:
        min_x = min(point[0] for point in coordinates)
        max_x = max(point[0] for point in coordinates)
        min_y = min(point[1] for point in coordinates)
        max_y = max(point[1] for point in coordinates)
    else:
        min_x = min_y = -0.5
        max_x = max_y = 0.5
    span_x, span_y = max(max_x - min_x, 0.2), max(max_y - min_y, 0.2)
    scale = min((width - padding * 2) / span_x, (height - padding * 2) / span_y)
    center_x = (min_x + max_x) / 2.0
    center_y = (min_y + max_y) / 2.0

    def project(x: float, y: float) -> tuple[float, float]:
        return width / 2 + (x - center_x) * scale, height / 2 - (y - center_y) * scale

    shapes = []
    for marker in markers:
        half = float(marker["length"]) / 2.0
        yaw = float(marker["yaw"])
        corners = []
        for dx, dy in ((-half, -half), (half, -half), (half, half), (-half, half)):
            x = float(marker["x"]) + dx * math.cos(yaw) - dy * math.sin(yaw)
            y = float(marker["y"]) + dx * math.sin(yaw) + dy * math.cos(yaw)
            corners.append(project(x, y))
        points = " ".join(f"{x:.2f},{y:.2f}" for x, y in corners)
        label_x, label_y = project(float(marker["x"]), float(marker["y"]))
        shapes.append(
            f'<polygon points="{points}" class="marker" data-marker-id="{int(marker["id"])}" />'
            f'<text x="{label_x:.2f}" y="{label_y:.2f}" class="marker-label" fill="#d4d4d8" stroke="none" '
            f'font-family="system-ui,sans-serif" font-size="13" text-anchor="middle" dominant-baseline="central">{int(marker["id"])}</text>'
        )
    title = html.escape(str(map_info.get("filename", "ArUco map")))
    empty = '<text x="360" y="220" class="empty">Карта меток пуста</text>' if not markers else ""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="{title}">'
        '<rect width="100%" height="100%" rx="8" fill="#141417"/>'
        '<g stroke="#3f3f46" stroke-width="1" opacity=".6">'
        f'<path d="M {width/2:.1f} 20 V {height-20} M 20 {height/2:.1f} H {width-20}"/>'
        '</g><g fill="none" stroke="#a1a1aa" stroke-width="1.8">'
        + "".join(shapes)
        + '</g><g fill="#d4d4d8" font-family="system-ui,sans-serif" font-size="13" text-anchor="middle" dominant-baseline="central">'
        + empty
        + '</g></svg>'
    )
