"""Idempotent ROS 1 compatibility patches for tf2_ros, tf2_geometry_msgs, and mavros.mavlink."""

from __future__ import annotations

import math
from typing import Any

from ._coerce import patch_common_geometry_msgs
from ._runtime import RUNTIME


_TF2_PATCHED = False
_TF2_GEOM_PATCHED = False
_MAVLINK_PATCHED = False


def _to_rclpy_time(value: Any) -> Any:
    from rclpy.time import Time as RclTime

    if value is None:
        return RclTime()
    if isinstance(value, RclTime):
        return value
    if hasattr(value, "sec") and hasattr(value, "nanosec"):
        return RclTime(seconds=int(value.sec), nanoseconds=int(value.nanosec))
    if isinstance(value, (int, float)):
        secs = int(math.floor(float(value)))
        nsecs = int(round((float(value) - secs) * 1e9))
        return RclTime(seconds=secs, nanoseconds=nsecs)
    return value


def _to_rclpy_duration(value: Any) -> Any:
    from rclpy.duration import Duration as RclDuration

    if value is None:
        return RclDuration(seconds=0)
    if isinstance(value, RclDuration):
        return value
    if hasattr(value, "sec") and hasattr(value, "nanosec"):
        return RclDuration(seconds=int(value.sec), nanoseconds=int(value.nanosec))
    if hasattr(value, "to_sec"):
        return RclDuration(seconds=float(value.to_sec()))
    if isinstance(value, (int, float)):
        return RclDuration(seconds=float(value))
    return value


def _quat_rotate_vec(q: tuple[float, float, float, float], v: tuple[float, float, float]) -> tuple[float, float, float]:
    qx, qy, qz, qw = q
    vx, vy, vz = v
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    )


def _quat_mul(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def _transform_pose_stamped(pose_stamped: Any, transform: Any) -> Any:
    from geometry_msgs.msg import PoseStamped

    t = transform.transform.translation
    r = transform.transform.rotation
    tq = (float(r.x), float(r.y), float(r.z), float(r.w))

    p = pose_stamped.pose.position
    o = pose_stamped.pose.orientation
    rx, ry, rz = _quat_rotate_vec(tq, (float(p.x), float(p.y), float(p.z)))
    oq = _quat_mul(tq, (float(o.x), float(o.y), float(o.z), float(o.w)))

    out = PoseStamped()
    out.header.frame_id = transform.header.frame_id
    out.header.stamp = transform.header.stamp
    out.pose.position.x = rx + float(t.x)
    out.pose.position.y = ry + float(t.y)
    out.pose.position.z = rz + float(t.z)
    out.pose.orientation.x = oq[0]
    out.pose.orientation.y = oq[1]
    out.pose.orientation.z = oq[2]
    out.pose.orientation.w = oq[3]
    return out


def _transform_point_stamped(point_stamped: Any, transform: Any) -> Any:
    from geometry_msgs.msg import PointStamped

    t = transform.transform.translation
    r = transform.transform.rotation
    p = point_stamped.point
    rx, ry, rz = _quat_rotate_vec(
        (float(r.x), float(r.y), float(r.z), float(r.w)),
        (float(p.x), float(p.y), float(p.z)),
    )
    out = PointStamped()
    out.header.frame_id = transform.header.frame_id
    out.header.stamp = transform.header.stamp
    out.point.x = rx + float(t.x)
    out.point.y = ry + float(t.y)
    out.point.z = rz + float(t.z)
    return out


def _transform_vector3_stamped(vec_stamped: Any, transform: Any) -> Any:
    from geometry_msgs.msg import Vector3Stamped

    r = transform.transform.rotation
    v = vec_stamped.vector
    rx, ry, rz = _quat_rotate_vec(
        (float(r.x), float(r.y), float(r.z), float(r.w)),
        (float(v.x), float(v.y), float(v.z)),
    )
    out = Vector3Stamped()
    out.header.frame_id = transform.header.frame_id
    out.header.stamp = transform.header.stamp
    out.vector.x = rx
    out.vector.y = ry
    out.vector.z = rz
    return out


def patch_tf2_geometry_msgs() -> None:
    global _TF2_GEOM_PATCHED
    if _TF2_GEOM_PATCHED:
        return
    try:
        import tf2_geometry_msgs
        from geometry_msgs.msg import PoseStamped
    except ImportError:
        return

    if _TF2_GEOM_PATCHED:
        return
    orig_do_pose = getattr(tf2_geometry_msgs, "do_transform_pose", None)

    def _compat_do_transform_pose(pose: Any, transform: Any) -> Any:
        if isinstance(pose, PoseStamped):
            return _transform_pose_stamped(pose, transform)
        if orig_do_pose is not None:
            return orig_do_pose(pose, transform)
        raise TypeError(f"Unsupported pose type: {type(pose)}")

    tf2_geometry_msgs.do_transform_pose = _compat_do_transform_pose
    if not hasattr(tf2_geometry_msgs, "do_transform_pose_stamped"):
        tf2_geometry_msgs.do_transform_pose_stamped = _transform_pose_stamped
    if not hasattr(tf2_geometry_msgs, "do_transform_point"):
        tf2_geometry_msgs.do_transform_point = _transform_point_stamped
    if not hasattr(tf2_geometry_msgs, "do_transform_vector3"):
        tf2_geometry_msgs.do_transform_vector3 = _transform_vector3_stamped
    _TF2_GEOM_PATCHED = True


def patch_tf2_ros() -> None:
    global _TF2_PATCHED
    if _TF2_PATCHED:
        return
    try:
        import tf2_ros
    except ImportError:
        return

    patch_common_geometry_msgs()
    patch_tf2_geometry_msgs()

    if _TF2_PATCHED:
        return
    orig_listener_init = tf2_ros.TransformListener.__init__

    def _compat_listener_init(self, buffer, node=None, *args, **kwargs):
        if node is None:
            node = RUNTIME.ensure_node()
            kwargs.setdefault("spin_thread", False)
        return orig_listener_init(self, buffer, node, *args, **kwargs)

    tf2_ros.TransformListener.__init__ = _compat_listener_init

    orig_lookup = tf2_ros.Buffer.lookup_transform
    orig_can = tf2_ros.Buffer.can_transform
    orig_transform = getattr(tf2_ros.Buffer, "transform", None)

    def _lookup_time(time, time_arg):
        # Older CloverOS scripts could name the shim's time_arg explicitly.
        if time is not None and time_arg is not None:
            raise TypeError("Pass either time or time_arg")
        return _to_rclpy_time(time if time is not None else time_arg)

    def _compat_lookup(self, target_frame, source_frame, time=None, timeout=None, *, time_arg=None):
        t = _lookup_time(time, time_arg)
        return orig_lookup(self, target_frame, source_frame, t, _to_rclpy_duration(timeout))

    def _compat_can(self, target_frame, source_frame, time=None, timeout=None, return_debug_tuple=False,
                    *, time_arg=None):
        t = _lookup_time(time, time_arg)
        return orig_can(self, target_frame, source_frame, t, _to_rclpy_duration(timeout), return_debug_tuple)

    def _compat_transform(self, object_stamped, target_frame, timeout=None, new_type=None):
        dur = _to_rclpy_duration(timeout) if timeout is not None else _to_rclpy_duration(0.0)
        try:
            if orig_transform is not None:
                return orig_transform(self, object_stamped, target_frame, dur, new_type)
        except Exception:
            pass
        source_frame = object_stamped.header.frame_id
        stamp = object_stamped.header.stamp
        trans = _compat_lookup(self, target_frame, source_frame, stamp, dur)
        type_name = type(object_stamped).__name__
        if type_name == "PoseStamped":
            return _transform_pose_stamped(object_stamped, trans)
        if type_name == "PointStamped":
            return _transform_point_stamped(object_stamped, trans)
        if type_name == "Vector3Stamped":
            return _transform_vector3_stamped(object_stamped, trans)
        raise TypeError(f"Unsupported stamped object type for tf2_ros.Buffer.transform: {type_name}")

    tf2_ros.Buffer.lookup_transform = _compat_lookup
    tf2_ros.Buffer.can_transform = _compat_can
    tf2_ros.Buffer.transform = _compat_transform
    _TF2_PATCHED = True


def patch_mavros_mavlink() -> None:
    """Ensure `from mavros import mavlink; mavlink.convert_to_rosmsg(msg)` works cleanly."""
    global _MAVLINK_PATCHED
    if _MAVLINK_PATCHED:
        return
    try:
        import mavros.mavlink as mm
        if hasattr(mm, "convert_to_rosmsg"):
            _MAVLINK_PATCHED = True
            return
    except ImportError:
        pass

    import struct
    import sys
    import types

    def convert_to_payload64(payload_bytes: bytes) -> list[int]:
        payload_bytes = bytes(payload_bytes)
        rem = len(payload_bytes) % 8
        if rem:
            payload_bytes += b"\x00" * (8 - rem)
        return list(struct.unpack(f"<{len(payload_bytes) // 8}Q", payload_bytes))

    def convert_to_bytes(msg: Any) -> bytes:
        from mavros_msgs.msg import Mavlink
        payload = struct.pack(f"<{len(msg.payload64)}Q", *msg.payload64)[: int(msg.len)]
        if int(msg.framing_status) == getattr(Mavlink, "FRAMING_OK", 1) or int(msg.magic) == 253:
            header = struct.pack(
                "<BBBBBBBHB",
                int(msg.magic),
                int(msg.len),
                int(msg.incompat_flags),
                int(msg.compat_flags),
                int(msg.seq),
                int(msg.sysid),
                int(msg.compid),
                int(msg.msgid) & 0xFFFF,
                (int(msg.msgid) >> 16) & 0xFF,
            )
        else:
            header = struct.pack(
                "<BBBBBB",
                int(msg.magic),
                int(msg.len),
                int(msg.seq),
                int(msg.sysid),
                int(msg.compid),
                int(msg.msgid) & 0xFF,
            )
        return header + payload + struct.pack("<H", int(msg.checksum))

    def convert_to_rosmsg(mavmsg: Any, stamp: Any = None) -> Any:
        from mavros_msgs.msg import Mavlink

        buf = bytes(mavmsg.get_msgbuf())
        hdr = mavmsg.get_header()
        magic = buf[0]
        if magic == 0xFD:
            payload_start = 10
            payload_len = buf[1]
            incompat = buf[2]
            compat = buf[3]
            payload_bytes = buf[payload_start:payload_start + payload_len]
            crc_offset = payload_start + payload_len
            checksum = struct.unpack("<H", buf[crc_offset:crc_offset + 2])[0]
            sig = list(buf[crc_offset + 2:])
        else:
            payload_start = 6
            payload_len = buf[1]
            incompat = 0
            compat = 0
            payload_bytes = buf[payload_start:payload_start + payload_len]
            crc_offset = payload_start + payload_len
            checksum = struct.unpack("<H", buf[crc_offset:crc_offset + 2])[0]
            sig = []

        ros_msg = Mavlink()
        if stamp is not None:
            ros_msg.header.stamp = stamp
        ros_msg.framing_status = getattr(Mavlink, "FRAMING_OK", 1)
        ros_msg.magic = int(magic)
        ros_msg.len = int(payload_len)
        ros_msg.incompat_flags = int(incompat)
        ros_msg.compat_flags = int(compat)
        ros_msg.seq = int(getattr(hdr, "seq", 0))
        ros_msg.sysid = int(getattr(hdr, "srcSystem", 0))
        ros_msg.compid = int(getattr(hdr, "srcComponent", 0))
        ros_msg.msgid = int(getattr(hdr, "msgId", mavmsg.get_msgId()))
        ros_msg.checksum = int(checksum)
        ros_msg.payload64 = convert_to_payload64(payload_bytes)
        if hasattr(ros_msg, "signature") and sig:
            ros_msg.signature = sig
        return ros_msg

    try:
        import mavros as mavros_pkg
    except ImportError:
        mavros_pkg = types.ModuleType("mavros")
        mavros_pkg.__path__ = []  # type: ignore[attr-defined]
        sys.modules["mavros"] = mavros_pkg

    mod = types.ModuleType("mavros.mavlink")
    mod.convert_to_rosmsg = convert_to_rosmsg  # type: ignore[attr-defined]
    mod.convert_to_bytes = convert_to_bytes  # type: ignore[attr-defined]
    mod.convert_to_payload64 = convert_to_payload64  # type: ignore[attr-defined]
    sys.modules["mavros.mavlink"] = mod
    setattr(mavros_pkg, "mavlink", mod)
    _MAVLINK_PATCHED = True
