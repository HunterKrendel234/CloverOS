"""Synthetic inputs for an isolated graph with no FCU, devices or external peers."""
import hashlib
import os
from pathlib import Path
import socket
import struct
import time

from geometry_msgs.msg import PoseStamped
from mavros_msgs.msg import Mavlink
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Range


def isolated():
    if not __debug__ or {n for _, n in socket.if_nameindex()} != {"lo"}:
        raise RuntimeError("Height tests require assertions and a loopback-only network namespace")


def isolated_graph():
    # The existing ROS workspace job runs in a GitHub-hosted Docker container
    # with a build network. Only its mock ROS graph can use the pinned, lo-only
    # Cyclone DDS profile. Packet and FCU replay tests still require --network none.
    uri = os.environ.get("CYCLONEDDS_URI", "")
    if (__debug__ and os.environ.get("GITHUB_ACTIONS") == "true"
            and os.environ.get("GITHUB_WORKFLOW") == "ROS 2 Jazzy workspace"
            and os.environ.get("RUNNER_ENVIRONMENT") == "github-hosted"
            and Path("/.dockerenv").is_file()
            and os.environ.get("RMW_IMPLEMENTATION") == "rmw_cyclonedds_cpp"
            and uri.startswith("file:///") and uri.endswith("/clover_bringup/config/cyclonedds.xml")
            and hashlib.sha256(Path(uri[7:]).read_bytes()).hexdigest() ==
            "4f1d02871c2136ae6e9614ab9ca5e0adcdf638f2e4e2959accf96d9490efc9d6"):
        return
    isolated()


def echo_cm(r):
    # MAVROS converts float32 metres using a double divisor and truncates.
    # PX4 stores float32 metres and truncates its float32 conversion again.
    def f32(value):
        return struct.unpack("<f", struct.pack("<f", value))[0]
    sent = int(f32(r) / 0.01)
    return int(f32(f32(sent * f32(0.01)) * 100.0))


def verify_router(node, peer):
    """Pass actual MAVLink 2 frames through the installed MAVROS router on loopback."""
    import rclpy

    isolated()
    assert peer.getsockname()[0] == "127.0.0.1"
    seen = {331: [], 132: []}

    def capture(msg):
        if msg.msgid in (331, 132) and msg.sysid == msg.compid == 1:
            seen[msg.msgid].append(msg)

    sub = node.create_subscription(Mavlink, "/uas1/mavlink_source", capture, qos_profile_sensor_data)
    try:
        deadline = time.monotonic() + 5.0
        while not sub.get_publisher_count():
            assert time.monotonic() < deadline, "Missing UAS router"
            rclpy.spin_once(node, timeout_sec=0.05)
        odom = bytearray(232)
        struct.pack_into("<Q", odom, 0, 20_000_000)
        struct.pack_into("<ff", odom, 16, -0.08, 1.0)
        struct.pack_into("<f", odom, 104, 0.0025)
        struct.pack_into("<BBBB", odom, 228, 1, 12, 13, 8)
        distance = struct.pack("<IHHHBBBB", 20000, 0, 400, 8, 0, 0, 25, 1)
        # A graph match can precede data delivery to the new best-effort reader.
        # Exercise a 10 Hz stream over UDP and require three successive frames
        # of each kind with advancing FCU timestamps within the original deadline.
        sent = {}
        for i in range(50):
            struct.pack_into("<Q", odom, 0, 20_000_000 + i * 100_000)
            distance = struct.pack("<I", 20000 + i * 100) + distance[4:]
            for j, (msgid, data, extra) in enumerate(((331, odom, 91), (132, distance, 85))):
                seq = 2 * i + j
                sent[seq] = (msgid, bytes(data))
                body = bytes([len(data), 0, 0, seq, 1, 1]) + msgid.to_bytes(3, "little") + data
                crc = 0xffff
                for byte in body + bytes([extra]):
                    b = byte ^ (crc & 0xff)
                    b ^= (b << 4) & 0xff
                    crc = (crc >> 8) ^ (b << 8) ^ (b << 3) ^ (b >> 4)
                peer.sendto(b"\xfd" + body + struct.pack("<H", crc), ("127.0.0.1", 14550))
            until = min(deadline, time.monotonic() + 0.1)
            while time.monotonic() < until:
                rclpy.spin_once(node, timeout_sec=0.01)
            if all(len(group) >= 3 for group in seen.values()) or time.monotonic() >= deadline:
                break
        for msgid, group in seen.items():
            assert len(group) >= 3, f"Router only forwarded {len(group)} packets of type {msgid}"
            assert all(b.seq == a.seq + 2 for a, b in zip(group, group[1:])), msgid
            for msg in group:
                expected, data = sent[msg.seq]
                assert msgid == expected
                assert msg.framing_status == Mavlink.FRAMING_OK and msg.magic == 253
                assert msg.header.frame_id == "ep:1000" and msg.header.stamp.sec > 0, msg.header
                assert msg.len == len(data) and len(msg.payload64) == (len(data) + 7) // 8
                assert bytes(msg.payload64)[:msg.len] == data
        print("MAVROS router preserved FCU ODOMETRY and DISTANCE_SENSOR", flush=True)
    finally:
        node.destroy_subscription(sub)


class HeightFixture:
    def __init__(self, node, mavros="mavros", z=1.0, publish_pose=True, manual=False):
        isolated_graph()
        self.node = node
        self.z = z
        self.x = 0.0
        self.vz = 0.0
        self.counter = 0
        self.range = z
        self.echo = True
        self.odom = True
        self.primary = True
        self.pose = (node.create_publisher(PoseStamped, f"/{mavros}/local_position/pose",
                                           qos_profile_sensor_data) if publish_pose else None)
        self.source = node.create_publisher(Mavlink, "/uas1/mavlink_source", 50)
        self.sensor = node.create_publisher(Range, "/rangefinder/range", qos_profile_sensor_data)
        self.ground = node.create_publisher(Range, "/rangefinder/range/ground", qos_profile_sensor_data)
        self.timer = None if manual else node.create_timer(0.05, self.send)
        self.boot = time.monotonic_ns() // 1000 - 20_000_000

    def send(self, stamp=None):
        stamp = stamp or self.node.get_clock().now().to_msg()
        us = time.monotonic_ns() // 1000 - self.boot

        def wire(msgid, data):
            raw = Mavlink(magic=253, framing_status=Mavlink.FRAMING_OK, sysid=1, compid=1,
                          msgid=msgid, len=len(data))
            raw.header.frame_id = "ep:1000"
            raw.header.stamp = stamp
            raw.payload64 = list(struct.unpack(f"<{(len(data)+7)//8}Q", data + bytes(-len(data) % 8)))
            self.source.publish(raw)

        if self.odom:
            data = bytearray(232)
            struct.pack_into("<Q", data, 0, us)
            struct.pack_into("<f", data, 12, self.x)
            struct.pack_into("<ff", data, 16, -self.z, 1.0)
            struct.pack_into("<f", data, 44, -self.vz)
            struct.pack_into("<f", data, 104, 0.0025)
            struct.pack_into("<BBBB", data, 228, 1, 12, self.counter, 8)
            wire(331, data)
        if self.pose is not None:
            msg = PoseStamped()
            msg.header.frame_id = "map"
            msg.header.stamp = stamp
            msg.pose.position.x = self.x
            msg.pose.position.z = self.z
            msg.pose.orientation.w = 1.0
            self.pose.publish(msg)
        if self.primary:
            near = self.range < 0.05
            sample = Range(radiation_type=Range.INFRARED, min_range=0.0,
                           max_range=0.05 if near else 4.0, range=float(self.range))
            sample.header.frame_id = "rangefinder"
            sample.header.stamp = stamp
            (self.ground if near else self.sensor).publish(sample)
        if self.echo:
            wire(132, struct.pack("<IHHHBBBB", us // 1000, 0, 400, echo_cm(self.range), 0, 0, 25, 1))

    def close(self):
        if self.timer:
            self.node.destroy_timer(self.timer)
        for publisher in (self.pose, self.source, self.sensor, self.ground):
            if publisher is not None:
                self.node.destroy_publisher(publisher)
