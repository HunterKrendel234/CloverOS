"""First ArUco capture, late calibration and duplicate delivery on loopback."""

from contextlib import ExitStack
import socket

from clover_msgs.msg import MarkerArray
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from check_aruco_fps import load_detector, stamp
from check_graph import spin_for, spin_until


def main():
    if not __debug__ or {name for _, name in socket.if_nameindex()} != {"lo"}:
        raise RuntimeError("Requires assertions in a loopback-only network namespace")
    rclpy.init(args=[])
    with ExitStack() as cleanup:
        cleanup.callback(rclpy.try_shutdown)
        node = rclpy.create_node("clover_aruco_start_test")
        cleanup.callback(node.destroy_node)
        load_detector(node, cleanup)
        qos = qos_profile_sensor_data
        images = node.create_publisher(Image, "/fps_test/image", qos)
        infos = node.create_publisher(CameraInfo, "/fps_test/info", qos)
        attempts = []
        node.create_subscription(MarkerArray, "/fps_test/markers", lambda m: attempts.append(stamp(m)), qos)
        spin_until(node, lambda: images.get_subscription_count() and infos.get_subscription_count()
                   and node.count_publishers("/fps_test/markers"), "Detector did not match")
        spin_for(node, 0.15)
        image = Image(width=128, height=96, encoding="mono8", step=128, data=bytes([255]) * (128 * 96))
        image.header.frame_id = "synthetic_camera"
        image.header.stamp = node.get_clock().now().to_msg()
        first = stamp(image)
        info = CameraInfo(width=image.width, height=image.height)
        info.header.frame_id = image.header.frame_id
        images.publish(image)
        spin_for(node, 0.02)
        info.header.stamp.sec = image.header.stamp.sec - 1
        infos.publish(info)
        spin_for(node, 0.01)
        assert not attempts, "Used the wrong calibration for a buffered image"
        info.header.stamp = image.header.stamp
        infos.publish(info)
        spin_until(node, lambda: attempts == [first], "Missing first calibrated capture")
        # Replay outside the 15 Hz limiter to exercise actual duplicate rejection.
        spin_for(node, 0.12)
        images.publish(image)
        spin_for(node, 0.12)
        assert attempts == [first], "Repeated first capture"
        image.header.stamp = node.get_clock().now().to_msg()
        images.publish(image)
        spin_until(node, lambda: attempts == [first, stamp(image)], "Fresh second capture lost")


if __name__ == "__main__":
    main()
