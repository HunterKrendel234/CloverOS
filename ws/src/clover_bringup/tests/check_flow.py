"""Exercise the actual optical flow component on synthetic camera and IMU data."""

import cv2
from geometry_msgs.msg import PoseStamped, TransformStamped
from mavros_msgs.msg import OpticalFlowRad
import numpy as np
from rclpy.duration import Duration
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, Imu
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster


def check_flow_frames(node, reliable, spin_until, spin_for, check_publisher_qos):
    flow = []
    sub = node.create_subscription(OpticalFlowRad, "/mavros/px4flow/raw/send", flow.append, reliable)
    images = node.create_publisher(Image, "/main_camera/image_raw", qos_profile_sensor_data)
    calibration = node.create_publisher(CameraInfo, "/main_camera/camera_info", qos_profile_sensor_data)
    imu = node.create_publisher(Imu, "/mavros/imu/data", qos_profile_sensor_data)
    vision = node.create_publisher(PoseStamped, "/mavros/vision_pose/pose", reliable)
    static_tf = StaticTransformBroadcaster(node)
    dynamic_tf = TransformBroadcaster(node)
    transform = TransformStamped()
    transform.header.frame_id = "base_link"
    transform.child_frame_id = "main_camera_optical"
    transform.transform.rotation.x = np.sqrt(0.5)
    transform.transform.rotation.y = -np.sqrt(0.5)
    transform.transform.rotation.w = 0.0
    static_tf.sendTransform(transform)

    inputs = (images, calibration, imu)

    def inputs_matched():
        return all(
            pub.get_subscription_count() and any(
                endpoint.node_name == "optical_flow"
                for endpoint in node.get_subscriptions_info_by_topic(pub.topic_name)
            )
            for pub in inputs
        )

    spin_until(node, inputs_matched, "Optical Flow sensor endpoints did not match")
    for pub in inputs:
        check_publisher_qos(node, pub)
    info = CameraInfo(width=160, height=160)
    info.header.frame_id = transform.child_frame_id
    info.k = [150., 0., 80., 0., 150., 80., 0., 0., 1.]
    calibration.publish(info)
    spin_for(node, 0.1)

    textured = np.random.default_rng(17).integers(0, 256, (160, 160), dtype=np.uint8)

    def frame_pair(first, second, offsets, body_delta=None, *, age=0.075, repeat=False, rate=0.2):
        start = node.get_clock().now() - Duration(seconds=age)
        if body_delta is not None:
            initial = TransformStamped()
            initial.header.frame_id = "map"
            initial.header.stamp = start.to_msg()
            initial.child_frame_id = "base_link"
            initial.transform.rotation.w = 1.0
            final = TransformStamped()
            final.header.frame_id = "map"
            final.header.stamp = (start + Duration(seconds=0.07)).to_msg()
            final.child_frame_id = "base_link"
            rotation = final.transform.rotation
            rotation.x, rotation.y, rotation.z = body_delta
            rotation.w = np.sqrt(1.0 - np.dot(body_delta, body_delta))
            dynamic_tf.sendTransform([initial, final])
            estimate = PoseStamped()
            estimate.header.stamp = start.to_msg()
            estimate.pose.position.x = 1.0
            estimate.pose.orientation.w = 1.0
            vision.publish(estimate)
            spin_for(node, 0.05)
        for offset in offsets:
            sample = Imu()
            sample.header.frame_id = "base_link"
            sample.header.stamp = (start + Duration(seconds=offset)).to_msg()
            sample.angular_velocity.x = rate
            imu.publish(sample)
            spin_for(node, 0.01)
        frames = [(0.0, first), (0.07, second)]
        if repeat:
            frames.insert(1, (0.0, second))
        for offset, pixels in frames:
            image = Image(width=160, height=160, encoding="mono8", step=160, data=pixels.tobytes())
            image.header.frame_id = transform.child_frame_id
            image.header.stamp = (start + Duration(seconds=offset)).to_msg()
            images.publish(image)
            spin_for(node, 0.08)
        spin_for(node, 0.12)
        if flow:
            assert len(flow) == 1, "Duplicate frame produced extra flow"
            assert flow[0].header.stamp == image.header.stamp
            assert flow[0].header.frame_id == "base_link"
            assert flow[0].integration_time_us == 70000
            assert 0 < flow[0].quality <= 255
            assert flow[0].distance == -1.0

    blank = np.full_like(textured, 128)
    rates = (0.0, 0.035, 0.07)
    frame_pair(blank, blank, rates)
    assert not flow, "Uniform images generated a flight flow estimate"
    # Even matching historical TF must not make a delayed pair a current estimate.
    frame_pair(textured, textured, (), np.zeros(3), age=1.0)
    assert not flow, "Stale images generated a flight flow estimate"
    frame_pair(textured, textured, (0.0, 0.07))
    assert not flow, "An interior IMU gap generated a flight flow estimate"
    # A bad stamp must not suppress all subsequent real frames.
    frame_pair(textured, textured, (), age=-60.0)
    assert not flow, "Future images generated a flight flow estimate"
    frame_pair(textured, textured, rates, rate=0.0)
    assert flow, "Flow did not recover after an invalid timestamp"
    np.testing.assert_allclose(
        (flow[0].integrated_x, flow[0].integrated_y, flow[0].integrated_xgyro,
         flow[0].integrated_ygyro, flow[0].integrated_zgyro), np.zeros(5), atol=1e-5, rtol=0)
    flow.clear()
    frame_pair(textured, np.roll(textured, 2, axis=0), rates, repeat=True)
    assert flow, "Textured frames with fresh IMU generated no flow"
    np.testing.assert_allclose(flow[-1].integrated_xgyro, 0.014, atol=1e-5, rtol=0)
    # Down-facing camera: (dy, -dx, 0) in the optical frame becomes (dx, -dy, 0) in FLU.
    angle = np.arctan2(2.0, 150.0)
    np.testing.assert_allclose((flow[0].integrated_x, flow[0].integrated_y), (0, -angle),
                               atol=0.25 / 150, rtol=0)
    flow.clear()
    delta = np.array((0.006, -0.008, 0.0045))
    frame_pair(textured, textured, (), delta)
    assert flow, "Stamped TF fallback sent no flow with IMU gaps and a recent vision pose"
    assert flow[-1].integration_time_us == 70000
    np.testing.assert_allclose(
        (flow[-1].integrated_xgyro, flow[-1].integrated_ygyro, flow[-1].integrated_zgyro),
        2.0 * delta, atol=1e-5, rtol=0)
    flow.clear()
    frame_pair(textured, textured, ())
    assert not flow, "Stale TF replaced missing IMU samples"
    # Pure roll. Rotate rays in the opposite direction to camera motion.
    intrinsics = np.asarray(info.k).reshape(3, 3)
    rotation, _ = cv2.Rodrigues(np.array([0., angle, 0.]))
    warped = cv2.warpPerspective(textured, intrinsics @ rotation @ np.linalg.inv(intrinsics), (160, 160))
    frame_pair(textured, warped, rates, rate=float(angle / 0.07))
    assert flow, "No flow after IMU recovery"
    np.testing.assert_allclose((flow[0].integrated_xgyro, flow[0].integrated_ygyro), (angle, 0),
                               atol=1e-5, rtol=0)
    np.testing.assert_allclose((flow[0].integrated_x, flow[0].integrated_y), (angle, 0),
                               atol=0.25 / 150, rtol=0)
    flow.clear()
    info.width, info.height = 320, 320
    calibration.publish(info)
    spin_for(node, 0.1)
    frame_pair(textured, textured, rates)
    assert not flow, "Flow accepted calibration from a different image resolution"
    info.width, info.height = 160, 160
    calibration.publish(info)
    spin_for(node, 0.1)
    frame_pair(textured, textured, rates)
    assert flow, "Flow did not recover when matching calibration returned"
    for pub in (images, calibration, imu, vision):
        node.destroy_publisher(pub)
    node.destroy_subscription(sub)
