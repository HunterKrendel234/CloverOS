"""Exercise private ROS 1 names against native ROS 2 endpoints on loopback."""

from contextlib import ExitStack
import socket
from threading import Event
import time

import rclpy
import rospy
from sensor_msgs.msg import Image
from std_srvs.srv import Trigger

from clover_compat_runtime._runtime import RUNTIME


PRIVATE_TOPIC_ERROR = "ROS 1 private topic did not resolve under the running node"


def exchange(publisher, received, value):
    sample = Image(width=1, height=1, encoding="mono8", step=1, data=bytes([value]))
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        publisher.publish(sample)
        if received.wait(0.05):
            return
    raise AssertionError("Private image did not reach its expected native or legacy subscriber")


def check_topics(node, prefix, cleanup):
    # Native endpoints use absolute names. Two wrappers making the same mistake
    # must not be able to pass just by finding one another.
    outgoing, incoming = Event(), Event()
    native_sub = node.create_subscription(
        Image, prefix + "/sample",
        lambda msg: outgoing.set() if bytes(msg.data) == bytes([41]) else None, 1)
    cleanup.callback(node.destroy_subscription, native_sub)
    try:
        publisher = rospy.Publisher("~sample", Image, queue_size=1)
    except Exception as error:
        # Restrict the negative control to the malformed path produced by RC2.
        if rospy._normalize_topic("~sample") == "/~sample":
            raise AssertionError(PRIVATE_TOPIC_ERROR) from error
        raise
    cleanup.callback(publisher.unregister)
    assert publisher._pub.topic_name == prefix + "/sample", PRIVATE_TOPIC_ERROR
    exchange(publisher, outgoing, 41)

    native_pub = node.create_publisher(Image, prefix + "/nested/input", 1)
    cleanup.callback(node.destroy_publisher, native_pub)
    subscriber = rospy.Subscriber(
        "~/nested/input", Image,
        lambda msg: incoming.set() if bytes(msg.data) == bytes([73]) else None, queue_size=1)
    cleanup.callback(subscriber.unregister)
    assert subscriber._sub.topic_name == prefix + "/nested/input"
    exchange(native_pub, incoming, 73)


def check_service(node, prefix, cleanup):
    expected = prefix + "/probe"
    calls = []

    def handle(_request):
        calls.append(True)
        return Trigger.Response(success=True, message="private probe")

    server = rospy.Service("~probe", Trigger, handle)
    cleanup.callback(server.shutdown)
    rospy.wait_for_service("~/probe", timeout=5.0)
    assert expected in dict(node.get_service_names_and_types())
    client = rospy.ServiceProxy("~probe", Trigger)
    cleanup.callback(client.close)
    assert client.resolved_name == expected
    client.wait_for_service(timeout=5.0)
    response = client.call_with_timeout(5.0)
    assert response.success and response.message == "private probe" and len(calls) == 1


def main():
    if not __debug__ or {name for _, name in socket.if_nameindex()} != {"lo"}:
        raise RuntimeError("Run with assertions enabled in a loopback-only network namespace")
    # Include both an actual ROS namespace and a generated node suffix.
    rospy.set_param("~time", False)
    rospy.set_param("~/parallel", 1)
    assert RUNTIME._node is None
    rclpy.init(args=["--ros-args", "-r", "__ns:=/compat_scope"])
    try:
        node = rospy.init_node("private_names", anonymous=True, disable_signals=True)
        prefix = node.get_fully_qualified_name()
        assert prefix.startswith("/compat_scope/private_names_")
        with ExitStack() as cleanup:
            check_topics(node, prefix, cleanup)
            check_service(node, prefix, cleanup)
        assert rospy.get_param(prefix + "/time") is False
        assert rospy.get_param(prefix + "/parallel") == 1
        rospy.delete_param("~parallel")
        assert not rospy.has_param(prefix + "/parallel")
        node.declare_parameter("gain", 7)
        assert rospy.get_param("~gain") == 7
        rospy.set_param("~/gain", 0)
        assert rospy.get_param(prefix + "/gain") == 0
        rospy.delete_param(prefix + "/gain")
        assert rospy.get_param("~gain") == 7
        RUNTIME.signal_shutdown()
        RUNTIME._spin_thread.join(timeout=3.0)
        assert not RUNTIME._spin_thread.is_alive()
        assert RUNTIME._param_node is None
        assert rospy.get_param("~time") is False
        assert not rospy.has_param("~gain")
    finally:
        RUNTIME.shutdown()

    assert RUNTIME._node is None
    rospy.set_param("~initial", 1)
    rospy.set_param("/second/initial", 2)
    rclpy.init(args=[])
    try:
        node = rospy.init_node("second", disable_signals=True)
        assert node.get_fully_qualified_name() == "/second"
        assert not rospy.has_param("~time")
        assert rospy.get_param("~initial") == 2
        assert rospy.get_param(prefix + "/time") is False
    finally:
        RUNTIME.shutdown()


if __name__ == "__main__":
    main()
