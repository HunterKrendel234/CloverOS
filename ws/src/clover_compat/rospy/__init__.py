"""ROS 1 rospy compatibility shim backed by ROS 2 Jazzy (rclpy)."""

from __future__ import annotations

import logging
import math
import threading
import time as _pytime
from typing import Any, Callable

from clover_compat_runtime._coerce import patch_common_geometry_msgs, populate_ros_message
from clover_compat_runtime._runtime import RUNTIME
from clover_compat_runtime._tf_patch import patch_mavros_mavlink, patch_tf2_geometry_msgs, patch_tf2_ros

patch_common_geometry_msgs()
patch_tf2_ros()
patch_tf2_geometry_msgs()
patch_mavros_mavlink()

LOG = logging.getLogger("rospy")

DEBUG = 1
INFO = 2
WARN = 4
ERROR = 8
FATAL = 16


class ROSException(Exception):
    pass


class ROSInterruptException(ROSException):
    pass


class ServiceException(ROSException):
    pass


class ROSSerializationException(ROSException):
    pass


try:
    from builtin_interfaces.msg import Duration as _Ros2Duration
    from builtin_interfaces.msg import Time as _Ros2Time
except ImportError:
    class _Ros2Time:  # type: ignore[no-redef]
        def __init__(self, sec: int = 0, nanosec: int = 0) -> None:
            self.sec = int(sec)
            self.nanosec = int(nanosec)

    class _Ros2Duration:  # type: ignore[no-redef]
        def __init__(self, sec: int = 0, nanosec: int = 0) -> None:
            self.sec = int(sec)
            self.nanosec = int(nanosec)


def _split_sec_nsec(secs: float | int, nsecs: int = 0) -> tuple[int, int]:
    total_ns = int(round(float(secs) * 1_000_000_000)) + int(nsecs)
    sec, nanosec = divmod(total_ns, 1_000_000_000)
    return int(sec), int(nanosec)


class Duration(_Ros2Duration):
    """ROS 1 rospy.Duration compatible with builtin_interfaces/msg/Duration."""

    def __init__(self, secs: float | int = 0, nsecs: int = 0) -> None:
        sec, nanosec = _split_sec_nsec(secs, nsecs)
        super().__init__(sec=sec, nanosec=nanosec)

    @property
    def secs(self) -> int:
        return int(self.sec)

    @secs.setter
    def secs(self, value: int) -> None:
        self.sec = int(value)

    @property
    def nsecs(self) -> int:
        return int(self.nanosec)

    @nsecs.setter
    def nsecs(self, value: int) -> None:
        self.nanosec = int(value)

    @classmethod
    def from_sec(cls, float_secs: float) -> "Duration":
        return cls(float_secs)

    def to_sec(self) -> float:
        return float(self.sec) + float(self.nanosec) * 1e-9

    def to_nsec(self) -> int:
        return int(self.sec) * 1_000_000_000 + int(self.nanosec)

    def __add__(self, other: Any) -> "Duration":
        if isinstance(other, (Duration, _Ros2Duration)):
            return Duration(0, self.to_nsec() + int(other.sec) * 1_000_000_000 + int(other.nanosec))
        if isinstance(other, Time):
            return Time(0, other.to_nsec() + self.to_nsec())
        return NotImplemented

    def __sub__(self, other: Any) -> "Duration":
        if isinstance(other, (Duration, _Ros2Duration)):
            return Duration(0, self.to_nsec() - (int(other.sec) * 1_000_000_000 + int(other.nanosec)))
        return NotImplemented

    def __neg__(self) -> "Duration":
        return Duration(0, -self.to_nsec())

    def __mul__(self, factor: float | int) -> "Duration":
        return Duration.from_sec(self.to_sec() * float(factor))

    def __rmul__(self, factor: float | int) -> "Duration":
        return self.__mul__(factor)

    def __truediv__(self, other: Any) -> Any:
        if isinstance(other, (Duration, _Ros2Duration)):
            other_sec = float(other.sec) + float(other.nanosec) * 1e-9
            return self.to_sec() / other_sec
        return Duration.from_sec(self.to_sec() / float(other))

    def __lt__(self, other: Any) -> bool:
        return self.to_nsec() < (other.to_nsec() if hasattr(other, "to_nsec") else int(other.sec) * 1_000_000_000 + int(other.nanosec))

    def __le__(self, other: Any) -> bool:
        return self.to_nsec() <= (other.to_nsec() if hasattr(other, "to_nsec") else int(other.sec) * 1_000_000_000 + int(other.nanosec))

    def __gt__(self, other: Any) -> bool:
        return self.to_nsec() > (other.to_nsec() if hasattr(other, "to_nsec") else int(other.sec) * 1_000_000_000 + int(other.nanosec))

    def __ge__(self, other: Any) -> bool:
        return self.to_nsec() >= (other.to_nsec() if hasattr(other, "to_nsec") else int(other.sec) * 1_000_000_000 + int(other.nanosec))

    def __eq__(self, other: Any) -> bool:
        if not hasattr(other, "sec") or not hasattr(other, "nanosec"):
            return False
        return self.to_nsec() == int(other.sec) * 1_000_000_000 + int(other.nanosec)


class Time(_Ros2Time):
    """ROS 1 rospy.Time compatible with builtin_interfaces/msg/Time."""

    def __init__(self, secs: float | int = 0, nsecs: int = 0) -> None:
        sec, nanosec = _split_sec_nsec(secs, nsecs)
        super().__init__(sec=max(0, sec), nanosec=nanosec)

    @property
    def secs(self) -> int:
        return int(self.sec)

    @secs.setter
    def secs(self, value: int) -> None:
        self.sec = int(value)

    @property
    def nsecs(self) -> int:
        return int(self.nanosec)

    @nsecs.setter
    def nsecs(self, value: int) -> None:
        self.nanosec = int(value)

    @classmethod
    def from_sec(cls, float_secs: float) -> "Time":
        return cls(float_secs)

    @classmethod
    def now(cls) -> "Time":
        return get_rostime()

    def to_sec(self) -> float:
        return float(self.sec) + float(self.nanosec) * 1e-9

    def to_nsec(self) -> int:
        return int(self.sec) * 1_000_000_000 + int(self.nanosec)

    def __add__(self, other: Any) -> "Time":
        if isinstance(other, (Duration, _Ros2Duration)):
            return Time(0, self.to_nsec() + int(other.sec) * 1_000_000_000 + int(other.nanosec))
        return NotImplemented

    def __sub__(self, other: Any) -> Any:
        if isinstance(other, (Time, _Ros2Time)):
            return Duration(0, self.to_nsec() - (int(other.sec) * 1_000_000_000 + int(other.nanosec)))
        if isinstance(other, (Duration, _Ros2Duration)):
            return Time(0, self.to_nsec() - (int(other.sec) * 1_000_000_000 + int(other.nanosec)))
        return NotImplemented

    def __lt__(self, other: Any) -> bool:
        return self.to_nsec() < (other.to_nsec() if hasattr(other, "to_nsec") else int(other.sec) * 1_000_000_000 + int(other.nanosec))

    def __le__(self, other: Any) -> bool:
        return self.to_nsec() <= (other.to_nsec() if hasattr(other, "to_nsec") else int(other.sec) * 1_000_000_000 + int(other.nanosec))

    def __gt__(self, other: Any) -> bool:
        return self.to_nsec() > (other.to_nsec() if hasattr(other, "to_nsec") else int(other.sec) * 1_000_000_000 + int(other.nanosec))

    def __ge__(self, other: Any) -> bool:
        return self.to_nsec() >= (other.to_nsec() if hasattr(other, "to_nsec") else int(other.sec) * 1_000_000_000 + int(other.nanosec))

    def __eq__(self, other: Any) -> bool:
        if not hasattr(other, "sec") or not hasattr(other, "nanosec"):
            return False
        return self.to_nsec() == int(other.sec) * 1_000_000_000 + int(other.nanosec)


def init_node(
    name: str,
    argv: Any = None,
    anonymous: bool = False,
    log_level: int | None = None,
    disable_rostime: bool = False,
    disable_rosout: bool = False,
    disable_signals: bool = False,
    xmlrpc_port: int = 0,
    tcpros_port: int = 0,
) -> Any:
    del argv, log_level, disable_rostime, disable_rosout, xmlrpc_port, tcpros_port
    return RUNTIME.init_node(name, anonymous=anonymous, disable_signals=disable_signals)


def is_shutdown() -> bool:
    return RUNTIME.is_shutdown()


def signal_shutdown(reason: str = "") -> None:
    RUNTIME.signal_shutdown(reason)


def on_shutdown(hook: Callable[[], None]) -> None:
    RUNTIME.on_shutdown(hook)


def get_rostime() -> Time:
    try:
        node = RUNTIME.ensure_node()
        now_msg = node.get_clock().now().to_msg()
        return Time(int(now_msg.sec), int(now_msg.nanosec))
    except Exception:
        return Time.from_sec(_pytime.time())


def get_time() -> float:
    return get_rostime().to_sec()


def sleep(duration: float | int | Duration) -> None:
    sec = duration.to_sec() if isinstance(duration, Duration) else float(duration)
    if sec <= 0.0:
        return
    if RUNTIME.wait_event(sec):
        raise ROSInterruptException("ROS shutdown during sleep")


def spin() -> None:
    RUNTIME.ensure_node()
    try:
        while not is_shutdown():
            RUNTIME.wait_event(0.2)
    except KeyboardInterrupt:
        signal_shutdown("KeyboardInterrupt")


class Rate:
    """ROS 1 rospy.Rate loop timing helper."""

    def __init__(self, hz: float, reset: bool = False) -> None:
        del reset
        if hz <= 0:
            raise ValueError("Rate frequency must be positive")
        self._period = 1.0 / float(hz)
        self._last = _pytime.monotonic()

    def remaining(self) -> Duration:
        now = _pytime.monotonic()
        rem = self._period - (now - self._last)
        return Duration.from_sec(rem)

    def sleep(self) -> None:
        now = _pytime.monotonic()
        rem = self._period - (now - self._last)
        if rem > 0.0:
            if RUNTIME.wait_event(rem):
                raise ROSInterruptException("ROS shutdown during Rate.sleep")
        self._last = _pytime.monotonic()


class TimerEvent:
    def __init__(self, current_real: Time, last_real: Time | None = None) -> None:
        self.current_real = current_real
        self.current_expected = current_real
        self.last_real = last_real or current_real
        self.last_expected = self.last_real
        self.last_duration = 0.0


class Timer:
    """ROS 1 rospy.Timer wrapper."""

    def __init__(self, period: float | Duration, callback: Callable[[TimerEvent], None], oneshot: bool = False) -> None:
        sec = period.to_sec() if isinstance(period, Duration) else float(period)
        node = RUNTIME.ensure_node()
        self._last: Time | None = None
        self._oneshot = bool(oneshot)
        self._node = node

        def _invoke() -> None:
            now = get_rostime()
            event = TimerEvent(now, self._last)
            self._last = now
            if self._oneshot:
                self.shutdown()
            callback(event)

        self._timer = node.create_timer(sec, _invoke, callback_group=RUNTIME.callback_group)

    def shutdown(self) -> None:
        if self._timer is not None:
            try:
                self._timer.cancel()
                self._node.destroy_timer(self._timer)
            except Exception:
                pass
            self._timer = None


_TOPIC_REMAPS = {
    "/mavlink/to": "/uas1/mavlink_sink",
    "/mavlink/from": "/uas1/mavlink_source",
    "/mavros/mavlink/to": "/uas1/mavlink_sink",
    "/mavros/mavlink/from": "/uas1/mavlink_source",
}

_TRANSIENT_LOCAL_TOPICS = {
    "/aruco_map/map",
    "/aruco_map/image",
    "/led/state",
    "/simple_offboard/state",
    "/simple_offboard/target",
    "/autocalib/status",
    "/tf_static",
}

_SENSOR_DATA_PREFIXES = (
    "/main_camera/",
    "/rangefinder/",
    "/aruco_detect/",
    "/aruco_map/pose",
    "/mavros/",
    "/optical_flow/",
)


_FLIGHT_SENSOR_TOPICS = {
    "/rangefinder/range",
    "/aruco_detect/markers",
    "/aruco_map/pose",
    "/mavros/altitude",
    "/mavros/battery",
    "/mavros/global_position/global",
    "/mavros/imu/data",
    "/mavros/imu/data_raw",
    "/mavros/local_position/pose",
    "/mavros/local_position/velocity_body",
    "/mavros/local_position/velocity_local",
    "/mavros/statustext/recv",
}


def _graph_name(name: str) -> str:
    value = str(name)
    if value.startswith("~"):
        # ROS 1 accepts both ~topic and ~/topic. Include the actual anonymous
        # suffix and namespace, which can differ from the requested node name.
        prefix = RUNTIME.ensure_node().get_fully_qualified_name()
        suffix = value[1:].lstrip("/")
        return f"{prefix}/{suffix}" if suffix else prefix
    return "/" + value.lstrip("/")


def _normalize_topic(name: str) -> str:
    normalized = _graph_name(name)
    return _TOPIC_REMAPS.get(normalized, normalized)


def _normalize_service(name: str) -> str:
    return _graph_name(name)


def _qos_for_publisher(topic: str, queue_size: int, latch: bool):
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

    depth = max(1, int(queue_size or 10))
    return QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=depth,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL if latch else DurabilityPolicy.VOLATILE,
    )


def _qos_for_subscriber(node: Any, topic: str, queue_size: int | None):
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data

    depth = max(1, int(queue_size or 10))
    if topic in _FLIGHT_SENSOR_TOPICS:
        return QoSProfile(
            depth=depth if queue_size else qos_profile_sensor_data.depth,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
    try:
        pubs = node.get_publishers_info_by_topic(topic)
        if pubs:
            offer = pubs[0].qos_profile
            reliability = (
                ReliabilityPolicy.BEST_EFFORT
                if offer.reliability == ReliabilityPolicy.BEST_EFFORT
                else ReliabilityPolicy.RELIABLE
            )
            durability = (
                DurabilityPolicy.TRANSIENT_LOCAL
                if offer.durability == DurabilityPolicy.TRANSIENT_LOCAL
                else DurabilityPolicy.VOLATILE
            )
            return QoSProfile(
                history=HistoryPolicy.KEEP_LAST,
                depth=depth,
                reliability=reliability,
                durability=durability,
            )
    except Exception:
        pass

    if topic in _TRANSIENT_LOCAL_TOPICS:
        return QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
    if topic.startswith(_SENSOR_DATA_PREFIXES):
        # The broad MAVROS prefix also covers control topics. Keep its fallback
        # unchanged. Known MAVROS sensors already use _FLIGHT_SENSOR_TOPICS.
        if not queue_size or topic.startswith("/mavros/"):
            return qos_profile_sensor_data
        return QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=depth,
            reliability=qos_profile_sensor_data.reliability,
            durability=qos_profile_sensor_data.durability,
        )
    return QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=depth,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.VOLATILE,
    )


class Publisher:
    """ROS 1 rospy.Publisher over rclpy."""

    def __init__(
        self,
        name: str,
        data_class: type,
        subscriber_listener: Any = None,
        tcp_nodelay: bool = False,
        latch: bool = False,
        headers: Any = None,
        queue_size: int = 10,
    ) -> None:
        del subscriber_listener, tcp_nodelay, headers
        self.name = _normalize_topic(name)
        self.data_class = data_class
        self._node = RUNTIME.ensure_node()
        qos = _qos_for_publisher(self.name, queue_size, latch)
        self._pub = self._node.create_publisher(data_class, self.name, qos)

    def publish(self, *args: Any, **kwargs: Any) -> None:
        if len(args) == 1 and not kwargs and isinstance(args[0], self.data_class):
            msg = args[0]
        else:
            msg = populate_ros_message(self.data_class(), *args, **kwargs)
        self._pub.publish(msg)

    def get_num_connections(self) -> int:
        return int(self._pub.get_subscription_count())

    def unregister(self) -> None:
        if self._pub is not None:
            try:
                self._node.destroy_publisher(self._pub)
            except Exception:
                pass
            self._pub = None


class Subscriber:
    """ROS 1 rospy.Subscriber over rclpy with automatic QoS matching."""

    def __init__(
        self,
        name: str,
        data_class: type,
        callback: Callable[..., None] | None = None,
        callback_args: Any = None,
        queue_size: int | None = None,
        buff_size: int = 65536,
        tcp_nodelay: bool = False,
    ) -> None:
        del buff_size, tcp_nodelay
        self.name = _normalize_topic(name)
        self.data_class = data_class
        self._node = RUNTIME.ensure_node()
        qos = _qos_for_subscriber(self._node, self.name, queue_size)

        def _dispatch(msg: Any) -> None:
            if callback is None:
                return
            if callback_args is not None:
                callback(msg, callback_args)
            else:
                callback(msg)

        self._sub = self._node.create_subscription(
            data_class,
            self.name,
            _dispatch,
            qos,
            callback_group=RUNTIME.callback_group,
        )

    def unregister(self) -> None:
        if self._sub is not None:
            try:
                self._node.destroy_subscription(self._sub)
            except Exception:
                pass
            self._sub = None


class _CompatParamValue:
    def __init__(self, integer: int = 0, real: float = 0.0) -> None:
        self.integer = int(integer)
        self.real = float(real)


class _CompatParamResponse:
    def __init__(self, success: bool, integer: int = 0, real: float = 0.0) -> None:
        self.success = bool(success)
        self.value = _CompatParamValue(integer=integer, real=real)


def _wait_deadline(timeout: float | Duration | None) -> float | None:
    if timeout is None:
        return None
    sec = timeout.to_sec() if isinstance(timeout, Duration) else float(timeout)
    if not math.isfinite(sec):
        raise ValueError("Timeout must be finite or None")
    return _pytime.monotonic() + sec


def _wait_for_service(name: str, ready: Callable[[], bool], timeout: float | Duration | None) -> None:
    deadline = _wait_deadline(timeout)
    while not is_shutdown():
        if ready():
            return
        remaining = 0.05 if deadline is None else deadline - _pytime.monotonic()
        if remaining <= 0.0:
            raise ROSException(f"timeout exceeded while waiting for service {name}")
        RUNTIME.wait_event(min(remaining, 0.05))
    raise ROSInterruptException(f"ROS shutdown while waiting for service {name}")


class ServiceProxy:
    """ROS 1 rospy.ServiceProxy over rclpy with numeric coercion & MAVROS 2 param bridging."""

    def __init__(
        self,
        name: str,
        service_class: Any,
        persistent: bool = False,
        headers: Any = None,
    ) -> None:
        del persistent, headers
        self.resolved_name = _normalize_service(name)
        self.service_class = service_class
        if is_shutdown():
            raise ROSInterruptException(f"ROS shutdown before calling [{self.resolved_name}]")
        self._node = RUNTIME.ensure_node()
        self._client: Any = None
        self._mode = "standard"

        if self.resolved_name == "/mavros/param/get":
            from rcl_interfaces.srv import GetParameters
            self._mode = "mavros_param_get"
            self._client = self._node.create_client(
                GetParameters, "/mavros/param/get_parameters", callback_group=RUNTIME.callback_group
            )
        elif self.resolved_name == "/mavros/param/set":
            from mavros_msgs.srv import ParamSetV2
            self._mode = "mavros_param_set"
            self._client = self._node.create_client(
                ParamSetV2, "/mavros/param/set", callback_group=RUNTIME.callback_group
            )
        else:
            self._client = self._node.create_client(
                service_class, self.resolved_name, callback_group=RUNTIME.callback_group
            )

    def wait_for_service(self, timeout: float | Duration | None = None) -> None:
        _wait_for_service(self.resolved_name, self._client.service_is_ready, timeout)

    def _call_future(self, request: Any, timeout: float = 15.0, *, deadline: float | None = None) -> Any:
        client = self._client
        if deadline is None:
            deadline = _pytime.monotonic() + timeout
        if _pytime.monotonic() >= deadline:
            raise ServiceException(f"service [{self.resolved_name}] call timed out before submission")
        discovery_deadline = min(deadline, _pytime.monotonic() + 5.0)
        while not is_shutdown() and not client.service_is_ready():
            remaining = discovery_deadline - _pytime.monotonic()
            if remaining <= 0.0:
                raise ServiceException(f"service [{self.resolved_name}] unavailable")
            RUNTIME.wait_event(min(remaining, 0.05))
        if is_shutdown():
            raise ROSInterruptException(f"ROS shutdown before calling [{self.resolved_name}]")
        if _pytime.monotonic() >= discovery_deadline:
            raise ServiceException(f"service [{self.resolved_name}] call timed out before submission")
        future = client.call_async(request)
        done = threading.Event()
        future.add_done_callback(lambda _f: done.set())
        try:
            with RUNTIME.wake_on_shutdown(done):
                while not future.done():
                    if is_shutdown():
                        raise ROSInterruptException(
                            f"ROS shutdown while calling [{self.resolved_name}]")
                    remaining = deadline - _pytime.monotonic()
                    if remaining <= 0.0:
                        raise ServiceException(f"service [{self.resolved_name}] call timed out")
                    done.wait(min(remaining, 0.05))
        finally:
            if not future.done():
                client.remove_pending_request(future)
                future.cancel()
        exc = future.exception()
        if exc is not None:
            raise ServiceException(str(exc)) from exc
        # A ready future bypasses the wait loop, including when completion
        # raced with a timeout or shutdown. The server may have acted already.
        response = future.result()
        if is_shutdown():
            raise ROSInterruptException(f"ROS shutdown while calling [{self.resolved_name}]")
        if _pytime.monotonic() >= deadline:
            raise ServiceException(f"service [{self.resolved_name}] call timed out (late response)")
        return response

    def call(self, *args: Any, **kwargs: Any) -> Any:
        return self.call_with_timeout(15.0, *args, **kwargs)

    def call_with_timeout(self, timeout_sec: float, /, *args: Any, **kwargs: Any) -> Any:
        """Use one monotonic budget for request creation, discovery and the reply."""
        if not math.isfinite(timeout_sec) or timeout_sec <= 0.0:
            raise ValueError("Service timeout must be finite and positive")
        deadline = _pytime.monotonic() + timeout_sec
        if self._mode == "mavros_param_get":
            from rcl_interfaces.msg import ParameterType
            from rcl_interfaces.srv import GetParameters

            param_id = kwargs.get("param_id") or (args[0] if args else "")
            req = GetParameters.Request(names=[str(param_id)])
            res = self._call_future(req, deadline=deadline)
            if not res.values:
                return _CompatParamResponse(False)
            val = res.values[0]
            if val.type == ParameterType.PARAMETER_INTEGER:
                return _CompatParamResponse(True, integer=val.integer_value, real=float(val.integer_value))
            if val.type == ParameterType.PARAMETER_DOUBLE:
                return _CompatParamResponse(True, integer=int(val.double_value), real=val.double_value)
            return _CompatParamResponse(False)

        if self._mode == "mavros_param_set":
            from mavros_msgs.srv import ParamSetV2
            from rcl_interfaces.msg import ParameterType

            param_id = kwargs.get("param_id") or (args[0] if len(args) >= 1 else "")
            raw_val = kwargs.get("value") if "value" in kwargs else (args[1] if len(args) >= 2 else None)
            req = ParamSetV2.Request(param_id=str(param_id))
            if hasattr(raw_val, "integer") and hasattr(raw_val, "real"):
                if float(raw_val.real) != 0.0 and int(raw_val.integer) == 0:
                    req.value.type = ParameterType.PARAMETER_DOUBLE
                    req.value.double_value = float(raw_val.real)
                else:
                    req.value.type = ParameterType.PARAMETER_INTEGER
                    req.value.integer_value = int(raw_val.integer)
            elif isinstance(raw_val, float):
                req.value.type = ParameterType.PARAMETER_DOUBLE
                req.value.double_value = raw_val
            else:
                req.value.type = ParameterType.PARAMETER_INTEGER
                req.value.integer_value = int(raw_val or 0)
            res = self._call_future(req, deadline=deadline)
            return _CompatParamResponse(
                bool(res.success),
                integer=int(getattr(res.value, "integer_value", 0)),
                real=float(getattr(res.value, "double_value", 0.0)),
            )

        req_cls = self.service_class.Request
        if len(args) == 1 and not kwargs and isinstance(args[0], req_cls):
            request = args[0]
        else:
            request = populate_ros_message(req_cls(), *args, **kwargs)
        return self._call_future(request, deadline=deadline)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.call(*args, **kwargs)

    def close(self) -> None:
        if self._client is not None:
            try:
                self._node.destroy_client(self._client)
            except Exception:
                pass
            self._client = None


class Service:
    """ROS 1 rospy.Service server wrapper over rclpy."""

    def __init__(self, name: str, service_class: Any, handler: Callable[[Any], Any]) -> None:
        self.resolved_name = _normalize_service(name)
        self.service_class = service_class
        self._node = RUNTIME.ensure_node()

        def _handle(request: Any, response: Any) -> Any:
            result = handler(request)
            if result is None:
                return response
            if isinstance(result, type(response)):
                return result
            if isinstance(result, dict):
                return populate_ros_message(response, **result)
            if isinstance(result, (tuple, list)):
                return populate_ros_message(response, *result)
            return result

        self._srv = self._node.create_service(
            service_class,
            self.resolved_name,
            _handle,
            callback_group=RUNTIME.callback_group,
        )

    def shutdown(self, _reason: str = "") -> None:
        if self._srv is not None:
            try:
                self._node.destroy_service(self._srv)
            except Exception:
                pass
            self._srv = None


def wait_for_service(service: str, timeout: float | Duration | None = None) -> None:
    resolved = _normalize_service(service)

    def ready() -> bool:
        node = RUNTIME.ensure_node()
        names = {name for name, _types in node.get_service_names_and_types()}
        return resolved in names or (resolved == "/mavros/param/get" and "/mavros/param/get_parameters" in names)

    _wait_for_service(resolved, ready, timeout)


def wait_for_message(topic: str, topic_type: type, timeout: float | Duration | None = None) -> Any:
    if is_shutdown():
        raise ROSInterruptException(f"ROS shutdown while waiting for message on {topic}")
    deadline = _wait_deadline(timeout)
    event = threading.Event()
    box: list[Any] = []

    def _cb(msg: Any) -> None:
        if not box:
            box.append(msg)
            event.set()

    sub = Subscriber(topic, topic_type, _cb)
    try:
        with RUNTIME.wake_on_shutdown(event):
            while not is_shutdown():
                if box:
                    return box[0]
                remaining = 0.05 if deadline is None else deadline - _pytime.monotonic()
                if remaining <= 0.0:
                    raise ROSException(f"timeout exceeded while waiting for message on topic {topic}")
                event.wait(min(remaining, 0.05))
        raise ROSInterruptException(f"ROS shutdown while waiting for message on {topic}")
    finally:
        sub.unregister()


def _format_log(msg: Any, *args: Any) -> str:
    return (str(msg) % args) if args else str(msg)


def logdebug(msg: Any, *args: Any) -> None:
    text = _format_log(msg, *args)
    if RUNTIME._node is not None:
        RUNTIME._node.get_logger().debug(text)
    else:
        LOG.debug(text)


def loginfo(msg: Any, *args: Any) -> None:
    text = _format_log(msg, *args)
    if RUNTIME._node is not None:
        RUNTIME._node.get_logger().info(text)
    else:
        LOG.info(text)


def logwarn(msg: Any, *args: Any) -> None:
    text = _format_log(msg, *args)
    if RUNTIME._node is not None:
        RUNTIME._node.get_logger().warning(text)
    else:
        LOG.warning(text)


def logerr(msg: Any, *args: Any) -> None:
    text = _format_log(msg, *args)
    if RUNTIME._node is not None:
        RUNTIME._node.get_logger().error(text)
    else:
        LOG.error(text)


def logfatal(msg: Any, *args: Any) -> None:
    text = _format_log(msg, *args)
    if RUNTIME._node is not None:
        RUNTIME._node.get_logger().fatal(text)
    else:
        LOG.critical(text)


_THROTTLE_STATE: dict[tuple[str, str], float] = {}


def _log_throttled(level_fn: Callable[[str], None], key: str, period: float, msg: Any, *args: Any) -> None:
    now = _pytime.monotonic()
    text = _format_log(msg, *args)
    slot = (key, text)
    if now - _THROTTLE_STATE.get(slot, -math.inf) >= float(period):
        _THROTTLE_STATE[slot] = now
        level_fn(text)


def loginfo_throttle(period: float, msg: Any, *args: Any) -> None:
    _log_throttled(loginfo, "info", period, msg, *args)


def logwarn_throttle(period: float, msg: Any, *args: Any) -> None:
    _log_throttled(logwarn, "warn", period, msg, *args)


def logerr_throttle(period: float, msg: Any, *args: Any) -> None:
    _log_throttled(logerr, "err", period, msg, *args)


def get_param(param_name: str, default: Any = ...):
    return RUNTIME.get_param(param_name, default)


def set_param(param_name: str, param_value: Any) -> None:
    RUNTIME.set_param(param_name, param_value)


def has_param(param_name: str) -> bool:
    return RUNTIME.has_param(param_name)


def delete_param(param_name: str) -> None:
    RUNTIME.delete_param(param_name)


__all__ = [
    "DEBUG",
    "INFO",
    "WARN",
    "ERROR",
    "FATAL",
    "Duration",
    "Publisher",
    "ROSException",
    "ROSInterruptException",
    "ROSSerializationException",
    "Rate",
    "Service",
    "ServiceException",
    "ServiceProxy",
    "Subscriber",
    "Time",
    "Timer",
    "TimerEvent",
    "delete_param",
    "get_param",
    "get_rostime",
    "get_time",
    "has_param",
    "init_node",
    "is_shutdown",
    "logdebug",
    "logerr",
    "logerr_throttle",
    "logfatal",
    "loginfo",
    "loginfo_throttle",
    "logwarn",
    "logwarn_throttle",
    "on_shutdown",
    "set_param",
    "signal_shutdown",
    "sleep",
    "spin",
    "wait_for_message",
    "wait_for_service",
]
