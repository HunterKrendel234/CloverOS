"""Shared thread-safe ROS 2 Node + background MultiThreadedExecutor for ROS 1 compat APIs."""

from __future__ import annotations

import atexit
import os
import re
import signal
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Callable


class _CompatRuntime:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._node: Any = None
        self._executor: Any = None
        self._spin_thread: threading.Thread | None = None
        self._callback_group: Any = None
        self._shutdown_event = threading.Event()
        self._shutdown_hooks: list[Callable[[], None]] = []
        self._shutdown_waiters: set[threading.Event] = set()
        self._signals_installed = False
        self._initialized_name: str | None = None
        self._params: dict[str, Any] = {}
        self._pending_private: dict[str, Any] = {}
        self._param_prefix: str | None = None
        self._param_node: Any = None
        self._atexit_registered = False

    @staticmethod
    def _sanitize_node_name(name: str, anonymous: bool = False) -> str:
        clean = re.sub(r"[^a-zA-Z0-9_]", "_", str(name or "clover_compat_node").strip("/"))
        if not clean or clean[0].isdigit():
            clean = "node_" + clean
        if anonymous:
            clean = f"{clean}_{os.getpid()}_{int(time.time() * 1000) % 100000}"
        return clean

    def init_node(
        self,
        name: str = "clover_compat",
        *,
        anonymous: bool = False,
        disable_signals: bool = False,
    ) -> Any:
        import rclpy
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.node import Node

        with self._lock:
            if self._node is not None and not self._shutdown_event.is_set():
                return self._node

            if not rclpy.ok():
                rclpy.init(args=None)

            node_name = self._sanitize_node_name(name, anonymous=anonymous)
            self._initialized_name = node_name
            self._callback_group = ReentrantCallbackGroup()
            self._node = Node(node_name)
            self._param_prefix = self._node.get_fully_qualified_name()
            self._param_node = self._node
            self._executor = MultiThreadedExecutor(num_threads=4)
            self._executor.add_node(self._node)
            self._shutdown_event.clear()
            self._spin_thread = threading.Thread(
                target=self._spin_loop,
                args=(self._executor, self._node),
                name=f"clover-compat-{node_name}",
                daemon=True,
            )
            self._spin_thread.start()

            if not disable_signals and not self._signals_installed:
                self._install_signal_handlers()
            if not self._atexit_registered:
                atexit.register(self.shutdown)
                self._atexit_registered = True
            if self._pending_private:
                # Bind pre-init values once, after namespace and name remapping.
                prefix = self._param_prefix
                for suffix, value in self._pending_private.items():
                    self._params.setdefault(f"{prefix}/{suffix}" if suffix else prefix, value)
                self._pending_private.clear()
            return self._node

    def _spin_loop(self, executor: Any, node: Any) -> None:
        import rclpy

        try:
            while executor is self._executor and not self._shutdown_event.is_set() and rclpy.ok():
                try:
                    executor.spin_once(timeout_sec=0.05)
                except Exception:
                    if self._shutdown_event.is_set() or not rclpy.ok():
                        break
                    time.sleep(0.05)
        finally:
            with self._lock:
                if self._param_node is node:
                    self._param_node = None
            # Retire only this session, outside the runtime lock. A callback may
            # already be starting a new session while spin_once returns.
            try:
                executor.shutdown(timeout_sec=1.0)
            except Exception:
                pass
            try:
                node.destroy_node()
            except Exception:
                pass

    def _install_signal_handlers(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        self._signals_installed = True
        prev_int = signal.getsignal(signal.SIGINT)
        prev_term = signal.getsignal(signal.SIGTERM)

        def _handle(signum: int, frame: Any) -> None:
            self.signal_shutdown(f"signal {signum}")
            prev = prev_int if signum == signal.SIGINT else prev_term
            if signum == signal.SIGINT:
                raise KeyboardInterrupt
            if callable(prev):
                prev(signum, frame)

        try:
            signal.signal(signal.SIGINT, _handle)
            signal.signal(signal.SIGTERM, _handle)
        except (ValueError, OSError):
            pass

    def ensure_node(self) -> Any:
        with self._lock:
            if self._shutdown_event.is_set():
                # Only an explicit init_node may start a new session.
                from rospy import ROSInterruptException
                raise ROSInterruptException("ROS shutdown")
            if self._node is None:
                return self.init_node("clover_compat", anonymous=True)
            return self._node

    @property
    def callback_group(self) -> Any:
        self.ensure_node()
        return self._callback_group

    def is_shutdown(self) -> bool:
        if self._shutdown_event.is_set():
            return True
        try:
            import rclpy
            if self._node is not None and not rclpy.ok():
                return True
        except ImportError:
            pass
        return False

    def on_shutdown(self, hook: Callable[[], None]) -> None:
        with self._lock:
            self._shutdown_hooks.append(hook)

    def signal_shutdown(self, _reason: str = "") -> None:
        hooks: list[Callable[[], None]] = []
        with self._lock:
            if not self._shutdown_event.is_set():
                self._shutdown_event.set()
                for waiter in self._shutdown_waiters:
                    waiter.set()
                hooks = list(self._shutdown_hooks)
        for hook in hooks:
            try:
                hook()
            except Exception:
                pass

    def shutdown(self) -> None:
        self.signal_shutdown("process exit")
        with self._lock:
            thread = self._spin_thread
            self._executor = None
            self._node = None
            self._param_node = None
            self._param_prefix = None
            self._spin_thread = None

        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.0)
        try:
            import rclpy
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass

    def wait_event(self, timeout_sec: float) -> bool:
        return self._shutdown_event.wait(max(0.0, float(timeout_sec)))

    @contextmanager
    def wake_on_shutdown(self, event: threading.Event) -> Iterator[None]:
        with self._lock:
            self._shutdown_waiters.add(event)
            if self._shutdown_event.is_set():
                event.set()
        try:
            yield
        finally:
            with self._lock:
                self._shutdown_waiters.discard(event)

    def _param_target(self, name: str) -> tuple[dict[str, Any], str, str]:
        """Return local storage, its key and the optional declared ROS 2 name.

        Caller holds _lock. A parameter lookup must never create a node.
        """
        name = str(name)
        prefix = self._param_prefix
        if name.startswith("~"):
            suffix = name[1:].lstrip("/")
            if prefix is None:
                return self._pending_private, suffix, ""
            return self._params, f"{prefix}/{suffix}" if suffix else prefix, suffix
        key = "/" + name.lstrip("/")
        if prefix and key.startswith(f"{prefix}/"):
            return self._params, key, key[len(prefix) + 1:]
        return self._params, key, key.lstrip("/")

    def get_param(self, name: str, default: Any = ...):
        with self._lock:
            values, key, short = self._param_target(name)
            if key in values:
                return values[key]
            node = self._param_node
            if short and node is not None and not self._shutdown_event.is_set() and node.has_parameter(short):
                return node.get_parameter(short).value
        if default is not ...:
            return default
        raise KeyError(name)

    def set_param(self, name: str, value: Any) -> None:
        with self._lock:
            values, key, _ = self._param_target(name)
            values[key] = value

    def has_param(self, name: str) -> bool:
        with self._lock:
            values, key, short = self._param_target(name)
            node = self._param_node
            return key in values or bool(
                short and node is not None and not self._shutdown_event.is_set() and node.has_parameter(short)
            )

    def delete_param(self, name: str) -> None:
        with self._lock:
            values, key, _ = self._param_target(name)
            values.pop(key, None)


RUNTIME = _CompatRuntime()
