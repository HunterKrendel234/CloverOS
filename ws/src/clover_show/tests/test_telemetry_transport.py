"""Exercise the Show reader and periodic sampler with in-memory streams only."""

from itertools import count
import queue
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from clover_show.protocol import StreamDecoder, create_action_message, create_request

if __package__:
    from . import test_show_runtime as runtime
else:
    import test_show_runtime as runtime


class MemoryStream:
    def __init__(self):
        self.incoming = queue.Queue()
        self.outgoing = queue.Queue()
        self.reading = threading.Event()
        self.closed = threading.Event()

    def recv(self, _size):
        self.reading.set()
        try:
            return self.incoming.get(timeout=0.25)
        except queue.Empty:
            raise TimeoutError from None

    def sendall(self, packet):
        (message,) = StreamDecoder().feed(packet)
        self.outgoing.put((time.monotonic(), *message))

    def shutdown(self, _how):
        self.incoming.put(b"")

    def close(self):
        self.closed.set()


class TelemetryTransportTests(unittest.TestCase):
    def setUp(self):
        # Use the same ROS doubles and synthetic configuration as the adapter tests.
        fixture = runtime.RuntimeTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.client_module = fixture.client_module
        self.node = fixture.node
        self.network = self.node.network
        self.network.client_id = "synthetic"
        self.node.config.merge({"TELEMETRY": {"transmit": True, "frequency": 10.0}})
        self.entered = threading.Event()
        self.release = threading.Event()
        self.stream = MemoryStream()

    def start(self, *others):
        streams = iter((self.stream, *others))
        for name, function in (("_connect", lambda: next(streams, None)), ("_discover", lambda: None)):
            patcher = patch.object(self.network, name, function)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(self.network.stop)
        self.addCleanup(self.release.set)
        self.network.start()

    def delayed_sample(self):
        if not self.entered.is_set():
            self.entered.set()
            self.release.wait(5.0)
            return {"sample": "first"}
        return {"sample": "next"}

    def test_registration_during_background_sample(self):
        self.node.telemetry = self.delayed_sample
        self.start()
        self.assertTrue(self.entered.wait(2.0), "Periodic telemetry was not attempted")
        self.stream.incoming.put(create_request("id", "0042"))
        try:
            _, header, content = self.stream.outgoing.get(timeout=1.0)
        except queue.Empty:
            self.fail("Background telemetry blocked the registration response")
        self.assertEqual((header["message-type"], header["requested_value"], header["request_id"]),
                         ("response", "id", "0042"))
        self.assertEqual(content, {"value": "synthetic"})

    def test_idle_reader_does_not_limit_periodic_rate(self):
        self.node.telemetry = lambda: {"sample": "idle"}
        self.start()
        times = []
        for _ in range(6):
            when, header, content = self.stream.outgoing.get(timeout=2.0)
            times.append(when)
            self.assertEqual((header["message-type"], header["action"]), ("message", "telemetry"))
            self.assertEqual(content["kwargs"]["value"], {"sample": "idle"})
        # Five intervals at 10 Hz. Allow scheduling jitter but reject the 250 ms receive timeout.
        self.assertGreaterEqual(times[-1] - times[0], 0.4)
        self.assertLess(times[-1] - times[0], 1.0)

    def test_old_sample_cannot_cross_reconnect(self):
        self.node.telemetry = self.delayed_sample
        second = MemoryStream()
        self.start(second)
        self.assertTrue(self.entered.wait(2.0))
        self.stream.incoming.put(b"")
        self.assertTrue(second.reading.wait(2.0))
        self.release.set()
        _, header, content = second.outgoing.get(timeout=2.0)
        self.assertEqual(header["action"], "telemetry")
        self.assertEqual(content["kwargs"]["value"], {"sample": "next"})
        self.assertTrue(self.stream.closed.is_set())
        self.assertTrue(self.stream.outgoing.empty())

    def test_disconnect_discards_buffered_request(self):
        self.node.config.set("TELEMETRY", "transmit", False)
        second = MemoryStream()
        # Both requests arrive in a single recv. The first reply closes this stream.
        self.stream.incoming.put(create_request("id", "first") + create_request("id", "buffered"))
        with patch.object(self.network, "_request", wraps=self.network._request) as dispatch, \
                patch.object(self.stream, "sendall", side_effect=OSError("Synthetic write failure")) as send:
            self.start(second)
            # The same reader can reach the next recv only after leaving the old batch.
            self.assertTrue(second.reading.wait(2.0), "Reader did not reconnect")
            self.assertTrue(self.stream.closed.is_set())
            ids = [call.args[1]["request_id"] for call in dispatch.call_args_list]
            if "buffered" in ids:
                self.fail("Reader dispatched a buffered request after disconnect")
            self.assertEqual(ids, ["first"])
            send.assert_called_once()
            (reply,) = StreamDecoder().feed(send.call_args.args[0])
            self.assertEqual((reply[0]["message-type"], reply[0]["request_id"]), ("response", "first"))

            second.incoming.put(create_request("id", "fresh"))
            _, header, content = second.outgoing.get(timeout=2.0)
            self.assertEqual((header["requested_value"], header["request_id"]), ("id", "fresh"))
            self.assertEqual(content, {"value": "synthetic"})

    def test_explicit_telemetry_supersedes_a_sample_being_encoded(self):
        samples = count(1)
        self.node.telemetry = lambda: {"sample": next(samples)}

        def encode(action, args=(), kwargs=None):
            if action == "telemetry" and kwargs["value"]["sample"] == 1:
                # The sensor cache is no longer locked. The reader can obtain a newer reply.
                self.entered.set()
                self.release.wait(5.0)
            return create_action_message(action, args=args, kwargs=kwargs)

        patcher = patch.object(self.client_module, "create_action_message", encode)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.start()
        self.assertTrue(self.entered.wait(2.0))
        self.stream.incoming.put(create_request("telemetry", "newest"))
        _, header, content = self.stream.outgoing.get(timeout=2.0)
        self.assertEqual((header["message-type"], header["request_id"]), ("response", "newest"))
        self.assertEqual(content["value"]["sample"], 2)
        self.release.set()
        _, header, content = self.stream.outgoing.get(timeout=2.0)
        self.assertEqual(header["action"], "telemetry")
        self.assertEqual(content["kwargs"]["value"]["sample"], 3,
                         "An older background sample followed an explicit telemetry response")

    def test_config_reload_never_publishes_a_partial_snapshot(self):
        self.node.config.set("TELEMETRY", "transmit", False)
        previous = self.node.animation
        reload_config = self.network._config_changed
        wait = self.network._connection.wait
        checked = threading.Event()

        def pause_reload():
            # The new settings are visible, but the matching animation is not installed yet.
            with self.network._connection:
                self.entered.set()
                self.network._connection.notify_all()
            self.release.wait(5.0)
            reload_config()

        def observe_wait(timeout=None):
            # Synchronize with a complete sampler pass while the reader is still in the reload.
            if self.entered.is_set() and not self.release.is_set():
                checked.set()
            return wait(timeout)

        self.network._config_changed = pause_reload
        self.network._connection.wait = observe_wait
        self.node.telemetry = lambda: {"sample": "partial" if self.node.animation is previous else "ready"}
        self.start()
        self.stream.incoming.put(create_action_message("config", kwargs={
            "mode": "modify", "config": {"TELEMETRY": {"transmit": True}},
        }))
        self.assertTrue(self.entered.wait(2.0))
        self.assertTrue(self.node.config.telemetry_transmit)
        self.assertTrue(checked.wait(2.0), "Sampler did not check the pending configuration")
        self.release.set()
        _, header, content = self.stream.outgoing.get(timeout=2.0)
        self.assertEqual(header["action"], "telemetry")
        self.assertEqual(content["kwargs"]["value"]["sample"], "ready",
                         "Background telemetry exposed a partially applied configuration")

    def test_new_connection_refreshes_sensor_cache(self):
        state = SimpleNamespace(armed=False, system_status=3, mode="synthetic")
        self.node.connected_state = lambda: state
        self.node.control.get_telemetry = lambda _frame: None
        self.node.control.get_params = lambda *_names: [None] * 3
        self.node.selfcheck = lambda: []
        readings = iter(("before", "after"))
        self.node.calibration_status = lambda: next(readings)
        second = MemoryStream()
        self.start(second)
        for expected in ("before", "before"):
            _, _, content = self.stream.outgoing.get(timeout=2.0)
            self.assertEqual(content["kwargs"]["value"]["calibration_status"], expected)
        self.stream.incoming.put(b"")
        _, _, content = second.outgoing.get(timeout=2.0)
        self.assertEqual(content["kwargs"]["value"]["calibration_status"], "after")

    def test_writes_are_serialized(self):
        self.node.telemetry = lambda: {"sample": "pending"}
        self.node.config.set("TELEMETRY", "frequency", 0.1)
        sending = threading.Event()
        original_send = self.network._send

        def watch_send(packet, **kwargs):
            if StreamDecoder().feed(packet)[0][0]["message-type"] == "response":
                sending.set()
            original_send(packet, **kwargs)

        def slow_write(packet):
            if not self.entered.is_set():
                self.entered.set()
                self.release.wait(5.0)
            MemoryStream.sendall(self.stream, packet)

        self.network._send = watch_send
        self.stream.sendall = slow_write
        self.start()
        self.assertTrue(self.entered.wait(2.0))
        self.stream.incoming.put(create_request("id", 7))
        self.assertTrue(sending.wait(2.0))
        with self.assertRaises(queue.Empty):
            self.stream.outgoing.get(timeout=0.1)
        self.release.set()
        kinds = [self.stream.outgoing.get(timeout=2.0)[1]["message-type"] for _ in range(2)]
        self.assertEqual(kinds, ["message", "response"])

    def test_stop_discards_in_flight_sample_and_joins_worker(self):
        self.node.telemetry = self.delayed_sample
        self.start()
        self.assertTrue(self.entered.wait(2.0))
        stopper = threading.Thread(target=self.network.stop, daemon=True)
        stopper.start()
        self.assertTrue(self.stream.closed.wait(2.0))
        self.release.set()
        stopper.join(2.0)
        self.assertFalse(stopper.is_alive())
        self.assertFalse(self.network._telemetry_thread.is_alive())
        self.assertTrue(self.stream.outgoing.empty())
