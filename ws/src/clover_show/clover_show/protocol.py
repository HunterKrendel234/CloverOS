"""Wire-compatible framing and discovery helpers for the original Show server."""

from __future__ import annotations

import json
import struct
import sys
from collections import OrderedDict
from typing import Any


MAX_HEADER_BYTES = 65535
MAX_CONTENT_BYTES = 64 * 1024 * 1024


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False).encode("utf-8")


def create_message(
    content: bytes,
    content_type: str,
    message_type: str,
    additional_headers: dict[str, Any] | None = None,
) -> bytes:
    """Build a Clover Show message (2-byte BE header size + JSON + payload)."""
    header: dict[str, Any] = {
        "byteorder": sys.byteorder,
        "content-type": content_type,
        "content-encoding": "utf-8",
        "content-length": len(content),
        "message-type": message_type,
    }
    if additional_headers:
        header.update(additional_headers)
    encoded_header = _json_bytes(header)
    if len(encoded_header) > MAX_HEADER_BYTES:
        raise ValueError("Clever Show message header is too large")
    return struct.pack(">H", len(encoded_header)) + encoded_header + content


def create_json_message(contents: Any, additional_headers: dict[str, Any] | None = None) -> bytes:
    return create_message(_json_bytes(contents), "json", "message", additional_headers)


def create_action_message(action: str, args: tuple[Any, ...] | list[Any] = (),
                          kwargs: dict[str, Any] | None = None) -> bytes:
    return create_json_message({"args": args, "kwargs": kwargs or {}}, {"action": action})


def create_request(requested_value: str, request_id: str | int, args: tuple[Any, ...] | list[Any] = (),
                   kwargs: dict[str, Any] | None = None) -> bytes:
    contents = {
        "requested_value": requested_value,
        "request_id": request_id,
        "args": args,
        "kwargs": kwargs or {},
    }
    return create_message(_json_bytes(contents), "json", "request")


def create_response(requested_value: str, request_id: str | int, value: Any,
                    filetransfer: bool = False) -> bytes:
    headers = {"requested_value": requested_value, "request_id": request_id}
    contents = value if filetransfer else _json_bytes({"value": value})
    return create_message(contents, "binary" if filetransfer else "json", "response", headers)


def decode_datagram(data: bytes) -> tuple[dict[str, Any], Any] | None:
    """Decode a complete UDP packet; malformed packets are ignored by discovery."""
    if len(data) < 2:
        return None
    header_len = struct.unpack(">H", data[:2])[0]
    if header_len > MAX_HEADER_BYTES or len(data) < 2 + header_len:
        return None
    try:
        header = json.loads(data[2:2 + header_len].decode("utf-8"), object_pairs_hook=OrderedDict)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    content = data[2 + header_len:]
    if not isinstance(header, dict) or len(content) != header.get("content-length"):
        return None
    try:
        decoded = json.loads(content.decode(header.get("content-encoding", "utf-8"))) \
            if header.get("content-type") == "json" else content
    except (UnicodeDecodeError, json.JSONDecodeError, LookupError, TypeError):
        return None
    return header, decoded


def discovery_endpoint(data: bytes) -> tuple[str, int] | None:
    """Return host/port only for the server's documented ``server_ip`` action."""
    decoded = decode_datagram(data)
    if decoded is None:
        return None
    header, content = decoded
    if header.get("message-type") != "message" or header.get("action") != "server_ip":
        return None
    try:
        kwargs = content["kwargs"]
        host = kwargs["host"]
        port = int(kwargs["port"])
        if not isinstance(host, str) or not host.strip() or not 1 <= port <= 65535:
            return None
        return host, port
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


class StreamDecoder:
    """Incremental TCP decoder matching MessageManager's length-prefixed format."""

    _required_headers = ("byteorder", "content-length", "content-type", "content-encoding", "message-type")

    def __init__(self) -> None:
        self._buffer = bytearray()

    def feed(self, data: bytes) -> list[tuple[dict[str, Any], Any]]:
        self._buffer.extend(data)
        decoded: list[tuple[dict[str, Any], Any]] = []
        while True:
            if len(self._buffer) < 2:
                break
            header_len = struct.unpack(">H", self._buffer[:2])[0]
            if not header_len or header_len > MAX_HEADER_BYTES:
                raise ValueError("Invalid Clever Show header length")
            if len(self._buffer) < 2 + header_len:
                break
            try:
                header = json.loads(bytes(self._buffer[2:2 + header_len]).decode("utf-8"),
                                    object_pairs_hook=OrderedDict)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError("Invalid Clever Show JSON header") from exc
            if not isinstance(header, dict) or any(key not in header for key in self._required_headers):
                raise ValueError("Clever Show header is missing required keys")
            content_len = header["content-length"]
            if not isinstance(content_len, int) or content_len < 0 or content_len > MAX_CONTENT_BYTES:
                raise ValueError("Invalid Clever Show content length")
            message_len = 2 + header_len + content_len
            if len(self._buffer) < message_len:
                break
            payload = bytes(self._buffer[2 + header_len:message_len])
            del self._buffer[:message_len]
            if header["content-type"] == "json":
                try:
                    content = json.loads(payload.decode(header["content-encoding"]),
                                         object_pairs_hook=OrderedDict)
                except (UnicodeDecodeError, json.JSONDecodeError, LookupError, TypeError) as exc:
                    raise ValueError("Invalid Clever Show JSON content") from exc
            else:
                content = payload
            decoded.append((header, content))
        return decoded
