"""Wire format between the laptop and the edge server: length-prefixed JSON, plus optional raw bytes.

A message is a 4-byte big-endian header length, the JSON header, then `header["blob"]` raw bytes if the
header has that key (camera frames travel as JPEG bytes, never as JSON). JSON only, so a message can
never run code on the receiver.
"""

from __future__ import annotations

import json
import socket
import struct

import numpy as np

DEFAULT_PORT = 7101
MAX_HEADER_BYTES = 1 << 20
MAX_BLOB_BYTES = 64 << 20


class ProtocolError(ConnectionError):
    pass


def jsonable(o):
    """numpy arrays/scalars and tuples to plain JSON types (recursively)."""
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    return o


def send_msg(sock: socket.socket, header: dict, blob: bytes | None = None) -> None:
    if blob is not None:
        header = {**header, "blob": len(blob)}
    data = json.dumps(jsonable(header), allow_nan=True).encode()
    sock.sendall(struct.pack(">I", len(data)) + data + (blob or b""))


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(n - len(buf), 1 << 20))
        if not chunk:
            raise ProtocolError("connection closed")
        buf += chunk
    return bytes(buf)


def recv_msg(sock: socket.socket) -> tuple[dict, bytes | None]:
    (n,) = struct.unpack(">I", _recv_exact(sock, 4))
    if n > MAX_HEADER_BYTES:
        raise ProtocolError(f"header of {n} bytes is too large")
    header = json.loads(_recv_exact(sock, n))
    if not isinstance(header, dict):
        raise ProtocolError("header is not a JSON object")
    blob = None
    if "blob" in header:
        size = int(header.pop("blob"))
        if not 0 <= size <= MAX_BLOB_BYTES:
            raise ProtocolError(f"blob of {size} bytes is out of range")
        blob = _recv_exact(sock, size)
    return header, blob
