"""Wire format of the FL data plane: 4-byte big-endian length + an .npz archive (no pickle).

Every message has a string field "type": hello | session | round | update | stop.
Weights travel as arrays w0, w1, ... (float32), exactly like the research testbed.
"""
import io
import struct

import numpy as np


def send(sock, type, **arrays):
    buf = io.BytesIO()
    np.savez(buf, type=np.array(type), **arrays)
    msg = struct.pack("!I", buf.tell()) + buf.getvalue()
    sock.sendall(msg)
    return len(msg)


def _exact(sock, n):
    out = bytearray()
    while len(out) < n:
        chunk = sock.recv(n - len(out))
        if not chunk:
            raise ConnectionError("peer closed the connection")
        out += chunk
    return bytes(out)


def recv(sock, max_bytes=16 * 1024 * 1024):
    n = struct.unpack("!I", _exact(sock, 4))[0]
    if n > max_bytes:
        raise ConnectionError(f"message too large ({n} bytes)")
    with np.load(io.BytesIO(_exact(sock, n)), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}, n + 4


def pack(w):
    return {f"w{i}": a for i, a in enumerate(w)}


def weights(msg):
    return [msg[f"w{i}"] for i in range(sum(k.startswith("w") and k[1:].isdigit() for k in msg))]
