"""Lossless IZP1 repacking of the Z stream of a full UHD N17R tile."""
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import struct

from fusion import BUILD

HEADER = 428


@lru_cache(maxsize=1)
def _codec():
    transform = ct.CDLL(str(BUILD / "ipl-hyper.dll")).hyperTranscode
    transform.argtypes = (ct.c_char_p, ct.c_int, ct.c_char_p, ct.c_int, ct.c_void_p, ct.c_int, ct.c_int)
    return transform, (BUILD / "neural/tables.bin").read_bytes()


def _transcode(data, capacity, unpack):
    transform, tables = _codec()
    output = ct.create_string_buffer(capacity)
    n = transform(tables, len(tables), data, len(data), output, capacity, unpack)
    return output[:n]


def squeeze(net: bytes) -> bytes:
    if net[:4] != b"N17R" or len(net) < HEADER:
        return net
    flags, y = struct.unpack_from("<II", net, 4)
    z = flags & 0x3fffff
    if z <= 48 or len(net) != HEADER + z + y:
        return net
    try:
        body = _transcode(net[HEADER:HEADER+z], z-9, False)
        if body:
            wire = b"IZP1" + struct.pack("<I", len(body)) + net[:HEADER] + body + net[HEADER+z:]
            if restore(wire) == net:
                return wire
    except (OSError, ValueError):
        pass
    return net


def restore(net: bytes) -> bytes:
    if net[:4] != b"IZP1":
        return net
    if len(net) < 8 + HEADER or net[8:12] != b"N17R":
        raise ValueError("Invalid IZP1 header")
    n, _, flags, y = struct.unpack_from("<IIII", net, 4)
    z, step = flags & 0x3fffff, flags >> 22
    if not (40 <= n < z-8 and y >= 8 and (n | z | y) % 4 == 0
            and (step == 0 or 25 <= step <= 800) and len(net) == 8 + HEADER + n + y):
        raise ValueError("Invalid IZP1 dimensions")
    start = 8 + HEADER
    try:
        decoded = _transcode(net[start:start+n], z, True)
    except OSError as exc:
        raise RuntimeError("IZP1 requires ipl-hyper.dll and neural/tables.bin") from exc
    payload = decoded + net[start+n:]
    if len(decoded) != z or sha256(payload).digest() != net[20:52]:
        raise ValueError("Invalid IZP1 payload")
    return net[8:start] + payload
