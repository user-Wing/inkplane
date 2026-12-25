"""Lossless IZP1 repacking of the Z stream of a full UHD N17R tile."""
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import struct

from fusion import BUILD

HEADER = 428
SHORT = 76


def short_header(net):
    """Keep the payload digest and commit to all the native header fields together."""
    if len(net) < HEADER or net[:4] != b"N17R":
        return net
    return b"N17S" + net[4:44] + sha256(net[:HEADER]).digest() + net[HEADER:]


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
    header = SHORT if net[:4] == b"N17S" else HEADER
    if net[:4] not in (b"N17R", b"N17S") or len(net) < header:
        return net
    flags, y = struct.unpack_from("<II", net, 4)
    z = flags & 0x3fffff
    if z <= 48 or len(net) != header + z + y:
        return net
    try:
        body = _transcode(net[header:header+z], z-9, False)
        if body:
            wire = b"IZP1" + struct.pack("<I", len(body)) + net[:header] + body + net[header+z:]
            if restore(wire) == net:
                return wire
    except (OSError, ValueError):
        pass
    return net


def restore(net: bytes) -> bytes:
    if net[:4] != b"IZP1":
        return net
    header = SHORT if net[8:12] == b"N17S" else HEADER
    if len(net) < 8 + header or net[8:12] not in (b"N17R", b"N17S"):
        raise ValueError("Invalid IZP1 header")
    n, _, flags, y = struct.unpack_from("<IIII", net, 4)
    z, step = flags & 0x3fffff, flags >> 22
    if not (40 <= n < z-8 and y >= 8 and (n | z | y) % 4 == 0
            and (step == 0 or 25 <= step <= 800) and len(net) == 8 + header + n + y):
        raise ValueError("Invalid IZP1 dimensions")
    start = 8 + header
    try:
        decoded = _transcode(net[start:start+n], z, True)
    except OSError as exc:
        raise RuntimeError("IZP1 requires ipl-hyper.dll and neural/tables.bin") from exc
    payload = decoded + net[start+n:]
    if len(decoded) != z or sha256(payload).digest() != net[20:52]:
        raise ValueError("Invalid IZP1 payload")
    return net[8:start] + payload
