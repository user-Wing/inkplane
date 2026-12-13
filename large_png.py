"""Stream PNG8 or PNG16 from a straight RGBA64LE frame."""
from pathlib import Path
import struct
import zlib

import numpy as np


def _chunk(out, tag, data):
    out.write(struct.pack(">I", len(data)))
    out.write(tag)
    out.write(data)
    out.write(struct.pack(">I", zlib.crc32(data, zlib.crc32(tag))))


def write_png(raw: Path, dest: Path, w: int, h: int, alpha: bool, depth=16):
    channels = 4 if alpha else 3
    depth = 8 if depth == 8 else 16
    bpp = channels * (depth // 8)
    rows = max(1, (4 << 20) // (w * 8))
    with raw.open("rb") as src, dest.open("wb") as out:
        out.write(b"\x89PNG\r\n\x1a\n")
        _chunk(out, b"IHDR", struct.pack(">IIBBBBB", w, h, depth, 6 if alpha else 2, 0, 0, 0))
        stream = zlib.compressobj(level=1)
        for y in range(0, h, rows):
            n = min(rows, h - y)
            rgba = np.frombuffer(src.read(n * w * 8), "<u2").reshape(n, w, 4)
            scan = np.empty((n, 1 + w * bpp), dtype=np.uint8)
            scan[:, 0] = 1  # PNG Sub filter on big-endian bytes, reset each row.
            pixels = scan[:, 1:]
            if depth == 8:
                pixels.reshape(n, w, channels)[:] = rgba[..., :channels] >> 8
            else:
                pixels.view(">u2").reshape(n, w, channels)[:] = rgba[..., :channels]
            pixels[:, bpp:] = pixels[:, bpp:] - pixels[:, :-bpp]
            if block := stream.compress(scan):
                _chunk(out, b"IDAT", block)
        _chunk(out, b"IDAT", stream.flush())
        _chunk(out, b"IEND", b"")
