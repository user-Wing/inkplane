"""IPG2: optional whole-image preview, then independent native tiles in raster order."""

from contextlib import nullcontext
from pathlib import Path
from struct import Struct
from tempfile import TemporaryDirectory
from zlib import crc32

MAGIC = b"IPG2"
HEADER = Struct("<4sIII")  # magic, width, height, flags (RGB, alpha, preview)
RECORD = Struct("<II")     # payload size, CRC seeded with header and record index
TW, TH = 3840, 2160
RGB, YUV, A16 = ((1, 6),), ((1, 2), (2, 2), (2, 2)), ((1, 2),)


def _ceil(n, d):
    return (n + d - 1) // d


def _info(w, h, flags):
    if not (1 <= w <= 262144 and 1 <= h <= 262144 and 0 <= flags <= 7):
        raise ValueError("Invalid IPG2 dimensions or flags")
    step = max(2, _ceil(max(w, h), 512))
    return dict(width=w, height=h, rgb=bool(flags & 1), alpha=bool(flags & 2),
                preview_width=_ceil(w, step) if flags & 4 else 0,
                preview_height=_ceil(h, step) if flags & 4 else 0,
                preview_bytes=0, tiles=_ceil(w, TW) * _ceil(h, TH))


def _tiles(info):
    width, height = info["width"], info["height"]
    if info["preview_width"]:
        yield 0, 0, info["preview_width"], info["preview_height"], max(2, _ceil(max(width, height), 512))
    for y in range(0, height, TH):
        for x in range(0, width, TW):
            yield x, y, min(TW, width - x), min(TH, height - y), 1


def _size(width, height, planes):
    return sum(_ceil(width, d) * _ceil(height, d) * b for d, b in planes)


def _rows(width, height, rect, planes, step=1):
    x, y, w, h = rect
    base = 0
    for d, b in planes:
        pitch = _ceil(width, d) * b
        pos = base + (y // d) * pitch + (x // d) * b
        for j in range(_ceil(h, d)):
            yield pos + j * step * pitch, _ceil(w, d), b
        base += pitch * _ceil(height, d)


def _read(f, count):
    data = f.read(count)
    if len(data) != count:
        raise ValueError("Truncated IPG2 data")
    return data


def _extract(src, dest, width, height, rect, planes, step):
    with dest.open("wb") as tile:
        for pos, n, b in _rows(width, height, rect, planes, step):
            src.seek(pos)
            row = _read(src, ((n - 1) * step + 1) * b)
            if step > 1:
                sampled = bytearray(n * b)
                for k in range(b):
                    sampled[k::b] = row[k::step * b]
                row = sampled
            tile.write(row)


def _store(src, dest, width, height, rect, planes, offset=0, interleave=None):
    if src.stat().st_size != _size(*rect[2:], planes):
        raise ValueError("Incorrect IPG2 tile size")
    with src.open("rb") as tile, (interleave.open("rb") if interleave else nullcontext()) as alpha:
        for pos, n, b in _rows(width, height, rect, planes):
            row = _read(tile, n * b)
            if alpha:
                a = _read(alpha, n * 2)
                packed = bytearray(n * 8)
                for i in range(6):
                    packed[i::8] = row[i::6]
                packed[6::8], packed[7::8] = a[::2], a[1::2]
                row, pos = packed, pos // 6 * 8
            dest.seek(offset + pos)
            dest.write(row)


def encode(source, alpha, packet, width, height, rgb, preview, encode_tile, output_rgb=None):
    flags = int(rgb if output_rgb is None else output_rgb) | (2 if alpha else 0) | (4 if preview else 0)
    info = _info(width, height, flags)
    planes = RGB if rgb else YUV
    if source.stat().st_size != _size(width, height, planes) or (
            alpha and alpha.stat().st_size != 2 * width * height):
        raise ValueError("Incorrect IPG2 input size")
    header = HEADER.pack(MAGIC, width, height, flags)
    with source.open("rb") as src, (alpha.open("rb") if alpha else nullcontext()) as a, packet.open("wb") as dst:
        dst.write(header)
        for index, (x, y, w, h, step) in enumerate(_tiles(info)):
            with TemporaryDirectory(dir=packet.parent) as tmp:
                raw, mask, tile = (Path(tmp) / name for name in ("tile.raw", "tile.a16", "tile.ipl"))
                _extract(src, raw, width, height, (x, y, w, h), planes, step)
                if a:
                    _extract(a, mask, width, height, (x, y, w, h), A16, step)
                encode_tile(raw, mask if a else None, tile, w, h)
                data = tile.read_bytes()
                if not 0 < len(data) <= 256 << 20:
                    raise ValueError("Invalid IPG2 record size")
                dst.write(RECORD.pack(len(data), crc32(data, crc32(header, index))))
                dst.write(data)
                dst.flush()
                if step > 1:
                    info["preview_bytes"] = dst.tell()
    return info


def decode(packet, out, alpha, preview, decode_tile):
    with packet.open("rb") as src:
        header = _read(src, HEADER.size)
        magic, width, height, flags = HEADER.unpack(header)
        if magic != MAGIC:
            raise ValueError("Expected IPG2")
        info = _info(width, height, flags)
        if preview and not info["preview_width"]:
            raise ValueError("IPG2 has no preview")
        if alpha and not info["alpha"]:
            raise ValueError("IPG2 has no alpha")
        planes = RGB if info["rgb"] else YUV
        if preview:
            width, height = info["preview_width"], info["preview_height"]
        with out.open("wb") as dst, (alpha.open("wb") if alpha else nullcontext()) as a:
            for index, (x, y, w, h, step) in enumerate(_tiles(info)):
                size, check = RECORD.unpack(_read(src, RECORD.size))
                if not 0 < size <= 256 << 20:
                    raise ValueError("Invalid IPG2 record size")
                data = _read(src, size)
                if crc32(data, crc32(header, index)) != check:
                    raise ValueError("IPG2 record CRC mismatch")
                if step > 1:
                    info["preview_bytes"] = src.tell()
                    if not preview:
                        continue
                with TemporaryDirectory(dir=out.parent) as tmp:
                    raw, mask, tile = (Path(tmp) / name for name in ("tile.raw", "tile.a16", "tile.ipl"))
                    tile.write_bytes(data)
                    decode_tile(tile, raw, mask if info["alpha"] else None, w, h)
                    if info["alpha"] and mask.stat().st_size != 2 * w * h:
                        raise ValueError("Incorrect IPG2 alpha size")
                    rect = x, y, w, h
                    packed = info["alpha"] and not a and info["rgb"]
                    _store(raw, dst, width, height, rect, planes, interleave=mask if packed else None)
                    if info["alpha"] and not packed:
                        base = 0 if a else _size(width, height, planes)
                        _store(mask, a or dst, width, height, rect, A16, offset=base)
                if preview:
                    return info
            if src.read(1):
                raise ValueError("Trailing IPG2 data")
    return info
