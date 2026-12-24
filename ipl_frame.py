"""IPF1 image frames. Records carry independently decodable native tile payloads."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
from pathlib import Path
from struct import Struct
from shutil import disk_usage
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import zlib

import numpy as np

import fusion
import progressive
import uhd
from ipl_color import DEPTHS, GRIDS, dtype, from_rgb, parallel_rgb, shapes, to_rgb
from ipl_planes import PRESETS, encode_tile, decode_tile, decode_uhd, neural_groups

HEADER = Struct("<4sII8sHBBBB")
RECORD = Struct("<II")
MAGIC = b"IPF1"


def header(w, h, opt, alpha):
    flags = int(alpha) | (int(opt.progressive) << 1) | (int(opt.dynamic) << 2)
    return HEADER.pack(MAGIC, w, h, opt.preset.encode(), int(opt.pix_fmt[3:]), opt.depth,
                       int(opt.colorspace == "ipt"), flags, opt.crf or 0)


def read_header(file):
    raw = file.read(HEADER.size)
    if len(raw) != HEADER.size:
        raise ValueError("Truncated IPF1 header")
    magic, w, h, name, grid, bits, ipt, flags, crf = HEADER.unpack(raw)
    preset = name.rstrip(b"\0").decode("ascii")
    mode = next((m for m, names in PRESETS.items() if preset in names), None)
    fmt = f"yuv{grid}"
    if (magic != MAGIC or not mode or fmt not in GRIDS or bits not in DEPTHS or ipt > 1 or flags > 7
            or (flags & 4 and mode not in ("neural", "fusion"))
            or (crf != 0 if mode == "lossless" else not 1 <= crf <= 63)):
        raise ValueError("Invalid IPF1 header")
    info = progressive._info(w, h, (flags & 3) << 1)
    return raw, info, SimpleNamespace(dynamic=bool(flags & 4), preset=preset, mode=mode, pix_fmt=fmt, depth=bits,
                                      colorspace="ipt" if ipt else "yuv", crf=crf or None)


def tiles(info, opt):
    if not opt.dynamic or opt.mode == "fusion":
        yield from progressive._tiles(info)
        return
    # Align interior rows to the latent grid, including half-height chroma.
    if info["preview_width"]:
        yield next(progressive._tiles(info))
    w, h = info["width"], info["height"]
    tw = progressive.TW * max(1, 256//h)
    th = progressive.TH if h <= progressive.TH else 2048 * max(1, 256//w)
    for y in range(0, h, th):
        for x in range(0, w, tw):
            yield x, y, min(tw, w-x), min(th, h-y), 1


def tile_records(w, h, opt):
    layout = shapes(w, h, opt.pix_fmt)
    if opt.mode == "lossless" or (opt.mode != "neural" and opt.pix_fmt == "yuv420" and opt.depth == 10):
        return 1
    return ((len(layout) if opt.mode != "neural" else 0)
            + (len(neural_groups(layout, opt.dynamic)) if opt.mode != "traditional" else 0))


def preflight(file, info, opt, preview):
    # Check record boundaries before reserving potentially very large raster files.
    end = file.seek(0, 2)
    file.seek(HEADER.size)
    for _, _, w, h, _ in tiles(info, opt):
        for _ in range(tile_records(w, h, opt) + info["alpha"]):
            header = file.read(RECORD.size)
            if len(header) != RECORD.size:
                raise ValueError("Missing IPF1 record")
            size, _ = RECORD.unpack(header)
            if not 0 < size <= 256 << 20 or file.seek(size, 1) > end:
                raise ValueError("Invalid IPF1 record size")
        if preview:
            break
    if not preview and file.tell() != end:
        raise ValueError("Trailing IPF1 data")
    file.seek(HEADER.size)


def records(file, seed):
    i = 0
    while True:
        record = file.read(RECORD.size)
        if len(record) != RECORD.size:
            raise ValueError("Missing IPF1 record")
        n, check = RECORD.unpack(record)
        if not 0 < n <= 256 << 20:
            raise ValueError("Invalid IPF1 record size")
        data = file.read(n)
        if len(data) != n or zlib.crc32(data, (seed+i) & 0xffffffff) != check:
            raise ValueError("Corrupt IPF1 record")
        i += 1
        yield data


@contextmanager
def mapped(path, w, h, opt, raw, writing):
    # The map is accessed tile by tile, including for the last partial chroma block.
    typ = dtype(opt.depth if raw else 16)
    layout = shapes(w, h, opt.pix_fmt) if raw else [(h, w, 4)]
    count = sum(int(np.prod(shape)) for shape in layout)
    if not writing and path.stat().st_size != count * typ.itemsize:
        raise ValueError("Incorrect raster length for dimensions, grid and depth")
    if writing and count * typ.itemsize > disk_usage(path.parent).free:
        raise ValueError("Insufficient disk space for decoded raster")
    data = np.memmap(path, typ, "w+" if writing else "r", shape=count)
    try:
        planes, offset = [], 0
        for shape in layout:
            n = int(np.prod(shape))
            planes.append(data[offset:offset+n].reshape(shape))
            offset += n
        yield planes
    finally:
        data._mmap.close()


def region(planes, fmt, x, y, w, h, step=1):
    for i, (plane, (rows, cols)) in enumerate(zip(planes, shapes(w, h, fmt))):
        sx, sy = GRIDS[fmt] if i else (1, 1)
        row, col = y//sy, x//sx
        yield plane[row:row+rows*step:step, col:col+cols*step:step]


def render(planes, out, fmt, depth, space):
    # Include a neighbouring chroma sample on both sides of internal tile edges.
    h, w = planes[0].shape
    for x, y, tw, th, _ in progressive._tiles(progressive._info(w, h, 0)):
        left, top = max(0, x-2), max(0, y-2)
        r, b = min(w, x+tw+2), min(h, y+th+2)
        part = list(region(planes, fmt, left, top, r-left, b-top))
        rgb = to_rgb(part, fmt, depth, space)
        out[y:y+th, x:x+tw, :3] = rgb[y-top:y-top+th, x-left:x-left+tw]


def encode(source, target, w, h, opt, raw, session):
    with mapped(source, w, h, opt, raw, False) as maps, target.open("wb") as file:
        alpha = not raw and any(np.any(maps[0][y:y+128, :, 3] != 65535) for y in range(0, h, 128))
        neural = opt.mode in ("neural", "fusion")
        if neural:
            session.start(None)
        opt.dynamic = neural and session.tensor_version == 1
        head = header(w, h, opt, alpha)
        file.write(head)
        info = progressive._info(w, h, int(alpha)*2 + int(opt.progressive)*4)
        seed = zlib.crc32(head)
        i = 0

        def put(data):
            nonlocal i
            file.write(RECORD.pack(len(data), zlib.crc32(data, (seed+i) & 0xffffffff)))
            file.write(data)
            i += 1

        for rect in tiles(info, opt):
            block = list(region(maps, opt.pix_fmt, *rect))
            if raw:
                if any(p.max() >= 1 << opt.depth for p in block):
                    raise ValueError("Input exceeds declared component depth")
                planes = block
            else:
                convert = parallel_rgb if opt.dynamic else from_rgb
                planes = convert(block[0][..., :3], opt.pix_fmt, opt.depth, opt.colorspace)
            with TemporaryDirectory(dir=target.parent) as d:
                for packet in encode_tile(session, Path(d), planes, opt):
                    put(packet)
            if alpha:
                put(zlib.compress(block[0][..., 3].tobytes()))
            if rect[-1] > 1:
                file.flush()
                info["preview_bytes"] = file.tell()
    return dict(width=w, height=h, alpha=alpha, preview_bytes=info["preview_bytes"])


def _uhd_tiles(pool, session, packets, count):
    # Read and check records in file order. Only one tile may run ahead.
    pending = pool.submit(decode_uhd, session, next(packets))
    for _ in range(1, count):
        following = pool.submit(decode_uhd, session, next(packets))
        yield pending.result()
        pending = following
    yield pending.result()


def decode(source, dest, raw, preview, session):
    with source.open("rb") as file:
        head, info, opt = read_header(file)
        if preview and not info["preview_width"]:
            raise ValueError("No preview in this image")
        preflight(file, info, opt, preview)
        w, h = (info["preview_width"], info["preview_height"]) if preview else (info["width"], info["height"])
        packets = records(file, zlib.crc32(head))
        with ExitStack() as stack:
            maps = stack.enter_context(mapped(dest, w, h, opt, raw, True))
            stitch = not raw and not preview and info["tiles"] > 1 and opt.pix_fmt in ("yuv420", "yuv422")
            components = maps
            if stitch:
                components = stack.enter_context(mapped(dest.with_suffix(".planes"), w, h, opt, True, True))
            ahead = None
            if (not preview and not info["alpha"] and info["tiles"] > 1 and session.requested != "cpu"
                    and opt.preset in uhd.NUMBERED and opt.pix_fmt == "yuv420" and opt.depth == 10
                    and w % progressive.TW == h % progressive.TH == 0):
                pool = stack.enter_context(ThreadPoolExecutor(2))
                ahead = _uhd_tiles(pool, session, packets, info["tiles"])
            for x, y, tw, th, step in tiles(info, opt):
                if step > 1 and not preview:
                    for _ in range(tile_records(tw, th, opt) + info["alpha"]):
                        next(packets)
                    continue
                if ahead is not None:
                    planes = next(ahead)
                else:
                    with TemporaryDirectory(dir=dest.parent) as d:
                        planes = decode_tile(session, Path(d), tw, th, opt, packets)
                if info["alpha"]:
                    reader = zlib.decompressobj()
                    a = reader.decompress(next(packets), 2*tw*th+1)
                    if not reader.eof or reader.unused_data or len(a) != 2*tw*th:
                        raise ValueError("Invalid IPF1 alpha")
                if raw or stitch:
                    for dst, p in zip(region(components, opt.pix_fmt, x, y, tw, th), planes):
                        dst[:] = p
                if not raw:
                    tile = maps[0][y:y+th, x:x+tw]
                    if not stitch:
                        tile[..., :3] = to_rgb(planes, opt.pix_fmt, opt.depth, opt.colorspace)
                    tile[..., 3] = np.frombuffer(a, "<u2").reshape(th, tw) if info["alpha"] else 65535
                if preview:
                    break
            if stitch:
                render(components, maps[0], opt.pix_fmt, opt.depth, opt.colorspace)
    return dict(width=w, height=h, alpha=info["alpha"], **vars(opt))
