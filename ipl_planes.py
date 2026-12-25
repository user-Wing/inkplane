"""Encode a native tile, keeping every component on its own sample grid."""
import json
import struct
import subprocess

import numpy as np

import fusion
import ipl_adaptive
import inkplane
import uhd
from crf import quantizer
from ipl_color import dtype, ipt420, read_planes, shapes, write_planes
from ipl_info import inspect

PRESETS = {"traditional": ("p1-fast", "p2", "p1-gs", "p2-tc", *uhd.PRESETS), "neural": ("n17",),
           "fusion": ("p1", "i2", "i1"), "lossless": ("l1", "l2", "l3", "mmax")}


def core(session, *args):
    if session.requested:
        args = (*args, "--device", session.requested)
    if args[0] == "enc" and session.batch:
        args = (*args, "--batch-state", session.batch)
    return inkplane.main(list(map(str, args)), fine_batch=getattr(session, "fine_batch", None))


def check_size(packet, w, h, kind, allow_even=False):
    info = inspect(packet)
    size = info["width"], info["height"]
    matches = size == (w, h) or (allow_even and size == (w + w % 2, h + h % 2))
    if not matches or info["kind"] != kind or info["alpha"]:
        raise ValueError("Embedded IPL tile dimensions or layout differ")
    return size


def ipc(session, work, preset, dims, bits, plane=None, q=None, packet=None):
    h, w = dims
    src, dst = work/"plane.raw", work/"plane.ipc"
    exe = fusion.BUILD / "ipl-plane.exe"
    if plane is not None:
        preset = {"p1-fast": "p1-gs", "p2-tc": "p2"}.get(preset, preset)
        plane.tofile(src)
        choice = session.requested or ("auto" if "d3d12-linalg" in session.choices() else "auto-vulkan")
        result = subprocess.check_output([exe, "enc", str(w), str(h), str(bits), str(q), preset,
                                          choice, src, dst])
        device = json.loads(result)["device"]
        if choice == "auto" and device != "d3d12-linalg":
            session.disable_linalg()
        session.devices.add(device)
        return dst.read_bytes()
    if len(packet) < 13 or packet[5] != bits or struct.unpack_from("<HH", packet, 9) != (w, h):
        raise ValueError("IPC1 component layout differs")
    dst.write_bytes(packet)
    subprocess.run([exe, "dec", dst, src], check=True, stdout=subprocess.DEVNULL)
    return np.fromfile(src, dtype(bits)).reshape(h, w)


def neural_groups(layout, dynamic):
    # Each record describes a canvas and the origin of each component on it.
    h, w = layout[0]
    groups = [(h, w, [(0, 0, 0)])]
    if len(layout) == 1:
        return groups
    ch, cw = layout[1]
    if 2*cw <= fusion.W:
        groups.append((ch, 2*cw, [(1, 0, 0), (2, 0, cw)]))
    else:
        groups.extend((ch, cw, [(i, 0, 0)]) for i in (1, 2))
    if not dynamic or w > fusion.W or h > fusion.H:
        return groups

    # Only join planes if this saves submissions without adding GPU tiles.
    def cost(plan):
        return sum(((r+255)//256)*((c+255)//256) for r, c, _ in plan), len(plan)

    plans = [groups]
    if h+ch <= fusion.H and 2*cw <= fusion.W:
        plans.append([(h+ch, max(w, 2*cw), [(0, 0, 0), (1, h, 0), (2, h, cw)])])
    if w+2*cw <= fusion.W:
        plans.append([(h, w+2*cw, [(0, 0, 0), (1, 0, w), (2, 0, w+cw)])])
    if w+cw <= fusion.W and ch*2 <= fusion.H:
        plans.append([(max(h, 2*ch), w+cw, [(0, 0, 0), (1, 0, w), (2, ch, w)])])
    return min(plans, key=cost)


def strip_layout(h, w):
    # Fold long, thin components into parallel strips without resampling.
    if h > fusion.H:
        return 2048, w*((h+2047)//2048)
    if w > fusion.W:
        return h*((w+fusion.W-1)//fusion.W), fusion.W
    return h, w


def neural_encode(session, work, planes, bits, q, dynamic):
    raw, stream = work/"tensor.raw", work/"neural.ipl"
    for h, w, group in neural_groups([p.shape for p in planes], dynamic):
        # Scale each component independently. Feeding P/T into red/blue directly
        # makes the learned RGB prior suppress low-contrast chroma detail.
        header = b""
        gray = np.zeros((h, w), "<u2")
        for i, y, x in group:
            p = planes[i]
            lo, hi = int(p.min()), int(p.max())
            header += struct.pack("<HH", lo, hi)
            scaled = p.astype(np.float32)
            scaled -= lo
            scaled *= 65535/max(1,hi-lo)
            gray[y:y+p.shape[0], x:x+p.shape[1]] = np.rint(scaled, out=scaled)
        if dynamic:
            rows, cols = strip_layout(h, w)
            if h > rows:
                gray = np.pad(gray, ((0, rows*cols//w-h), (0, 0)), mode="edge")
                gray = gray.reshape(-1, rows, w).transpose(1, 0, 2).reshape(rows, cols)
            elif w > cols:
                gray = np.pad(gray, ((0, 0), (0, rows*cols//h-w)), mode="edge")
                gray = gray.reshape(h, -1, cols).transpose(1, 0, 2).reshape(rows, cols)
            yield header + session.tensor(f"encode:{q}", cols, rows, memoryview(np.ascontiguousarray(gray)).cast("B"))
            continue
        gray[..., None].repeat(3, axis=2).tofile(raw)
        folder = work / f"enc{group[0][0]}"
        folder.mkdir()
        fusion.encode(session, raw, stream, folder, w, h, q, False, True, None)
        yield header + stream.read_bytes()


def neural_decode(session, work, layout, bits, packets, dynamic):
    raw, stream = work/"tensor.raw", work/"neural.ipl"
    planes = []
    for h, w, group in neural_groups(layout, dynamic):
        blob = next(packets)
        payload = blob[4*len(group):]
        if dynamic:
            if payload[:4] not in fusion.GRAY_PROFILES:
                raise ValueError("Expected a dynamic N17 tensor")
            rows, cols = strip_layout(h, w)
            data = session.tensor("decode", cols, rows, payload)
            gray = np.frombuffer(data, "<u2", rows*cols).reshape(rows, cols).astype(np.float32)
            if h > rows:
                gray = gray.reshape(rows, -1, w).transpose(1, 0, 2).reshape(-1, w)
            elif w > cols:
                gray = gray.reshape(-1, h, cols).transpose(1, 0, 2).reshape(h, -1)
        else:
            stream.write_bytes(payload)
            check_size(stream, w, h, "neural")
            folder = work / f"dec{group[0][0]}"
            folder.mkdir()
            if not fusion.decode(session, stream, raw, folder, 1):
                raise ValueError("Expected a neural tensor")
            gray = np.fromfile(raw, "<u2").reshape(h, w, 3).mean(axis=2, dtype=np.float32)
        for j, (i, y, x) in enumerate(group):
            rows, cols = layout[i]
            p = gray[y:y+rows, x:x+cols]
            lo, hi = struct.unpack_from("<HH", blob, j*4)
            if not lo <= hi < 1 << bits:
                raise ValueError("Invalid neural component range")
            planes.append(np.rint(lo + p * ((hi-lo)/65535)).astype(dtype(bits)))
    return planes


def encode_tile(session, work, planes, opts):
    h, w = planes[0].shape
    raw, stream = work/"input.raw", work/"tile.ipl"
    preset, bits = opts.preset, opts.depth
    adaptive = preset == "i1" and (w, h) == (fusion.W, fusion.H)
    if preset == "i1":
        preset = "i2"

    def encode_uhd(src, q, name):
        device = session.requested or "auto"
        if adaptive and name.startswith("p1-") and device == "d3d12-linalg":
            device = "d3d12"
        if adaptive and name in ("p1-color", "p1-ibc", "p1-smooth") and device == "vulkan":
            device = "cpu"
        packet, info = uhd.encode(src, q, name, device)
        session.devices.add(info["device"])
        if info.get("cuda"):
            session.devices.add("cuda")
        return packet

    if preset in uhd.PRESETS:
        if (w, h, opts.pix_fmt, bits) == (3840, 2160, "yuv420", 10):
            with raw.open("wb") as f:
                write_planes(f, planes)
            q = quantizer(preset, opts.crf, opts.colorspace)
            yield encode_uhd(raw, q, preset)
            return
        # Previews, partial tiles and other component grids use the generic codec.
        preset = "p1-fast" if preset in ("p1-ties", "p1-color", "p1-pure") else "p2"

    def traditional(src, dst, name, q):
        info = core(session, "enc", name, src, dst, "--width", w, "--height", h, "--q", q)
        session.devices.add(info["device"])
        return dst.read_bytes()

    if opts.mode == "lossless":
        # The block codec carries 12- and 14-bit components in the 16-bit range.
        tensor = np.zeros((h, w, 3), "<u2")
        for i, p in enumerate(planes):
            tensor[:p.shape[0], :p.shape[1], i] = p
        tensor.tofile(raw)
        info = core(session, "enc", preset, raw, stream, "--width", w, "--height", h,
                    "--bits", bits if bits in (8, 10) else 16)
        session.devices.add(info["device"])
        yield stream.read_bytes()
        return

    tuned = opts.pix_fmt == "yuv420" and bits == 10
    q = quantizer(preset, opts.crf, opts.colorspace if tuned else "yuv")
    if tuned and opts.mode != "neural":
        # FFmpeg would resample chroma across the whole odd raster. Chroma
        # already spans the even extent, so only repeat the exposed luma edge.
        if opts.mode == "fusion" and opts.colorspace == "yuv" and (w % 2 or h % 2):
            y = np.pad(planes[0], ((0, h % 2), (0, w % 2)), mode="edge")
            planes = [y, *planes[1:]]
            h, w = y.shape
        with raw.open("wb") as f:
            write_planes(f, planes)
        if opts.mode == "traditional":
            yield traditional(raw, stream, preset, q)
        else:
            session.convert = ipt420 if opts.colorspace == "ipt" else fusion.convert
            def detail(diff, level=q, name="preset2"):
                if preset == "p1":
                    return traditional(diff, work/"detail.ink", "p1-gs", 2*q)
                if (w, h) != (fusion.W, fusion.H):
                    return traditional(diff, work/"detail.ink", "p2", q)
                return encode_uhd(diff, level, name)

            if adaptive:
                yield ipl_adaptive.encode(
                    session, raw, stream, work, q, opts.dynamic, detail,
                    lambda name: quantizer(name, opts.crf, opts.colorspace))
                return
            fusion.encode(session, raw, stream, work, w, h, q, True, False, detail,
                          dynamic=opts.dynamic, i2=preset == "i2")
            yield stream.read_bytes()
        return

    if opts.mode == "traditional":
        for plane in planes:
            yield ipc(session, work, preset, plane.shape, bits, plane, q)
        return

    step = fusion.I2_STEP if preset == "i2" else q if q >= 25 else 100
    packets = list(neural_encode(session, work, planes, bits, step, opts.dynamic))
    yield from packets
    if opts.mode == "fusion":
        # Native-grid residuals are measured against the independently decoded base.
        base = neural_decode(session, work, [p.shape for p in planes], bits, iter(packets), opts.dynamic)
        name, rq = ("p2", q) if preset == "i2" else ("p1-gs", min(512, 2 * quantizer("p1-gs", opts.crf)))
        for a, b in zip(planes, base):
            diff = a.astype(np.int32) - b + (1 << (bits-1))
            diff = diff.clip(0, (1 << bits)-1).astype(dtype(bits))
            yield ipc(session, work, name, diff.shape, bits, diff, rq)


def decode_uhd(session, packet):
    data = uhd.decode(packet, cpu=session.requested == "cpu", devices=session.devices,
                      r5_fp16=getattr(session, "r5_fp16", False))
    w, h = 3840, 2160
    planes = np.split(np.frombuffer(data, "<u2"), (w*h, w*h + w*h//4))
    return [p.reshape(shape) for p, shape in zip(planes, shapes(w, h, "yuv420"))]


def decode_tile(session, work, w, h, opts, packets):
    layout, bits = shapes(w, h, opts.pix_fmt), opts.depth
    raw, stream = work/"decoded.raw", work/"tile.ipl"
    if opts.mode == "lossless":
        stream.write_bytes(next(packets))
        check_size(stream, w, h, "lossless")
        core(session, "dec", stream, raw)
        tensor = np.fromfile(raw, "<u2").reshape(h, w, 3)
        if tensor.max() >= 1 << bits:
            raise ValueError("Invalid lossless component")
        return [tensor[:rows, :cols, i].astype(dtype(bits)) for i,(rows,cols) in enumerate(layout)]
    if opts.pix_fmt == "yuv420" and bits == 10 and opts.mode != "neural":
        if opts.preset in uhd.PRESETS and (w, h) == (3840, 2160):
            return decode_uhd(session, next(packets))
        packet, restore_detail = next(packets), None
        if opts.preset == "i1" and (w, h) == (fusion.W, fusion.H):
            kind, packet, restore_detail = ipl_adaptive.unwrap(packet)
            if kind == "traditional":
                return decode_uhd(session, packet)
        stream.write_bytes(packet)
        # Older IPJ payloads used the visible dimensions even on odd edges.
        pw, ph = check_size(stream, w, h, opts.mode, allow_even=opts.mode == "fusion" and opts.colorspace == "yuv")
        if opts.mode == "fusion":
            session.convert = ipt420 if opts.colorspace == "ipt" else fusion.convert
            fusion.decode(session, stream, raw, work, 16, restore_detail=restore_detail)
        else:
            core(session, "dec", stream, raw)
        with raw.open("rb") as f:
            planes = read_planes(f, pw, ph, opts.pix_fmt, bits)
        planes[0] = planes[0][:h, :w]
        return planes
    if opts.mode == "traditional":
        return [ipc(session, work, opts.preset, size, bits, packet=next(packets)) for size in layout]
    planes = neural_decode(session, work, layout, bits, packets, opts.dynamic)
    if opts.mode == "fusion":
        for i, p in enumerate(planes):
            diff = ipc(session, work, "p1-gs", p.shape, bits, packet=next(packets))
            rec = p.astype(np.int32) + diff - (1 << (bits-1))
            planes[i] = rec.clip(0, (1 << bits)-1).astype(dtype(bits))
    return planes
