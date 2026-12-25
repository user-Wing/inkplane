"""Encode images or a directory, or decode one IPL with external FFmpeg and InkPlane."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter

import numpy as np

import fusion
from inkplane import FineBatch
from ffmpeg_path import find_ffmpeg
from image_io import FFMPEG, read_image, write_image
import ipl_frame
from ipl_color import DEPTHS
from ipl_info import inspect
from ipl_planes import PRESETS, core

fusion.FFMPEG = FFMPEG


def options(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("-i", type=Path, dest="source")
    p.add_argument("output", type=Path, nargs="?")
    p.add_argument("-c:v", "-codec:v", choices=["ipl"])
    p.add_argument("-mode", choices=PRESETS)
    p.add_argument("-preset", choices=sum(PRESETS.values(), ()))
    p.add_argument("-crf", type=int, help="1..63, default 36")
    p.add_argument("-pix_fmt", type=str.lower, help="yuv400/420/422/444 or e.g. yuv444p12le")
    p.add_argument("-depth", type=int, choices=DEPTHS)
    p.add_argument("-colorspace", type=str.lower, choices=("ipt", "yuv"))
    p.add_argument("-device", choices=("auto", *fusion.WORKERS), default="auto")
    p.add_argument("-r5-fp16", action="store_true", help="allow mixed-precision R5 GPU decoding (pixels may differ)")
    p.add_argument("-batch-state", type=Path, help="share an existing scratch directory across one batch of encodes")
    probe = p.add_mutually_exclusive_group()
    probe.add_argument("-devices", action="store_true")
    probe.add_argument("-find-ffmpeg", nargs="?", const="", metavar="PATH",
                       help="find or verify external ffmpeg.exe and ffprobe.exe")
    p.add_argument("-progressive", action="store_true")
    p.add_argument("-preview", action="store_true")
    p.add_argument("-thumbnail", type=Path, metavar="FILE", help="write a bounded .png or raw RGBA8 .rgba preview")
    p.add_argument("-f", choices=["rawvideo", "rgba64le"], help="native planar I/O or RGBA16 decode, use - for stdout")
    p.add_argument("-s", "-video_size", help="raw frame size, e.g. 3840x2160")
    replace = p.add_mutually_exclusive_group()
    replace.add_argument("-y", action="store_true", help="overwrite an existing destination")
    replace.add_argument("-n", action="store_true", help="refuse to overwrite (default)")
    opt = p.parse_args(argv)
    if opt.devices or opt.find_ffmpeg is not None:
        return opt
    if not opt.source or not opt.output or not (opt.source.is_file() or opt.source.is_dir()):
        p.error("expected -i INPUT and OUTPUT")
    opt.pipe = bool(opt.f) and opt.output == Path("-")
    opt.source, opt.output = opt.source.resolve(), opt.output.resolve()
    opt.folder = opt.source.is_dir()
    if opt.source == opt.output or (opt.output.exists() and opt.output.samefile(opt.source)):
        p.error("input and output must differ")
    if opt.folder and (opt.f or opt.s or (opt.output.exists() and not opt.output.is_dir())):
        p.error("directory encoding requires image inputs and an output directory")
    if not opt.folder and not opt.pipe and opt.output.exists() and not opt.y:
        p.error("output exists, use -y to replace")
    if not opt.folder and not opt.output.parent.is_dir():
        p.error("output directory does not exist")
    opt.encode = opt.folder or opt.output.suffix.lower() == ".ipl"
    if opt.encode and opt.r5_fp16:
        p.error("-r5-fp16 is a decoder option")
    if opt.batch_state and (not opt.encode or not opt.batch_state.is_dir()):
        p.error("-batch-state requires an existing directory and an encoding job")
    if opt.thumbnail:
        opt.thumbnail = opt.thumbnail.resolve()
        if opt.encode or opt.f == "rawvideo" or opt.thumbnail.suffix.lower() not in (".png", ".rgba"):
            p.error("-thumbnail requires image decoding and a .png or .rgba thumbnail path")
        if opt.thumbnail in (opt.source, opt.output) or not opt.thumbnail.parent.is_dir():
            p.error("thumbnail must have a separate path in an existing directory")
        if opt.thumbnail.exists() and (not opt.y or opt.thumbnail.samefile(opt.source)):
            p.error("cannot replace the thumbnail destination")
    if not opt.encode:
        if opt.mode or opt.preset or opt.crf is not None or opt.pix_fmt or opt.depth or opt.colorspace or opt.s or opt.progressive:
            p.error("decode uses the format stored in the IPL file")
        return opt
    if opt.preview:
        p.error("-preview is a decoder option")
    if opt.s or opt.f:
        if not (opt.f == "rawvideo" and opt.s and opt.pix_fmt and re.fullmatch(r"[0-9]+x[0-9]+", opt.s)):
            p.error("raw input requires -f rawvideo -s WxH -pix_fmt FORMAT")
        opt.w, opt.h = map(int, opt.s.split("x"))
        if not 1 <= min(opt.w, opt.h) <= max(opt.w, opt.h) <= 262144:
            p.error("invalid raw frame dimensions")
    if opt.mode == "traditional" and opt.preset == "p1":
        opt.preset = "p1-fast"
    if opt.preset:
        family = next(m for m, names in PRESETS.items() if opt.preset in names)
        if opt.mode and opt.mode != family:
            p.error("preset does not belong to this mode")
        opt.mode = family
    opt.mode = opt.mode or "fusion"
    opt.preset = opt.preset or PRESETS[opt.mode][0]
    if opt.mode == "lossless":
        if opt.crf is not None:
            p.error("lossless does not use CRF")
        if not (opt.pix_fmt or opt.depth or opt.colorspace):
            return opt
    else:
        opt.crf = opt.crf if opt.crf is not None else 36
        if not 1 <= opt.crf <= 63:
            p.error("CRF must be in 1..63")
    fmt = opt.pix_fmt or "yuv420"
    match = re.fullmatch(r"(yuv(?:400|420|422|444)|gray)(p?)(8|10|12|14|16)?(le)?", fmt)
    if not match:
        p.error("invalid pixel format")
    grid, planar, depth, endian = match.groups()
    depth = int(depth) if depth else 8 if planar or grid == "gray" else None
    if (endian and not depth) or (opt.depth and depth and opt.depth != depth):
        p.error("inconsistent pixel format and depth")
    opt.pix_fmt = "yuv400" if grid == "gray" else grid
    opt.depth = depth or opt.depth or 10
    opt.colorspace = opt.colorspace or "ipt"
    return opt


def original_rgb(session, opt, rgba, target, w, h, work, bits):
    raw, alpha = work/"rgb.raw", work/"alpha.raw"
    args = ["enc", opt.preset, raw, target, "--width", w, "--height", h, "--bits", bits]
    with ipl_frame.mapped(rgba, w, h, opt, False, False) as (raster,):
        with raw.open("wb") as f:
            for y in range(0, h, 128):
                rgb = raster[y:y+128, :, :3]
                if bits < 16:
                    rgb = rgb >> (16 - bits)
                np.ascontiguousarray(rgb).tofile(f)
        opaque = all(np.all(raster[y:y+128, :, 3] == 65535) for y in range(0, h, 128))
        if not opaque:
            raster[..., 3].tofile(alpha)
            args.extend(("--alpha", alpha))
    if opt.progressive:
        args.append("--progressive")
    info = core(session, *args)
    return dict(width=w, height=h, device=info["device"], alpha=not opaque,
                preview_bytes=info.get("preview_bytes", 0), colorspace="rgb", depth=bits)


def native_path(path):
    # The original C++ command-line tools still use narrow argv on Windows.
    if os.name != "nt":
        return True
    return str(path).encode("mbcs", "replace").decode("mbcs") == str(path)


def legacy(session, opt, dest, work):
    md = inspect(opt.source)
    prefix = "preview_" if opt.preview else ""
    w, h = md[prefix+"width"], md[prefix+"height"]
    if not w or not h:
        raise ValueError("No preview in this image")
    raw, alpha = work/"frame.raw", work/"alpha.raw"
    source = opt.source
    if not native_path(source):
        source = work/"input.ipl"
        shutil.copyfile(opt.source, source)
    args = ["dec", source, raw]
    if md["alpha"]:
        args.extend(("--alpha", alpha))
    if opt.preview:
        args.append("--preview")
    core(session, *args)
    if opt.f == "rawvideo":
        if md["rgb"]:
            raise ValueError("Legacy RGB stream has no native planar samples")
        raw.replace(dest)
    else:
        with ipl_frame.mapped(dest, w, h, opt, False, True) as (out,):
            if md["rgb"]:
                rgb = np.memmap(raw, "<u2", "r", shape=(h, w, 3))
                for y in range(0, h, 128):
                    row = rgb[y:y+128]
                    if md["bits"] == 8:
                        row = row * 257
                    elif md["bits"] == 10:
                        row = ((row.astype(np.uint32) * 65535 + 511) // 1023).astype("<u2")
                    out[y:y+128, :, :3] = row
                del rgb
            else:
                opt.pix_fmt, opt.depth = "yuv420", 10
                with ipl_frame.mapped(raw, w, h, opt, True, False) as planes:
                    ipl_frame.render(planes, out, "yuv420", 10, "yuv")
            out[..., 3] = np.memmap(alpha, "<u2", "r", shape=(h, w)) if md["alpha"] else 65535
    return dict(width=w, height=h, depth=md["bits"], alpha=md["alpha"],
                colorspace="rgb" if md["rgb"] else "yuv")


def thumbnail(rgba, target, w, h, alpha):
    # Average one output row at a time to bound memory on large images.
    scale = min(1, 1680 / w, 1080 / h)
    tw, th = max(1, round(w*scale)), max(1, round(h*scale))
    pixels = np.memmap(rgba, "<u2", "r", shape=(h, w, 4))
    small = np.empty((th, tw, 4), "<u2")
    x = np.arange(tw+1, dtype=np.int64) * w // tw
    for i in range(th):
        top, bottom = i*h//th, (i+1)*h//th
        row = pixels[top:bottom].sum(axis=0, dtype=np.uint64)
        sums = np.add.reduceat(row, x[:-1], axis=0)
        count = (np.diff(x) * (bottom-top)).astype(np.uint64)[:, None]
        small[i] = (sums + count//2) // count
    if target.suffix == ".rgba":
        (small >> 8).astype("u1").tofile(target)
    else:
        raw = rgba.with_name("thumbnail.rgba")
        small.tofile(raw)
        write_image(raw, target, tw, th, alpha)
    return tw, th


def jpeg_archive(opt, target):
    # Component conversion and progressive previews need the regular frame pipeline.
    exe = fusion.BUILD / "ipl.exe"
    if (opt.progressive or opt.source.suffix.lower() not in (".jpg", ".jpeg", ".jfif")
            or not exe.is_file() or not (fusion.BUILD / "README.ijg").is_file()):
        return None
    with opt.source.open("rb") as source:
        if source.read(2) != b"\xff\xd8":
            return None
    result = subprocess.run([exe, "-p", opt.preset, "--backend", "cpu", opt.source, target],
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if result.returncode:
        if b"Expected 8-bit" in result.stderr:
            return None
        raise RuntimeError(result.stderr.decode("utf8", "replace").strip())
    md = inspect(target)
    return dict(width=md["width"], height=md["height"], device="cpu", alpha=False,
                preview_bytes=0, colorspace="rgb", depth=md["bits"])


def process(opt, session, work):
    rgba = work/"frame.rgba64"
    target = work/("output" + opt.output.suffix)
    if opt.encode:
        info = jpeg_archive(opt, target) if opt.pix_fmt is None else None
        if opt.pix_fmt is None and info is None:
            w, h, bits = read_image(opt.source, rgba, with_depth=True)
            info = original_rgb(session, opt, rgba, target, w, h, work, bits)
        elif opt.pix_fmt is not None:
            if opt.f:
                w, h, src = opt.w, opt.h, opt.source
            elif opt.mode in ("neural", "fusion"):
                with ThreadPoolExecutor(1) as pool:
                    ready = pool.submit(session.start, None)
                    w, h = read_image(opt.source, rgba)
                    ready.result()
                src = rgba
            else:
                w, h = read_image(opt.source, rgba)
                src = rgba
            while True:
                try:
                    info = ipl_frame.encode(src, target, w, h, opt, bool(opt.f), session)
                    break
                except fusion.TensorWorkerError:
                    if session.requested:
                        raise
                    session.drop_failed()
            info.update(pix_fmt=opt.pix_fmt, depth=opt.depth, colorspace=opt.colorspace)
        info.update(mode=opt.mode, preset=opt.preset, crf=opt.crf)
    else:
        dst = target if opt.f else rgba
        with opt.source.open("rb") as stream:
            magic = stream.read(4)
        if magic == ipl_frame.MAGIC:
            info = ipl_frame.decode(opt.source, dst, opt.f == "rawvideo", opt.preview, session)
        else:
            info = legacy(session, opt, dst, work)
        if opt.f != "rawvideo":
            rgba = dst
            depth = info["depth"] if info.get("colorspace") == "rgb" else 16
            if depth == 8 and info["alpha"]:
                a = np.memmap(rgba, "<u2", "r").reshape(-1, 4)[:, 3]
                if any(np.any(a[i:i+1048576] % 257) for i in range(0, a.size, 1048576)):
                    depth = 16
                del a
            if opt.f == "rgba64le":
                info.update(format=opt.f, png_depth=8 if depth == 8 else 16, source_bytes=opt.source.stat().st_size)
            else:
                write_image(rgba, target, info["width"], info["height"], info["alpha"], depth)
            if opt.thumbnail:
                thumb = work/("thumbnail" + opt.thumbnail.suffix.lower())
                tw, th = thumbnail(rgba, thumb, info["width"], info["height"], info["alpha"])
                info.update(thumbnail_width=tw, thumbnail_height=th)
                with opt.thumbnail.open("wb" if opt.y else "xb") as out, thumb.open("rb") as src:
                    shutil.copyfileobj(src, out)
    if session.backend:
        session.devices.add(session.backend)
    if session.devices:
        info["device"] = ",".join(sorted(session.devices))
    if opt.pipe:
        with target.open("rb") as src:
            shutil.copyfileobj(src, sys.stdout.buffer, 1 << 20)
        return dict(**info, bytes=target.stat().st_size, pipe=True)
    with TemporaryDirectory(dir=opt.output.parent) as folder:
        if target.drive != opt.output.drive:
            target = Path(shutil.copyfile(target, Path(folder)/"result"))
        if opt.y:
            target.replace(opt.output)
        else:
            target.rename(opt.output)
    return dict(**info, bytes=opt.output.stat().st_size)


def run_one(opt):
    session = fusion.Session(None if opt.device == "auto" else opt.device, batch=opt.batch_state)
    session.fine_batch = getattr(opt, "fine_batch", None)
    session.devices = set()
    session.r5_fp16 = opt.r5_fp16
    try:
        if opt.devices:
            session.requested = "d3d12-linalg"
            try:
                session.start(None)
                return dict(linalg=True, devices=list(fusion.WORKERS))
            except RuntimeError as error:
                return dict(linalg=False, reason=str(error), devices=list(fusion.WORKERS))
        parent = opt.output.parent if not opt.pipe and native_path(opt.output.parent) else None
        with TemporaryDirectory(prefix="ipl-image-", dir=parent) as temp:
            return process(opt, session, Path(temp))
    finally:
        session.close()


def folder_jobs(source, output):
    # Match the GUI's recursion and collision rules (gui/src/batch.rs).
    extensions = set("png jpg jpeg jfif bmp tif tiff webp avif jxl heic heif gif apng jp2 j2k tga ppm pgm pam qoi exr".split())
    for folder, dirs, names in os.walk(source):
        base = Path(folder)
        dirs[:] = sorted(d for d in dirs if base/d != output and
                         not getattr((base/d).lstat(), "st_file_attributes", 0) & 0x400)
        files = [base/n for n in names if Path(n).suffix[1:].lower() in extensions]
        counts = Counter(p.stem.lower() for p in files)
        expanded = set()
        for file in sorted(files, key=lambda p: (p.stem.lower(), p.name)):
            stem = file.stem.lower()
            dest = file.with_suffix(".ipl").name
            if counts[stem] > 1 or stem in expanded:
                expanded.add(file.name.lower())
                dest = file.name + ".ipl"
            yield file, output / base.relative_to(source) / dest


def encode_files(opt, files, batch):
    done = skipped = failed = size = 0
    devices = set()
    for src, dst in files:
        if dst.is_file() and not opt.y:
            skipped += 1
            continue
        job = argparse.Namespace(**vars(opt))
        job.source, job.output = src, dst
        job.fine_batch = batch
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            info = run_one(job)
        except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
            failed += 1
            print(f"{src}: {error}", file=sys.stderr)
            continue
        size += info["bytes"]
        devices.update(info["device"].split(","))
        done += 1
    return done, skipped, failed, size, devices


def run_folder(opt):
    files = folder_jobs(opt.source, opt.output)
    # Only tiled 420p10 benefits from overlapping independent images. Keep
    # a bounded number of live rasters and one native pipe per worker.
    workers = 1
    if (opt.preset in ("p1-fast", "p2") and opt.pix_fmt == "yuv420" and opt.depth == 10
            and opt.device in ("auto", "d3d12-linalg", "d3d12")):
        workers = min(3 if opt.preset == "p2" else 2, max(1, (os.cpu_count() or 1) // 10))
    if workers == 1:
        with closing(FineBatch()) as batch:
            done, skipped, failed, size, devices = encode_files(opt, files, batch)
    else:
        lock = Lock()

        def take_files():
            while True:
                with lock:
                    pair = next(files, None)
                if pair is None:
                    return
                yield pair

        def worker():
            with closing(FineBatch()) as batch:
                return encode_files(opt, take_files(), batch)

        with ThreadPoolExecutor(workers) as pool:
            tasks = [pool.submit(worker) for _ in range(workers)]
            totals = list(zip(*(task.result() for task in tasks)))
        done, skipped, failed, size = map(sum, totals[:4])
        devices = set().union(*totals[4])
    if not (done + skipped + failed):
        raise ValueError("No supported images in the input directory")
    return dict(encoded=done, skipped=skipped, failed=failed, bytes=size, device=",".join(sorted(devices)))


def main(argv=None):
    opt = options(argv)
    if opt.find_ffmpeg is not None:
        return find_ffmpeg(opt.find_ffmpeg or None)
    start = perf_counter()
    if not opt.devices and opt.folder:
        with TemporaryDirectory(prefix="ipl-batch-") as state:
            opt.batch_state = opt.batch_state or Path(state)
            result = run_folder(opt)
    else:
        result = run_one(opt)
    result["seconds"] = round(perf_counter()-start, 4)
    return result


if __name__ == "__main__":
    sys.stderr.reconfigure(encoding="utf-8")
    try:
        result = main()
        print(json.dumps(result), file=sys.stderr if result.get("pipe") else sys.stdout)
        if result.get("failed"):
            raise SystemExit(1)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
