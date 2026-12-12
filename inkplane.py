"""Encode or decode a single InkPlane image."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import fusion
import progressive

ENCODER = Path(__file__).resolve().parent / "build" / "ink-d3d.exe"
VULKAN = ENCODER.with_name("ink-vk.exe" if os.name == "nt" else "ink-vk")
COMMON = {
    "INK_LINE_Y": "-16", "INK_LINE_U": "-16", "INK_LINE_V": "-16",
    "INK_LINE_DZ": "90", "INK_LINE_CFL": "0", "INK_LINE_UV_Q": "100",
    "IPC1_STEP_CARRY": "0", "INK_LINE_UV_TRELLIS": "0", "INK_LINE_FREQ": "100",
    "INK_X_MASK": "1225188913", "INK_X_REFINE": "1", "INK_X_FILTER_GRAD": "80",
    "INK_X_SEAM_GUIDE": "1", "INK_X_WIDE_RECT": "1", "INK_X_CROSS_CHROMA": "1",
    "INK_X_JOINT_CFL": "1",
}
P2 = {
    "INKPLANE_SPEED_BUDGET": "2",
    "INKPLANE_SPEED_UV_GRID": "3",
    "INKPLANE_SPEED_UMA": "1",
}
LOSSLESS_PRESETS = {
    "l1": "l1", "l1-cpu": "l1-cpu", "l1-d3d11": "l1-d3d11",
    "l1-d3d12": "l1-d3d12", "l1-vulkan": "l1-vulkan",
    "mmax": "mmax", "l2": "l2", "l3": "l3", "lossless": "l1",
}


def run(env, *arguments, exe=ENCODER):
    subprocess.run(
        [str(exe), *map(str, arguments)], env=env, check=True,
        stdout=subprocess.DEVNULL,
    )


def process(args, clean, source, work, result, regional=False):
    p1 = args.preset.startswith("p1")
    workers, grid = (1, 1) if p1 else (16, 4)
    if args.preset in ("p2-a5", "p2-r", "p2-j", "p2-t", "p2-tj", "p2-u", "p2-m", "p2-s"):
        workers = 1
    base = work / "core.ink" if p1 else result
    env = clean | COMMON
    if regional:
        env["INK_X_REGIONAL"] = "1"
    if not p1:
        env.update(P2)
    elif args.preset in ("p1-c4", "p1-f5", "p1-j5", "p1-z5", "p1-t5", "p1-tz", "p1-u5", "p1-m", "p1-s"):
        env["INK_X_REVERSE_QUANT"] = "3"
    command = "enc-fine" if args.backend == "cpu" else "enc-fine-" + args.backend
    run(env, command, args.width, args.height, args.q,
        workers, grid, "p2", source, base, "-")
    if p1:
        coded, recon = work / "cdf.ink", work / "rec.yuv"
        run(clean, "recode-coeffs", 1, 25, base, coded, recon)
        run(clean, "retune-post", 1, 285605888, 80, 14, coded, source, result, recon)
        if args.preset != "p1":
            last = {"p1-h5": 28, "p1-f5": 28, "p1-n5": 28,
                    "p1-i3": 29, "p1-j5": 29, "p1-z5": 29,
                    "p1-it": 30, "p1-t5": 30, "p1-tz": 30,
                    "p1-iu": 31, "p1-u5": 31, "p1-m": 32, "p1-s": 33}.get(args.preset, 26)
            original = result
            for mode in range(26, last + 1):
                alt = work / f"recode-{mode}.ink"
                run(clean, "recode-coeffs", 1, mode, original, alt, recon)
                if alt.stat().st_size < result.stat().st_size:
                    result = alt
        op = {"p1-c1": "retune-post", "p1-c4": "retune-post",
              "p1-f5": "retune-alf", "p1-n5": "retune-cc",
              "p1-j5": "retune-joint", "p1-z5": "retune-fine",
              "p1-t5": "retune-joint", "p1-tz": "retune-fine",
              "p1-u5": "retune-joint", "p1-m": "retune-joint", "p1-s": "retune-joint"}.get(args.preset)
        if op:
            tuned = work / "tuned.ink"
            run(clean, op, 1, 285605888, 24, 14, result, source, tuned, recon)
            result = tuned
    elif args.preset in ("p2-a5", "p2-r", "p2-j", "p2-t", "p2-tj", "p2-u", "p2-m", "p2-s"):
        tuned = work / "tuned.ink"
        op = "retune-joint" if args.preset in ("p2-j", "p2-tj") else "retune-alf"
        run(clean, op, 1, 17170432, 24, 1, base, source, tuned, work / "rec.yuv")
        result = tuned
        # A 2x2 or larger chroma grid is required by the tiled syntax.
        if args.preset != "p2-a5" and min(args.width, args.height) > 128:
            last = {"p2-t": 30, "p2-tj": 30, "p2-u": 31, "p2-m": 32, "p2-s": 33}.get(args.preset, 29)
            for mode in range(29, last + 1):
                alt = work / f"recode-{mode}.ink"
                run(clean, "recode-coeffs", 1, mode, tuned, alt, work / "rec.yuv")
                if alt.stat().st_size < result.stat().st_size:
                    result = alt
    return result


def encode_traditional(args, clean, source, work, result):
    guarded = args.preset in ("p1-g", "p1-gs")
    if guarded:
        dense = args.preset == "p1-gs"
        args.preset = "p1-s" if dense else "p1-m"
    result = process(args, clean, source, work, result)
    if guarded:
        def region_test(*extra):
            cmd = [ENCODER, "region-test-s" if dense else "region-test", args.width, args.height, source, *extra]
            return subprocess.check_output(list(map(str, cmd)), env=clean).split()[0] == b"1"

        if region_test():
            second = work / "regional"
            second.mkdir()
            trial = process(args, clean, source, second, second / "output", regional=True)
            if region_test(args.q, result, trial):
                result = trial
    return result


def encode_native(args, clean, source, work, result):
    mode = LOSSLESS_PRESETS.get(args.preset)
    w, h = args.width, args.height
    devices = [args.device] if args.device else list(fusion.WORKERS)
    if mode and (mode in ("l2", "l3") or args.bits != 16 or min(w, h) < 12 or w % 4 or h % 4):
        if args.device not in (None, "cpu"):
            raise ValueError("GPU fitting needs RGB16 and multiples of 4 starting at 12x12")
        devices = ["cpu"]
    for device in devices:
        backend = "d3d12" if device == "d3d12-linalg" else device
        env = clean | {"INK_D3D12_LINALG": "1" if device == "d3d12-linalg" else "0"}
        try:
            if mode:
                exe = VULKAN if backend == "vulkan" or not ENCODER.is_file() else ENCODER
                name = mode if mode in ("l2", "l3") else f"{mode}-{backend}"
                if name == "mmax-vulkan":
                    name = "mmax"
                if exe == VULKAN and backend not in ("vulkan", "cpu"):
                    raise FileNotFoundError(ENCODER)
                run(env, "enc-lossless", w, h, args.bits, name, source, result, exe=exe)
            else:
                opts = argparse.Namespace(**vars(args))
                opts.backend = backend
                if opts.preset == "p1-classic":
                    opts.preset = "p1"
                result = encode_traditional(opts, env, source, work, result)
            return result, device
        except (FileNotFoundError, subprocess.CalledProcessError) as error:
            if device == devices[-1] or (isinstance(error, subprocess.CalledProcessError)
                                         and not str(error.cmd[1]).startswith("enc-")):
                raise
            print(f"{device} unavailable, trying next encoder", file=sys.stderr)


def magic(path):
    with path.open("rb") as f:
        return f.read(4)


def aligned(w, h):
    return max(12, (w + 3) & ~3), max(12, (h + 3) & ~3)


def resize_border(path, w, h, width, height, stride):
    # Only RGB/A lossless GPU tiles require alignment. IPG2 keeps their visible extent.
    data = path.read_bytes()
    if len(data) != w * h * stride:
        raise ValueError("Invalid tile length")
    with path.open("wb") as f:
        for y in range(height):
            pos = min(y, h - 1) * w * stride
            row = data[pos:pos + min(w, width) * stride]
            f.write(row + row[-stride:] * max(0, width - w))


def decode_tile(args, session, clean, packet, result, alpha, work):
    exe = ENCODER if ENCODER.is_file() else VULKAN
    plane = work / "alpha.raw"
    wrapped = magic(packet) == b"ILA1"
    if wrapped or alpha:
        color = work / "color.ipl"
        run(clean, "alpha-split", packet, color, plane, exe=exe)
        packet = color
    if magic(packet) in fusion.MAGICS:
        rgb = fusion.decode(session, packet, result, work, args.workers)
    else:
        run(clean, "dec", args.workers, packet, result, exe=exe)
        rgb = magic(packet)[:2] == b"IL"
    if alpha:
        plane.replace(alpha)
    elif wrapped:
        if rgb:
            pixels, a = result.read_bytes(), plane.read_bytes()
            rgba = bytearray(len(pixels) + len(a))
            for i in range(6):
                rgba[i::8] = pixels[i::6]
            rgba[6::8], rgba[7::8] = a[::2], a[1::2]
            result.write_bytes(rgba)
        else:
            with result.open("ab") as f:
                f.write(plane.read_bytes())


def execute(args, clean, source, alpha, result, work, session):
    exe = ENCODER if ENCODER.is_file() else VULKAN
    if args.command == "alpha-pack":
        run(clean, "alpha-pack", args.width, args.height, source, alpha, result, exe=exe)
        return {}
    if args.command == "alpha-split":
        run(clean, "alpha-split", source, result, alpha, exe=exe)
        return {}
    if args.command == "dec":
        if magic(source) == progressive.MAGIC:
            def read(tile, raw, mask, w, h):
                decode_tile(args, session, clean, tile, raw, mask, tile.parent)
                with tile.open("rb") as f:
                    tag, tw, th = struct.unpack("<4sHH", f.read(8))
                if tag[:2] == b"IL" and (tw, th) != (w, h):
                    if (tw, th) != aligned(w, h):
                        raise ValueError("Invalid padded tile dimensions")
                    resize_border(raw, tw, th, w, h, 6)
                    if mask:
                        resize_border(mask, tw, th, w, h, 2)
            return progressive.decode(source, result, alpha, args.preview, read)
        if args.preview:
            raise ValueError("Packet has no progressive preview")
        decode_tile(args, session, clean, source, result, alpha, work)
        return {}

    devices = set()
    pad = args.preset in ("l1", "lossless", "mmax") and args.bits == 16 and args.device != "cpu"

    def write(raw, mask, tile, w, h):
        folder = tile.parent
        color = folder / "encoded.ipl"
        if args.preset in ("p1", "n17"):
            def residual(diff):
                opts = argparse.Namespace(**vars(args))
                opts.preset, opts.q = "p1-gs", 2 * args.q
                opts.width, opts.height = w, h
                layer, device = encode_native(opts, clean, diff, folder, folder / "residual.ink")
                devices.add(device)
                return layer.read_bytes()
            fusion.encode(session, raw, color, folder, w, h, args.q, args.preset == "p1", args.rgb, residual)
        else:
            opts = argparse.Namespace(**vars(args))
            if pad and aligned(w, h) != (w, h):
                tw, th = aligned(w, h)
                resize_border(raw, w, h, tw, th, 6)
                if mask:
                    resize_border(mask, w, h, tw, th, 2)
                w, h = tw, th
            opts.width, opts.height = w, h
            color, device = encode_native(opts, clean, raw, folder, color)
            devices.add(device)
        if mask:
            run(clean, "alpha-pack", w, h, color, mask, tile, exe=exe)
        else:
            color.replace(tile)

    meta = {}
    w, h = args.width, args.height
    if args.progressive or w > progressive.TW or h > progressive.TH or (pad and aligned(w, h) != (w, h)):
        meta = progressive.encode(source, alpha, result, w, h, args.rgb, args.progressive, write,
                                  output_rgb=args.rgb and args.preset != "p1")
    else:
        write(source, alpha, result, w, h)
    if devices:
        meta["residual_device" if args.preset == "p1" else "device"] = ",".join(sorted(devices))
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    enc = commands.add_parser("enc")
    enc.add_argument("preset", choices=("n17", *LOSSLESS_PRESETS, "p1", "p1-classic", "p2",
                                        "p1-e3", "p1-c1", "p1-c4", "p1-h5", "p1-i3", "p1-f5", "p1-n5",
                                        "p1-j5", "p1-z5", "p1-it", "p1-t5", "p1-tz",
                                        "p1-iu", "p1-u5", "p1-m", "p1-g", "p1-s", "p1-gs",
                                        "p2-a5", "p2-r", "p2-j", "p2-t", "p2-tj", "p2-u", "p2-m", "p2-s"))
    enc.add_argument("--q", type=int, help="p1: 1..800 (1..24 adds P1-GS residual), n17: 25..800, traditional: 1..512")
    enc.add_argument("--bits", type=int, choices=(10, 16), help="RGB sample depth for lossless")
    enc.add_argument("--adapter", help="native GPU adapter name fragment")
    enc.add_argument("--progressive", action="store_true", help="write a decodable preview before the native tiles")
    enc.add_argument("--rgb", action="store_true", help="supply RGB48LE instead of YUV420P10LE to fused p1")
    dec = commands.add_parser("dec")
    dec.add_argument("--workers", type=int, default=16)
    dec.add_argument("--preview", action="store_true", help="decode just the first IPG2 preview")
    for cmd in (enc, dec):
        cmd.add_argument("--device", "--backend", choices=(*fusion.WORKERS, "linalg"))
        cmd.add_argument("--n17-codec", type=Path, help="override the built-in N17 worker")
    pack = commands.add_parser("alpha-pack")
    for cmd in (enc, dec, pack, commands.add_parser("alpha-split")):
        cmd.add_argument("input", type=Path)
        cmd.add_argument("output", type=Path)
        cmd.add_argument("--alpha", type=Path, required=cmd not in (enc, dec), help="separate straight A16LE plane")
        if cmd in (enc, pack):
            cmd.add_argument("--width", type=int, default=3840)
            cmd.add_argument("--height", type=int, default=2160)
    args = parser.parse_args()
    n17 = getattr(args, "n17_codec", None)
    if n17 and (not n17.is_file() or args.device):
        parser.error("--n17-codec must exist and cannot be combined with --device")
    args.device = getattr(args, "device", None)
    if args.device == "linalg":
        args.device = "d3d12-linalg"
    source, output = args.input.resolve(), args.output.resolve()
    if source == output or (output.exists() and source.exists() and source.samefile(output)):
        parser.error("input and output must differ")
    alpha = args.alpha.resolve() if args.alpha else None
    writing_alpha = args.command in ("dec", "alpha-split") and alpha is not None
    if alpha:
        if alpha in (source, output) or (alpha.exists() and any(
                p.exists() and alpha.samefile(p) for p in (source, output))):
            parser.error("alpha, input and output must differ")
        if writing_alpha:
            if alpha.exists() or not alpha.parent.is_dir():
                parser.error("choose a new alpha file in an existing directory")
        elif not alpha.is_file() or alpha.stat().st_size != 2 * args.width * args.height:
            parser.error("alpha must be one A16LE sample per pixel")
    if args.command == "enc":
        mode = LOSSLESS_PRESETS.get(args.preset)
        if mode and mode.startswith("l1-"):
            if args.device:
                parser.error("choose either a preset suffix or --device")
            args.device, args.preset = mode[3:], "l1"
        if args.rgb and args.preset != "p1":
            parser.error("--rgb is only needed for p1")
        args.rgb = args.rgb or bool(mode) or args.preset == "n17"
        if n17 and args.preset not in ("p1", "n17"):
            parser.error("--n17-codec requires p1 or n17")
        if args.adapter and (args.preset in ("p1", "n17", "l2", "l3") or args.device == "cpu"):
            parser.error("--adapter requires a native GPU preset")
        if mode:
            if args.bits is None or args.q is not None:
                parser.error("lossless requires --bits and does not take --q")
        elif args.preset in ("p1", "n17"):
            args.q = 100 if args.q is None else args.q
            minimum = 1 if args.preset == "p1" else 25
            if args.bits is not None or not minimum <= args.q <= 800:
                parser.error(f"{args.preset} takes --q in {minimum}..800 and no --bits")
        elif args.bits is not None or args.q is None or not 1 <= args.q <= 512:
            parser.error("traditional presets require --q in 1..512")
        w, h = args.width, args.height
        if not (1 <= w <= 262144 and 1 <= h <= 262144):
            parser.error("unsupported frame dimensions (1..262144)")
        frame_bytes = 6 * w * h if args.rgb else 2 * (w * h + 2 * ((w + 1) // 2) * ((h + 1) // 2))
        if not source.is_file() or source.stat().st_size != frame_bytes:
            layout = "interleaved little-endian RGB uint16" if args.rgb else "yuv420p10le"
            parser.error(f"input must contain one {layout} frame of the specified size")
    elif args.command == "dec" and not 1 <= args.workers <= 32:
        parser.error("--workers must be in 1..32")

    clean = {key: value for key, value in os.environ.items()
             if not key.upper().startswith(("INK_", "IPC1_", "INKPLANE_"))}
    if getattr(args, "adapter", None):
        clean["INK_GPU_ADAPTER"] = args.adapter
    session = fusion.Session(args.device, n17)
    started = perf_counter()
    with TemporaryDirectory(prefix="inkplane-profile-", dir=output.parent) as directory:
        work = Path(directory)
        result = work / "output"
        plane = work / "plane" if writing_alpha else alpha
        streaming = args.command == "enc" and args.progressive
        if streaming:
            result = output.with_name(output.name + ".part")
            result.touch(exist_ok=False)
        created_alpha = False
        try:
            meta = execute(args, clean, source, plane, result, work, session)
            if writing_alpha:
                with plane.open("rb") as p, alpha.open("xb") as f:
                    created_alpha = True
                    shutil.copyfileobj(p, f)
            result.replace(output)
        except BaseException:
            if created_alpha:
                alpha.unlink(missing_ok=True)
            if streaming:
                result.unlink(missing_ok=True)
            raise
        finally:
            session.close()
    seconds = perf_counter() - started
    if session.backend:
        meta["device"] = session.backend
    with output.open("rb") as packet:
        sha = hashlib.file_digest(packet, "sha256").hexdigest()
    print(json.dumps(dict(seconds=seconds, bytes=output.stat().st_size, sha=sha, **meta)))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
