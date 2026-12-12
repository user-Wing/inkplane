"""Encode or decode a single InkPlane image."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter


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
    if args.command == "dec":
        run(clean, "dec", args.workers, source, result)
    else:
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
        run(env, "enc-fine-d3d12", args.width, args.height, args.q,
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    enc = commands.add_parser("enc")
    enc.add_argument("preset", choices=("n17", *LOSSLESS_PRESETS, "p1", "p2", "p1-e3", "p1-c1", "p1-c4",
                                        "p1-h5", "p1-i3", "p1-f5", "p1-n5",
                                        "p1-j5", "p1-z5", "p1-it", "p1-t5", "p1-tz",
                                        "p1-iu", "p1-u5", "p1-m", "p1-g", "p1-s", "p1-gs",
                                        "p2-a5", "p2-r", "p2-j", "p2-t", "p2-tj", "p2-u", "p2-m", "p2-s"))
    enc.add_argument("input", type=Path)
    enc.add_argument("output", type=Path)
    enc.add_argument("--q", type=int, metavar="1..512")
    enc.add_argument("--bits", type=int, choices=(10, 16), help="RGB sample depth for lossless")
    enc.add_argument("--backend", choices=("linalg", "d3d12", "vulkan", "d3d11"),
                     help="force a GPU path for mmax or l1")
    enc.add_argument("--adapter", help="match a GPU name, e.g. 4070 or 610M")
    enc.add_argument("--width", type=int, default=3840)
    enc.add_argument("--height", type=int, default=2160)
    enc.add_argument("--alpha", type=Path, help="full-resolution straight A16LE plane")
    dec = commands.add_parser("dec")
    dec.add_argument("input", type=Path)
    dec.add_argument("output", type=Path)
    dec.add_argument("--workers", type=int, default=16)
    dec.add_argument("--alpha", type=Path, help="write A16LE separately from the color raster")
    for cmd in (enc, dec):
        cmd.add_argument("--n17-codec", type=Path, help="path to the matching N17B or N17L executable")
    for name in ("alpha-pack", "alpha-split"):
        cmd = commands.add_parser(name)
        cmd.add_argument("input", type=Path)
        cmd.add_argument("output", type=Path)
        cmd.add_argument("--alpha", type=Path, required=True, help="A16LE plane")
        if name == "alpha-pack":
            cmd.add_argument("--width", type=int, default=3840)
            cmd.add_argument("--height", type=int, default=2160)
    args = parser.parse_args()
    n17 = getattr(args, "n17_codec", None)
    if n17 and not n17.is_file():
        parser.error("N17 codec not found")
    vulkan = os.name != "nt" or not ENCODER.is_file()
    if args.command == "enc":
        mode = LOSSLESS_PRESETS.get(args.preset)
        if (args.preset == "n17") != bool(n17):
            parser.error("use preset n17 and --n17-codec together")
        if args.backend and mode not in ("l1", "mmax"):
            parser.error("--backend requires mmax or l1")
        if args.adapter and mode not in ("l1", "mmax", "l1-d3d11", "l1-d3d12", "l1-vulkan"):
            parser.error("--adapter requires a GPU preset")
        if args.backend == "vulkan" or (vulkan and not args.backend and mode in ("l1", "mmax")):
            mode = "mmax-vulkan" if mode == "mmax" else "l1-vulkan"
        elif args.backend:
            mode += "-" + ("d3d12" if args.backend == "linalg" else args.backend)
        vulkan = mode in ("l1-vulkan", "mmax-vulkan") or (vulkan and (n17 is not None or mode in ("l1-cpu", "l2", "l3")))
        if mode == "mmax-vulkan":
            mode = "mmax"
    if vulkan and not VULKAN.is_file():
        parser.error("Vulkan encoder missing; run python tools/build_vulkan.py first")
    if not vulkan and not ENCODER.is_file():
        parser.error("build/ink-d3d.exe is missing; run build.cmd first")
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
        lossless = args.preset in LOSSLESS_PRESETS
        if n17:
            if (args.width, args.height) != (3840, 2160) or args.q is not None or args.bits is not None:
                parser.error("n17 requires 3840x2160 RGB48LE without --q or --bits")
        elif lossless:
            if args.bits is None or args.q is not None:
                parser.error("lossless requires --bits and does not take --q")
        elif args.bits is not None or args.q is None or not 1 <= args.q <= 512:
            parser.error("p1 and p2 require --q in 1..512")
        w, h = args.width, args.height
        if not (1 <= w <= 65535 and 1 <= h <= 65535 and w * h <= 50_000_000):
            parser.error("unsupported frame dimensions")
        frame_bytes = 6 * w * h if lossless or n17 else 2 * (w * h + 2 * ((w + 1) // 2) * ((h + 1) // 2))
        if not source.is_file() or source.stat().st_size != frame_bytes:
            layout = "interleaved little-endian RGB uint16" if lossless or n17 else "yuv420p10le"
            parser.error(f"input must contain one {layout} frame of the specified size")
    elif args.command == "dec" and not 1 <= args.workers <= 32:
        parser.error("--workers must be in 1..32")

    clean = {
        key: value for key, value in os.environ.items()
        if not key.upper().startswith(("INK_", "IPC1_", "INKPLANE_"))
    }
    with TemporaryDirectory(prefix="inkplane-profile-", dir=output.parent) as directory:
        work = Path(directory)
        result = work / "output"
        started = perf_counter()
        exe = VULKAN if vulkan else ENCODER
        plane = work / "alpha.raw"
        if args.command == "alpha-pack":
            run(clean, "alpha-pack", args.width, args.height, source, alpha, result, exe=exe)
        elif args.command == "alpha-split":
            run(clean, "alpha-split", source, result, plane, exe=exe)
        elif args.command == "dec":
            wrapped = False
            if n17:
                with source.open("rb") as f:
                    wrapped = f.read(4) == b"ILA1"
            if writing_alpha or wrapped:
                color = work / "color.ipl"
                run(clean, "alpha-split", source, color, plane, exe=exe)
                source = color
            if n17:
                result = work / "decoded.rgb16"
                run(clean, "decode", source, result, exe=n17.resolve())
                if result.stat().st_size != 3840 * 2160 * 6:
                    parser.error("expected one decoded N17 RGB48LE frame")
                if wrapped and not writing_alpha:
                    rgb, a = result.read_bytes(), plane.read_bytes()
                    rgba = bytearray(len(rgb) + len(a))
                    for i in range(6):
                        rgba[i::8] = rgb[i::6]
                    rgba[6::8], rgba[7::8] = a[::2], a[1::2]
                    result.write_bytes(rgba)
            else:
                run(clean, "dec", args.workers, source, result, exe=exe)
        elif n17:
            result = work / "color.n17"
            run(clean, "encode", source, result, exe=n17.resolve())
        elif args.preset in LOSSLESS_PRESETS:
            for key in ("INK_GPU_ADAPTER", "INK_D3D12_LINALG"):
                if key in os.environ:
                    clean[key] = os.environ[key]
            if args.adapter:
                clean["INK_GPU_ADAPTER"] = args.adapter
            if args.backend in ("linalg", "d3d12"):
                clean["INK_D3D12_LINALG"] = "1" if args.backend == "linalg" else "0"
            run(clean, "enc-lossless", w, h, args.bits, mode, source, result,
                exe=VULKAN if vulkan else ENCODER)
        else:
            guarded = args.command == "enc" and args.preset in ("p1-g", "p1-gs")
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
        if args.command == "enc" and alpha:
            wrapped = work / "alpha.ipl"
            run(clean, "alpha-pack", w, h, result, alpha, wrapped, exe=exe)
            result = wrapped
        if writing_alpha:
            with alpha.open("xb") as f:
                f.write(plane.read_bytes())
        result.replace(output)
        seconds = perf_counter() - started
    with output.open("rb") as packet:
        sha = hashlib.file_digest(packet, "sha256").hexdigest()
    print(json.dumps({"seconds": seconds, "bytes": output.stat().st_size, "sha": sha}))


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
