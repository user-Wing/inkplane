"""Encode or decode a single native 10-bit YUV420 frame."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter


ENCODER = Path(__file__).resolve().parent / "build" / "ink-d3d.exe"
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


def run(env, *arguments):
    subprocess.run(
        [str(ENCODER), *map(str, arguments)], env=env, check=True,
        stdout=subprocess.DEVNULL,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    enc = commands.add_parser("enc")
    enc.add_argument("preset", choices=("p1", "p2"))
    enc.add_argument("input", type=Path)
    enc.add_argument("output", type=Path)
    enc.add_argument("--q", type=int, required=True, metavar="1..512")
    enc.add_argument("--width", type=int, default=3840)
    enc.add_argument("--height", type=int, default=2160)
    dec = commands.add_parser("dec")
    dec.add_argument("input", type=Path)
    dec.add_argument("output", type=Path)
    dec.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if not ENCODER.is_file():
        parser.error("build/ink-d3d.exe is missing; run build.cmd first")
    source, output = args.input.resolve(), args.output.resolve()
    if source == output or (output.exists() and source.exists() and source.samefile(output)):
        parser.error("input and output must differ")
    if args.command == "enc":
        if not 1 <= args.q <= 512:
            parser.error("--q must be in 1..512")
        w, h = args.width, args.height
        if not (1 <= w <= 65535 and 1 <= h <= 65535 and w * h <= 50_000_000):
            parser.error("unsupported frame dimensions")
        frame_bytes = 2 * (w * h + 2 * ((w + 1) // 2) * ((h + 1) // 2))
        if not source.is_file() or source.stat().st_size != frame_bytes:
            parser.error("input must contain one yuv420p10le frame of the specified size")
    elif not 1 <= args.workers <= 32:
        parser.error("--workers must be in 1..32")

    clean = {
        key: value for key, value in os.environ.items()
        if not key.upper().startswith(("INK_", "IPC1_", "INKPLANE_"))
    }
    with TemporaryDirectory(prefix="inkplane-profile-", dir=output.parent) as directory:
        work = Path(directory)
        result = work / "output"
        started = perf_counter()
        if args.command == "dec":
            run(clean, "dec", args.workers, source, result)
        else:
            p1 = args.preset == "p1"
            workers, grid = (1, 1) if p1 else (16, 4)
            base = work / "core.ink" if p1 else result
            env = clean | COMMON
            if not p1:
                env.update(P2)
            run(env, "enc-fine-d3d12", args.width, args.height, args.q,
                workers, grid, "p2", source, base, "-")
            if p1:
                coded, recon = work / "cdf.ink", work / "rec.yuv"
                run(clean, "recode-coeffs", 1, 25, base, coded, recon)
                run(clean, "retune-post", 1, 285605888, 80, 14, coded, source, result, recon)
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
