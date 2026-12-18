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
# Encoder trials only. A decoder needs no tuning parameters.
COLOR_TUNES = {
    "grain": {"INK_X_REGIONAL": "1", "INK_LINE_UV_Q": "180"},
    "broad": {"INK_X_PART": "1"},
    "flat3": {"INK_X_PART": "1", "INK_X_REGIONAL": "1", "INK_LINE_UV_Q": "165"},
    "flat4": {"INK_X_PART": "1", "INK_X_AQ": "5", "INK_X_LAMBDA_UV": "68", "INK_LINE_UV_Q": "135"},
    "lowrd": {"INK_X_PART": "1", "INK_X_LAMBDA_Y": "32", "INK_X_EDGE_RD": "96", "INK_LINE_UV_Q": "155"},
    "reverse": {},
    "steady": {"INK_X_REGIONAL": "1", "INK_X_LAMBDA_UV": "68", "INK_LINE_UV_Q": "105"},
    "subtle": {"INK_X_LAMBDA_Y": "36", "INK_X_EDGE_RD": "64"},
    "scale": {"INK_X_MS_RD": "96", "INK_X_GRID_RD": "32"},
    "wide": {"INK_X_PART": "1", "INK_X_MS_RD": "160", "INK_LINE_UV_Q": "180"},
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


def color_policy(frame, width, height):
    """Sample a fixed grid of 10-bit YUV420. No encoder output or target Q is used."""
    samples = memoryview(frame).cast("H")
    pitch = (width + 1) // 2
    u = width * height
    v = u + pitch * ((height + 1) // 2)
    count = flat = edge = detail = grain = chroma = saturation = dark = 0
    for row in range(2, height - 2, 17):
        for col in range(2, width - 2, 17):
            p = row * width + col
            y = samples[p]
            l, r = samples[p - 1], samples[p + 1]
            a, b = samples[p - width], samples[p + width]
            contrast = max(abs(l-y), abs(r-y), abs(a-y), abs(b-y))
            i = row // 2 * pitch + col // 2
            count += 1
            flat += contrast <= 2
            edge += contrast >= 32
            detail += contrast >= 8
            grain += contrast < 16 and abs(4*y-l-r-a-b) >= 12
            chroma += max(abs(samples[u+i]-samples[u+i+1]), abs(samples[v+i]-samples[v+i+1])) >= 6
            saturation += abs(samples[u+i]-512) + abs(samples[v+i]-512)
            dark += y < 160

    # Prefer the unfiltered reconstruction on dark or noisy sources.
    if grain*100 >= 3*count and edge*200 < count:
        return "grain"
    if not count or grain*100 >= 3*count or dark*10 >= count:
        return "clean"
    if edge*200 < count and detail*20 >= count:
        return "angle"
    if saturation < 20*count and flat*5 >= 4*count:
        return "lowrd" if flat*20 >= 19*count else "flat4"
    if edge*400 < count or edge*100 >= 7*count:
        return "clean"
    if detail*10 >= count:
        if saturation >= 150*count:
            return "broad"
        return "scale" if chroma*20 >= count else "clean"
    if saturation >= 70*count and flat*4 >= 3*count:
        return "flat3"
    return "broad"


def process(args, clean, source, work, result, regional=False, mesh=False):
    if args.command == "dec":
        run(clean, "dec", args.workers, source, result)
    else:
        p1 = args.preset.startswith("p1")
        workers, grid = (1, 1) if p1 else (16, 4)
        if args.preset in ("p2-a5", "p2-r", "p2-j", "p2-t", "p2-tj", "p2-u", "p2-m", "p2-s"):
            workers = 1
        base = work / "core.ink" if p1 else result
        env = clean | COMMON
        if args.angle:
            env.update(INK_X_LEAN="1", INK_X_PART="1")
        if args.color:
            env.update(INK_X_SURFACE="3", INK_FIELD_MASK=str(args.field_mask), INK_FIELD_LIMIT=str(args.field_limit), INK_LINE_UV_Q="145" if args.q > 10 else "115")
            if args.color_tune:
                env["INK_X_REVERSE_QUANT"] = "3"
                env.update(COLOR_TUNES[args.color_tune])
                if args.q <= 10 and args.color_tune != "grain":
                    env["INK_LINE_UV_Q"] = "115"
        if regional:
            env["INK_X_REGIONAL"] = "1"
        if mesh:
            env.update(INK_X_SURFACE="1", INK_X_EDGE_RD="128", INK_X_UV_EDGE_RD="96", INK_LINE_UV_Q="70")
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
    enc.add_argument("preset", choices=("p1", "p2", "p1-e3", "p1-c1", "p1-c4",
                                        "p1-h5", "p1-i3", "p1-f5", "p1-n5",
                                        "p1-j5", "p1-z5", "p1-it", "p1-t5", "p1-tz",
                                        "p1-iu", "p1-u5", "p1-m", "p1-g", "p1-s", "p1-gs", "p1-gc", "p1-gm", "p1-gt", "p1-color", "p1-auto",
                                        "p2-a5", "p2-r", "p2-j", "p2-t", "p2-tj", "p2-u", "p2-m", "p2-s", "p2-tc"))
    enc.add_argument("input", type=Path)
    enc.add_argument("output", type=Path)
    enc.add_argument("--color-tune", choices=tuple(COLOR_TUNES), help="p1-color encoder trial")
    enc.add_argument("--color-entropy", choices=("mix", "phase"), help="p1-color causal entropy coding, optionally after phase recoding")
    enc.add_argument("--field-mask", type=int, choices=range(32), default=31, help="p1-color model bit mask")
    enc.add_argument("--field-limit", type=int, choices=(64,128,256), default=256)
    enc.add_argument("--color-finish", type=int, choices=range(4), default=3, help="p1-color only: 0 off, 1 detail, 2 smooth ramps, 3 dither ramps")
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
    automatic = args.command == "enc" and args.preset == "p1-auto"
    if args.command == "enc":
        if automatic and (args.field_mask != 31 or args.color_finish != 3 or args.field_limit != 256):
            parser.error("p1-auto selects its own field and finish settings")
        if (args.color_tune or args.color_entropy) and args.preset != "p1-color":
            parser.error("color trials require p1-color")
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
        started = perf_counter()
        policy = color_policy(source.read_bytes(), w, h) if automatic else None
        args.angle = policy == "angle"
        if args.angle:
            args.preset = "p1-gc"
        elif automatic:
            args.preset = "p1-color"
            args.color_tune = "broad" if policy == "clean" else policy
            args.field_mask = 0
            args.color_finish = {"clean": 0, "grain": 0, "scale": 1}.get(policy, 3)
            args.color_entropy = "phase"
        args.color = args.command == "enc" and args.preset == "p1-color"
        template = args.color or (args.command == "enc" and args.preset == "p1-gt")
        adaptive = template or (args.command == "enc" and args.preset == "p1-gm")
        compact = adaptive or (args.command == "enc" and args.preset in ("p1-gc", "p2-tc"))
        if compact:
            args.preset = "p1-gs" if args.preset != "p2-tc" else "p2-s"
        guarded = args.command == "enc" and args.preset in ("p1-g", "p1-gs")
        if guarded:
            dense = args.preset == "p1-gs"
            args.preset = "p1-s" if dense else "p1-m"

        if args.color:
            args.preset = "p1"

        def region_test(*extra):
            cmd = [ENCODER, "region-test-s" if dense else "region-test", args.width, args.height, source, *extra]
            return subprocess.check_output(list(map(str, cmd)), env=clean).split()[0] == b"1"

        def candidate(folder, mesh=False):
            packet = process(args, clean, source, folder, folder / "output", mesh=mesh)
            if guarded and not args.color and region_test():
                second = folder / "regional"
                second.mkdir()
                trial = process(args, clean, source, second, second / "output", regional=True, mesh=mesh)
                if region_test(args.q, packet, trial):
                    packet = trial
            if not compact:
                return packet
            first = folder / "compact.ink"
            run(clean, "compact-header", packet, first)
            if guarded or min(args.width, args.height) > 128:
                recoded, alt = folder / "context.ink", folder / "compact-context.ink"
                run(clean, "recode-coeffs", 1, 34, packet, recoded, folder / "context.yuv")
                run(clean, "compact-header", recoded, alt)
                if alt.stat().st_size < first.stat().st_size:
                    return alt
            return first

        result = candidate(work)
        if adaptive and not args.color:
            cmd = [ENCODER, "mesh-test", args.width, args.height, source]
            counts = list(map(int, subprocess.check_output(list(map(str, cmd)), env=clean).split()))
            if all(total and 2 * fit >= total for fit, total in zip(counts[::2], counts[1::2])):
                folder = work / "mesh"
                folder.mkdir()
                trial = candidate(folder, mesh=True)
                if region_test(args.q, result, trial):
                    result = trial
        if template:
            full, short = work / "template.ink", work / "compact-template.ink"
            run(clean, "recode-coeffs", 1, 36, result, full, work / "template.yuv")
            run(clean, "compact-header", full, short)
            if short.stat().st_size < result.stat().st_size:
                result = short
        if args.color and args.q >= 64 and args.field_mask == 31:
            # At coarse quantization native skip can beat even a short surface.
            folder = work / "native"
            folder.mkdir()
            args.field_mask = 0
            native = candidate(folder)
            if native.stat().st_size < result.stat().st_size:
                result = native
        if args.color:
            with result.open("r+b") as packet:
                if packet.read(4) != b"ICRE":
                    raise ValueError("unexpected field packet")
                packet.seek(3)
                packet.write(bytes([69 + args.color_finish]))
        if args.angle or (args.color and args.color_entropy):
            source_packet = result
            if args.angle or args.color_entropy == "phase":
                full, short = work / "phase.full", work / "phase.ink"
                run(clean, "recode-coeffs", 1, 39, result, full, work / "phase.yuv")
                run(clean, "compact-header", full, short)
                if args.color:
                    with short.open("r+b") as packet:
                        if packet.read(4) != b"ICRE":
                            raise ValueError("unexpected phase packet")
                        packet.seek(3)
                        packet.write(bytes([69 + args.color_finish]))
                source_packet = short
            mixed = work / "mixed.ink"
            run(clean, "color-mix", source_packet, mixed)
            if mixed.stat().st_size < result.stat().st_size:
                result = mixed
        result.replace(output)
        seconds = perf_counter() - started
    with output.open("rb") as packet:
        sha = hashlib.file_digest(packet, "sha256").hexdigest()
    stats = {"seconds": seconds, "bytes": output.stat().st_size, "sha": sha}
    if automatic:
        stats["policy"] = policy
    print(json.dumps(stats))


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
