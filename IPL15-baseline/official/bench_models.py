"""Evaluate self-contained external bitstreams against the frozen NEW-20 inputs."""
from argparse import ArgumentParser
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
LAB = ROOT.parents[1]
BENCH = LAB / "IPC1-chroma/tools/nextgen_vmaf/native10"
sys.path.insert(0, str(BENCH))
from score import metric, measure

IDS = ["147971622_p0", "147973362_p0", "147977999_p0"]


def sha(path):
    with path.open("rb") as inp:
        return hashlib.file_digest(inp, "sha256").hexdigest()


def codec(*args):
    begin = perf_counter()
    run = subprocess.run([sys.executable, str(ROOT/"model_codec.py"), *map(str, args)],
                         text=True, capture_output=True)
    elapsed = perf_counter()-begin
    if run.returncode:
        raise RuntimeError(run.stdout+run.stderr)
    result = json.loads(run.stdout.splitlines()[-1])
    return result | {"cold_wall_s":elapsed}


def main():
    parser = ArgumentParser()
    parser.add_argument("model", choices=["hpcm","frappe"])
    parser.add_argument("quality")
    parser.add_argument("--id", nargs="+", choices=IDS, default=IDS)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    for item in args.id:
        directory = LAB/"IPC1-chroma/results/new20-benchmark/input"/item
        meta = json.loads((directory/"source.json").read_bytes())
        src = directory/"frame.yuv"
        assert sha(src) == meta["raw_sha"]
        w,h = meta["wh"]
        out = ROOT/"runs"/args.model/args.quality/item
        out.mkdir(parents=True, exist_ok=True)
        stream, yuv = out/"stream.bin", out/"rec.yuv"
        print(item, "encode", flush=True)
        enc = codec("encode", src, stream, "--model", args.model, "--quality", args.quality,
                    "--size", w, h, "--threads", args.threads)
        print(item, "decode", flush=True)
        dec = codec("decode", stream, yuv, "--threads", args.threads)
        a, b = [np.fromfile(path, dtype="<u2") for path in (src,yuv)]
        assert a.size == b.size == w*h*3//2 and b.max() <= 1023
        e = (a.astype(np.int32)-b.astype(np.int32))**2
        sse = [int(i.sum(dtype=np.int64)) for i in np.split(e,[w*h, w*h*5//4])]
        psnr = [10*math.log10(1023**2*n/s) if s else None for n,s in zip((w*h,w*h//4,w*h//4),sse)]
        ref = metric.Reference(directory/"view.yuv", w,h,*meta["viewport"])
        vm = measure(yuv.read_bytes(), ref, out)
        assert meta["viewport_sha"] == vm["reference_view_sha"]
        data = dict(model=args.model,quality=args.quality,id=item,wh=[w,h],input_sha=meta["raw_sha"],
                    stream_sha=sha(stream),decoded_sha=sha(yuv),bytes=stream.stat().st_size,
                    bpp=8*stream.stat().st_size/(w*h),psnr_y=psnr[0],psnr_yuv=psnr,sse=sse,
                    vmaf=vm["vmaf"],vmaf_details=vm,encode=enc,decode=dec)
        (out/"score.json").write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")
        print(item, data["bytes"], data["psnr_y"], data["vmaf"], enc["ready_wall_s"],dec["ready_wall_s"],flush=True)


if __name__ == "__main__":
    main()
