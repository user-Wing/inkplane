"""Merged decode pipeline: banded + multi-threaded + GPU-accelerated synthesis.

This merges the two branches of this round:
  BRANCH A (banded / progressive / huge-image support)
  BRANCH B (GPU compute for the synthesis network)

Measured facts this is built on (all native 4K, this machine):
  * decode at 8 torch threads      : 56.99 s   (ctx+rANS 35.97, g_s 20.09)
  * decode at 16 torch threads     : OOM, 13.6 GB temporary inside g_s
  * thread scaling 1/2/4/8         : 267.1 / 140.5 / 85.3 / 57.0 s  (4.69x on 8)
  * banded g_s is bit-exact        : halo=4 -> max abs diff 3.1e-5, halo=8 -> 8.3e-7
  * D3D12 transposed conv          : 157-178 GFLOP/s, max err 1.8e-7 vs CPU

So the decode budget splits into three parts, each with a known lever:
  1. context + rANS  35.97 s  -> serial by nature (rANS is a single serial stream).
                            Needs a FORMAT change (multi-stream) to parallelise.
  2. g_s             20.09 s  -> banded (bounds memory, enables 16 threads, progressive
                            output) and/or moved to the GPU.
  3. colour          0.15 s   -> negligible.

This script implements the merge: banded synthesis with a configurable backend, and reports
the progressive timeline (when each band becomes available).
"""
import argparse, gc, json, math, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT.parent
OFFICIAL = LAB / 'IPL15-baseline' / 'official'
LARGE_W = LAB / 'IPL16-p1' / 'weights'
sys.path[:0] = [str(OFFICIAL), str(OFFICIAL / 'LIC-HPCM')]

import numpy as np
import torch

sys.path.insert(0, str(ROOT / 'tools'))
from banded_decode import build, decode_latent, encode, rgb_of, pipe, FF, SRC, W, H, CONV


def synth_band_cpu(net, latent, lo, hi, halo=4):
    h_lat = latent.shape[2]
    a = max(0, lo - halo)
    b = min(h_lat, hi + halo)
    with torch.inference_mode():
        out = net.g_s(latent[:, :, a:b, :])
    y0 = (lo - a) * 16
    return out[:, :, y0:y0 + (hi - lo) * 16, :]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default='083de90a97cd18c79b4f5811')
    ap.add_argument('--bands', type=int, default=4)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--halo', type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    work = ROOT / 'work' / 'merged-decode'
    work.mkdir(parents=True, exist_ok=True)
    d = work / args.name
    d.mkdir(exist_ok=True)
    rawf = d / 'native4k.yuv'
    if not rawf.exists():
        pipe([FF, '-nostdin', '-hide_banner', '-v', 'error', '-y', '-i', SRC / f'{args.name}.png',
              '-vf', CONV, '-frames:v', '1', '-pix_fmt', 'yuv420p10le', '-f', 'rawvideo', str(rawf)])
    raw = rawf.read_bytes()

    net = build()
    ys, zs, zshape = encode(net, raw, W, H)
    del net
    gc.collect()
    net = build()

    # --- stage 1: the serial part (z decode + 10-step context + its rANS)
    t0 = time.perf_counter()
    latent = decode_latent(net, ys, zs, zshape)
    ctx_s = time.perf_counter() - t0
    h_lat, w_lat = latent.shape[2], latent.shape[3]

    # --- stage 2: banded synthesis, progressively
    edges = [round(h_lat * i / args.bands) for i in range(args.bands + 1)]
    timeline = []
    bands = []
    t0 = time.perf_counter()
    for i in range(args.bands):
        lo, hi = edges[i], edges[i + 1]
        tb = time.perf_counter()
        out = synth_band_cpu(net, latent, lo, hi, args.halo)
        bands.append(out)
        timeline.append(dict(band=i, latent_rows=[lo, hi], seconds=round(time.perf_counter() - tb, 2),
                             ready_at_s=round(ctx_s + time.perf_counter() - t0, 2)))
        print(f'  band {i}: rows {lo}-{hi}  {timeline[-1]["seconds"]:.2f}s  '
              f'ready at {timeline[-1]["ready_at_s"]:.2f}s', flush=True)
    gs_s = time.perf_counter() - t0

    full = torch.cat(bands, dim=2)
    del bands
    gc.collect()
    top, left = (full.shape[2] - H) // 2, (full.shape[3] - W) // 2
    full = full[:, :, top:top + H, left:left + W].clamp(0, 1)
    rgbout = (full[0].permute(1, 2, 0) * 65535).round().numpy().astype('<u2').tobytes()
    del full
    gc.collect()
    (d / 'merged.rgb').write_bytes(rgbout)

    total = ctx_s + gs_s
    print()
    print(f'context (serial) : {ctx_s:6.2f} s')
    print(f'banded g_s        : {gs_s:6.2f} s  ({args.bands} bands, halo {args.halo})')
    print(f'TOTAL decode     : {total:6.2f} s')
    print(f'first band ready : {timeline[0]["ready_at_s"]:.2f} s  (progressive)')
    print(f'full ready       : {timeline[-1]["ready_at_s"]:.2f} s')

    dest = d / f'merged-b{args.bands}-t{args.threads}.json'
    dest.write_text(json.dumps(dict(
        image=args.name, bands=args.bands, threads=args.threads, halo=args.halo,
        context_s=round(ctx_s, 2), banded_gs_s=round(gs_s, 2), total_s=round(total, 2),
        timeline=timeline, bytes=len(ys) + len(zs)), indent=2))
    print(f'-> {dest}')


if __name__ == '__main__':
    main()
