"""Verify banded decode == whole-image decode, pixel for pixel.

Banding is only legitimate if it changes nothing about the output. g_s is a stack of
transposed convolutions; a band of latent rows must be convolved with the correct halo so
that the pixels inside the band are identical to the whole-image result.

This compares:
  * whole-image g_s output
  * banded g_s output with halo = 4 latent rows
and reports max abs difference over the full 4K raster.
"""
import gc, json, math, subprocess, sys, time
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


def whole_synth(net, latent):
    with torch.inference_mode():
        out = net.g_s(latent)
    return out


def band_synth(net, latent, lo, hi, halo):
    h_lat = latent.shape[2]
    a = max(0, lo - halo)
    b = min(h_lat, hi + halo)
    with torch.inference_mode():
        sub = latent[:, :, a:b, :]
        out = net.g_s(sub)
        del sub
    y0 = (lo - a) * 16
    y1 = y0 + (hi - lo) * 16
    return out[:, :, y0:y1, :]


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else '083de90a97cd18c79b4f5811'
    torch.set_num_threads(8)
    work = ROOT / 'work' / 'banded-verify' / name
    work.mkdir(parents=True, exist_ok=True)
    rawf = work / 'native4k.yuv'
    if not rawf.exists():
        pipe([FF, '-nostdin', '-hide_banner', '-v', 'error', '-y', '-i', SRC / f'{name}.png',
              '-vf', CONV, '-frames:v', '1', '-pix_fmt', 'yuv420p10le', '-f', 'rawvideo', str(rawf)])
    raw = rawf.read_bytes()
    net = build()
    ys, zs, zshape = encode(net, raw, W, H)
    latent = decode_latent(net, ys, zs, zshape)
    h_lat = latent.shape[2]
    print(f'latent {tuple(latent.shape)}', flush=True)

    t = time.perf_counter()
    full = whole_synth(net, latent)
    print(f'whole g_s {time.perf_counter()-t:.2f}s -> {tuple(full.shape)}', flush=True)
    full_cpu = full.to(torch.float32).cpu()
    del full
    gc.collect()

    results = []
    for halo in (0, 2, 4, 8):
        nb = 4
        edges = [round(h_lat * i / nb) for i in range(nb + 1)]
        worst = 0.0
        t = time.perf_counter()
        for i in range(nb):
            lo, hi = edges[i], edges[i + 1]
            band = band_synth(net, latent, lo, hi, halo)
            # align band into the full-frame coordinates
            y0 = lo * 16
            y1 = hi * 16
            ref = full_cpu[:, :, y0:y1, :]
            d = float((band.to(torch.float32).cpu() - ref).abs().max())
            worst = max(worst, d)
            del band, ref
            gc.collect()
        el = time.perf_counter() - t
        results.append(dict(halo=halo, max_abs_diff=worst, seconds=round(el, 2)))
        print(f'halo={halo}: max abs diff vs whole-image = {worst:.6g}   '
              f'banded g_s {el:.2f}s', flush=True)
    (work / 'verify.json').write_text(json.dumps(dict(image=name, results=results), indent=2))


if __name__ == '__main__':
    main()
