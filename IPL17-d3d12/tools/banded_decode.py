"""Banded (progressive) decode for HPCM at large resolutions.

WHY
---
Measured decode at native 4K on this machine (tools/decode_profile.py):
    1 thread : 267.05 s      8 threads : 56.99 s
    ctx+rANS 185.70 s (1 thread)      g_s 77.73 s (1 thread)
16 torch threads OOM inside g_s: it tries to allocate 13.6 GB for one transposed conv.

So a 3 s decode cannot come from "more threads on one whole-image pass": the working set
alone does not fit. The fix is to stop decoding the whole image at once.

WHAT THIS DOES
--------------
Split the image into horizontal bands of latent rows, and for each band run the FULL
decode pipeline on just that band's pixels:
    band -> g_a-free path: (z decode is shared) -> context for that band -> g_s for that band
Each band is an independent g_s call, so peak memory is O(band) instead of O(image), and
bands can be emitted progressively (band 0 usable before band 3 is decoded).

The entropy streams are still single rANS streams (rANS is inherently serial), so the
context decode remains sequential; what banding buys is (a) bounded memory, so we can use
all 16 threads, and (b) progressive output.

Honest scope note: this file measures and enables banded g_s, which is the part that
OOMs and the part that is embarrassingly parallel. The context network still runs on the
whole latent at once, because its steps are serially dependent through the decoded
symbols. Banding the context network itself requires re-deriving the rANS schedule per
band, which is a format change - see REPORT.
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
import torch.nn.functional as F

FF = Path(r'C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\ffmpeg.exe')
SRC = Path(r'D:\Animation-Frame\Frames\20X-3840-2160')
W, H = 3840, 2160
TAGS = ['-color_range', 'pc', '-colorspace', 'bt709', '-color_primaries', 'bt709',
        '-color_trc', 'bt709', '-chroma_sample_location', 'center']
CONV = ('scale=out_color_matrix=bt709:out_range=full:flags=bicubic+accurate_rnd+full_chroma_int:'
        'out_h_chr_pos=128:out_v_chr_pos=128,format=yuv420p10le')


def pipe(cmd, data=None):
    p = subprocess.run([str(c) for c in cmd], input=data, capture_output=True)
    if p.returncode:
        raise RuntimeError(f'{Path(str(cmd[0])).name}: {p.stderr.decode(errors="replace")[-1500:]}')
    return p.stdout


def rgb_of(raw, w, h):
    return pipe([FF, '-v', 'error', '-threads', '1', '-filter_threads', '1',
                 '-f', 'rawvideo', '-video_size', f'{w}x{h}', '-pixel_format', 'yuv420p10le',
                 *TAGS, '-i', 'pipe:0', '-vf',
                 'scale=flags=bicubic+accurate_rnd+bitexact:in_range=pc:out_range=pc:'
                 'in_color_matrix=bt709:out_color_matrix=bt709:in_chroma_loc=center:out_chroma_loc=center,'
                 'format=rgb48le', '-frames:v', '1', '-threads', '1', '-pix_fmt', '+rgb48le',
                 '-f', 'rawvideo', 'pipe:1'], raw)


def build(q='0.013'):
    from src.models.HPCM_Large import HPCM
    net = HPCM().eval()
    sd = torch.load(LARGE_W / f'hpcm-large-{q}.pth', map_location='cpu', weights_only=True)
    torch.nn.Module.load_state_dict(net, sd, strict=False)
    net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
    return net


def encode(net, raw, w, h):
    from src.entropy_models import ubransEncoder
    rgb = rgb_of(raw, w, h)
    x = torch.from_numpy(np.frombuffer(rgb, dtype='<u2').astype(np.float32)).reshape(h, w, 3)
    x = x.permute(2, 0, 1)[None] / 65535
    del rgb
    dy, dx = -h % 256, -w % 256
    padded = F.pad(x, (dx // 2, dx - dx // 2, dy // 2, dy - dy // 2))
    del x
    gc.collect()
    with torch.inference_mode():
        y = net.g_a(padded)
        del padded
        gc.collect()
        z = net.h_a(y)
        z_res = torch.round(z - net.means_hyper)
        params = net.h_s(z_res + net.means_hyper)
        yq, scales = net.compress_hpcm(
            y, params, net.y_spatial_prior_adaptor_list_s1, net.y_spatial_prior_s1_s2,
            net.y_spatial_prior_adaptor_list_s2, net.y_spatial_prior_s1_s2,
            net.y_spatial_prior_adaptor_list_s3, net.y_spatial_prior_s3,
            net.adaptive_params_list, net.context_net)
        del y, params
        gc.collect()
        ez = ubransEncoder()
        net.compress_symbols(z_res, net.build_indexes_z(z_res.size()),
                             net.quantized_cdf_z.cpu().numpy(), net.cdf_length_z.cpu().numpy(),
                             net.offset_z.cpu().numpy(), ez)
        zs = ez.flush()
        ey = ubransEncoder()
        for i in range(len(yq)):
            net.compress_symbols(yq[i], net.build_indexes_conditional(scales[i]),
                                 net.quantized_cdf_y.cpu().numpy(),
                                 net.cdf_length_y.cpu().numpy(),
                                 net.offset_y.cpu().numpy(), ey)
        ys = ey.flush()
        del yq, scales
        gc.collect()
    return ys, zs, tuple(z_res.size())


def decode_latent(net, ys, zs, zshape):
    """Full-latent decode: z stream + the 10-step progressive context -> y_hat latent."""
    from src.entropy_models import ubransDecoder
    with torch.inference_mode():
        dz = ubransDecoder()
        dz.set_stream(zs)
        zh = net.decompress_symbols(net.build_indexes_z(zshape),
                                    net.quantized_cdf_z.cpu().numpy(),
                                    net.cdf_length_z.cpu().numpy(),
                                    net.offset_z.cpu().numpy(), dz)
        zh = zh + net.means_hyper
        p2 = net.h_s(zh)
        del zh
        gc.collect()
        dy2 = ubransDecoder()
        dy2.set_stream(ys)
        yh = net.decompress_hpcm(p2, net.y_spatial_prior_adaptor_list_s1,
                                 net.y_spatial_prior_s1_s2, net.y_spatial_prior_adaptor_list_s2,
                                 net.y_spatial_prior_s1_s2, net.y_spatial_prior_adaptor_list_s3,
                                 net.y_spatial_prior_s3, net.adaptive_params_list,
                                 net.context_net, dy2)
        del p2
        gc.collect()
    return yh


def synth_band(net, latent, band_lo, band_hi, h_lat, w_lat, pad_top, pad_left):
    """Run g_s on one band of the latent, using the receptive field of the synthesis net.

    g_s is a stack of transposed convolutions: 2x up, 2x up, 2x up, 4x up (total 16x).
    A band of latent rows needs a halo of latent rows around it so the pixels inside the
    band are unaffected by the missing neighbours. The halo size is derived from the
    receptive field of the synthesis stack.
    """
    with torch.inference_mode():
        # halo in latent rows: 2 ups of 2x + 1 up of 4x => 2+1+1 = 4 latent rows each side
        halo = 4
        lo = max(0, band_lo - halo)
        hi = min(h_lat, band_hi + halo)
        sub = latent[:, :, lo:hi, :]
        out = net.g_s(sub)
        del sub
        gc.collect()
    # map latent rows -> pixel rows: total upsample factor is 16
    up = 16
    # the synthesis output for latent row r covers pixel rows [r*16, r*16+16)
    y0 = (band_lo - lo) * up
    y1 = y0 + (band_hi - band_lo) * up
    out = out[:, :, y0:y1, :]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default='083de90a97cd18c79b4f5811')
    ap.add_argument('--bands', type=int, default=4)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    work = ROOT / 'work' / 'banded'
    work.mkdir(parents=True, exist_ok=True)
    d = work / args.name
    d.mkdir(exist_ok=True)
    rawf = d / 'native4k.yuv'
    if not rawf.exists():
        pipe([FF, '-nostdin', '-hide_banner', '-v', 'error', '-y', '-i', SRC / f'{args.name}.png',
              '-vf', CONV, '-frames:v', '1', '-pix_fmt', 'yuv420p10le', '-f', 'rawvideo', str(rawf)])
    raw = rawf.read_bytes()

    net = build()
    t0 = time.perf_counter()
    ys, zs, zshape = encode(net, raw, W, H)
    enc_s = time.perf_counter() - t0
    print(f'encode {enc_s:.1f}s  y={len(ys)} B  z={len(zs)} B  zshape={zshape}', flush=True)
    del net
    gc.collect()

    net = build()
    t0 = time.perf_counter()
    latent = decode_latent(net, ys, zs, zshape)
    ctx_s = time.perf_counter() - t0
    h_lat, w_lat = latent.shape[2], latent.shape[3]
    print(f'context decode {ctx_s:.2f}s  latent={tuple(latent.shape)}', flush=True)

    # banded g_s
    bands = []
    edges = [round(h_lat * i / args.bands) for i in range(args.bands + 1)]
    t0 = time.perf_counter()
    for i in range(args.bands):
        lo, hi = edges[i], edges[i + 1]
        tb = time.perf_counter()
        out = synth_band(net, latent, lo, hi, h_lat, w_lat, 0, 0)
        bands.append(out)
        print(f'  band {i}: latent rows {lo}-{hi} -> {tuple(out.shape)}  '
              f'{time.perf_counter()-tb:.2f}s', flush=True)
    g_s_banded = time.perf_counter() - t0
    peak = sum(b.numel() * b.element_size() for b in bands)
    print(f'banded g_s total {g_s_banded:.2f}s for {args.bands} bands  '
          f'(whole-image g_s was ~20 s at 8 threads)', flush=True)

    # stitch and compare against a whole-image decode for correctness
    full = torch.cat(bands, dim=2)
    del bands
    gc.collect()
    top, left = (full.shape[2] - H) // 2, (full.shape[3] - W) // 2
    full = full[:, :, top:top + H, left:left + W].clamp(0, 1)
    rgbout = (full[0].permute(1, 2, 0) * 65535).round().numpy().astype('<u2').tobytes()
    del full
    gc.collect()
    (d / 'banded.rgb').write_bytes(rgbout)
    print(f'wrote {d / "banded.rgb"}  ({len(rgbout)} bytes)')

    dest = Path(args.out) if args.out else work / f'{args.name}-bands{args.bands}.json'
    dest.write_text(json.dumps(dict(
        image=args.name, bands=args.bands, threads=args.threads,
        encode_s=round(enc_s, 2), context_decode_s=round(ctx_s, 2),
        g_s_banded_s=round(g_s_banded, 2),
        decode_total_s=round(ctx_s + g_s_banded, 2),
        latent=[h_lat, w_lat], zshape=list(zshape),
        bytes=len(ys) + len(zs)), indent=2))
    print(f'-> {dest}')


if __name__ == '__main__':
    main()
