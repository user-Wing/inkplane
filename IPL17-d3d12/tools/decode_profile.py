"""Decode-side profiling for HPCM at native 4K.

Answers, with measurements rather than guesses:
  1. What fraction of decode time is the context network vs the rANS entropy decode?
  2. How much does the decode scale with CPU threads (torch intra-op)?
  3. Does the decode have any structure that allows spatial parallelism?
  4. What is the floor for a 3 s budget on this machine?

Decode stages measured:
  dec_hyper   : z stream rANS decode + h_s
  dec_ctx     : the 10-step progressive context, INCLUDING its rANS calls
  g_s         : synthesis transform
  colour      : rgb48 -> yuv420p10le
"""
import argparse, gc, json, math, os, subprocess, sys, time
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


def yuv_of(rgb, w, h):
    return pipe([FF, '-v', 'error', '-threads', '1', '-filter_threads', '1',
                 '-f', 'rawvideo', '-video_size', f'{w}x{h}', '-pixel_format', 'rgb48le',
                 '-i', 'pipe:0', '-vf',
                 'scale=flags=bicubic+accurate_rnd+bitexact:in_range=pc:out_range=pc:'
                 'in_color_matrix=bt709:out_color_matrix=bt709:in_chroma_loc=center:out_chroma_loc=center,'
                 'format=yuv420p10le', '-frames:v', '1', '-threads', '1', '-pix_fmt', '+yuv420p10le',
                 '-f', 'rawvideo', 'pipe:1'], rgb)


def build(q='0.013'):
    from src.models.HPCM_Large import HPCM
    net = HPCM().eval()
    sd = torch.load(LARGE_W / f'hpcm-large-{q}.pth', map_location='cpu', weights_only=True)
    torch.nn.Module.load_state_dict(net, sd, strict=False)
    net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
    return net


def encode_once(net, raw, w, h):
    """Produce the two entropy streams, timing the encode side for reference."""
    rgb = rgb_of(raw, w, h)
    x = torch.from_numpy(np.frombuffer(rgb, dtype='<u2').astype(np.float32)).reshape(h, w, 3)
    x = x.permute(2, 0, 1)[None] / 65535
    del rgb
    dy, dx = -h % 256, -w % 256
    padded = F.pad(x, (dx // 2, dx - dx // 2, dy // 2, dy - dy // 2))
    del x
    gc.collect()
    from src.entropy_models import ubransEncoder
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
    # The z stream's exact shape must be carried to the decoder: rANS decodes symbol by
    # symbol and the index tensor must have the right length, otherwise the C++ extension
    # reads past the stream and the process dies with an access violation.
    return ys, zs, tuple(z_res.size())


def decode_once(net, ys, zs, zshape, w, h, reps=1):
    """Decode and time each stage. Returns (recon_yuv, timings)."""
    from src.entropy_models import ubransDecoder
    T = {}
    best = None
    for _ in range(reps):
        gc.collect()
        t0 = time.perf_counter()
        with torch.inference_mode():
            dz = ubransDecoder()
            dz.set_stream(zs)
            zh = net.decompress_symbols(net.build_indexes_z(zshape),
                                        net.quantized_cdf_z.cpu().numpy(),
                                        net.cdf_length_z.cpu().numpy(),
                                        net.offset_z.cpu().numpy(), dz)
            zh = zh + net.means_hyper
            p2 = net.h_s(zh)
            T['dec_hyper'] = time.perf_counter() - t0
            del zh
            gc.collect()

            t1 = time.perf_counter()
            dy2 = ubransDecoder()
            dy2.set_stream(ys)
            yh = net.decompress_hpcm(p2, net.y_spatial_prior_adaptor_list_s1,
                                     net.y_spatial_prior_s1_s2, net.y_spatial_prior_adaptor_list_s2,
                                     net.y_spatial_prior_s1_s2, net.y_spatial_prior_adaptor_list_s3,
                                     net.y_spatial_prior_s3, net.adaptive_params_list,
                                     net.context_net, dy2)
            T['dec_context_rans'] = time.perf_counter() - t1
            del p2
            gc.collect()

            t2 = time.perf_counter()
            out = net.g_s(yh)
            T['g_s'] = time.perf_counter() - t2
            del yh
            gc.collect()
        top, left = (out.shape[2] - h) // 2, (out.shape[3] - w) // 2
        out = out[:, :, top:top + h, left:left + w].clamp(0, 1)
        rgbout = (out[0].permute(1, 2, 0) * 65535).round().numpy().astype('<u2').tobytes()
        del out
        gc.collect()
        t3 = time.perf_counter()
        rec = yuv_of(rgbout, w, h)
        T['colour'] = time.perf_counter() - t3
        del rgbout
        gc.collect()
        tot = sum(T.values())
        if best is None or tot < best[0]:
            best = (tot, dict(T), rec)
        else:
            del rec
    return best[2], best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default='083de90a97cd18c79b4f5811')
    ap.add_argument('--threads', type=int, nargs='*', default=[8])
    ap.add_argument('--reps', type=int, default=1)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    work = ROOT / 'work' / 'decode-profile'
    work.mkdir(parents=True, exist_ok=True)
    d = work / args.name
    d.mkdir(exist_ok=True)
    rawf = d / 'native4k.yuv'
    if not rawf.exists():
        pipe([FF, '-nostdin', '-hide_banner', '-v', 'error', '-y', '-i', SRC / f'{args.name}.png',
              '-vf', CONV, '-frames:v', '1', '-pix_fmt', 'yuv420p10le', '-f', 'rawvideo', str(rawf)])
    raw = rawf.read_bytes()

    results = []
    for nt in args.threads:
        torch.set_num_threads(nt)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        net = build()
        t = time.perf_counter()
        ys, zs, zshape = encode_once(net, raw, W, H)
        enc_s = time.perf_counter() - t
        del net
        gc.collect()
        net = build()
        rec, T = decode_once(net, ys, zs, zshape, W, H, reps=args.reps)
        del net, rec
        gc.collect()
        row = dict(threads=nt, encode_s=round(enc_s, 2), **T,
                   decode_total=round(sum(T.values()), 2))
        results.append(row)
        print(f"threads={nt:>2}  decode {row['decode_total']:6.2f}s  "
              f"hyper={T['dec_hyper']:5.2f}  ctx+rans={T['dec_context_rans']:6.2f}  "
              f"g_s={T['g_s']:6.2f}  colour={T['colour']:4.2f}", flush=True)

    dest = Path(args.out) if args.out else work / f'{args.name}-threads.json'
    dest.write_text(json.dumps(dict(image=args.name, results=results), indent=2))
    print(f'-> {dest}')


if __name__ == '__main__':
    main()
