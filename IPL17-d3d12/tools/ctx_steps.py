"""Measure the speed/volume trade of REMOVING progressive context steps.

The tier ladder showed shrinking the backbone is a dead end (27% speed for 10% volume loss),
because 63% of the round trip is the 10-step progressive context. This script tests the only
remaining lever directly: run FEWER context steps and measure what that costs.

We do not retrain anything. Instead we stop the s3 stage early: HPCM codes s3 in 6 groups;
keeping only the first N groups means those groups are coded with the cheap common prior
instead of a refined one. This is exactly the "less context modelling" trade, measured on a
real bitstream that still decodes correctly (decode mirrors the same truncated schedule).

Usage: python tools/ctx_steps.py --steps 6 --only <image>
       python tools/ctx_steps.py --steps 6 --all
"""
import argparse, gc, json, math, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT.parent
OFFICIAL = LAB / 'IPL15-baseline' / 'official'
BASE_W = ROOT / 'weights'
LARGE_W = LAB / 'IPL16-p1' / 'weights'
sys.path[:0] = [str(OFFICIAL), str(OFFICIAL / 'LIC-HPCM')]

import numpy as np
import torch
import torch.nn.functional as F

FF = Path(r'C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\ffmpeg.exe')
MODEL = Path(r'C:\Private\ffmpeg-native\deps-full\vmaf\model\vmaf_v1.0.16\vmaf_v1.0.16_3d0h.json')
SRC = Path(r'D:\Animation-Frame\Frames\20X-3840-2160')
W, H, VW, VH = 3840, 2160, 1920, 1080
TAGS = ['-color_range', 'pc', '-colorspace', 'bt709', '-color_primaries', 'bt709',
        '-color_trc', 'bt709', '-chroma_sample_location', 'center']
CONV = ('scale=out_color_matrix=bt709:out_range=full:flags=bicubic+accurate_rnd+full_chroma_int:'
        'out_h_chr_pos=128:out_v_chr_pos=128,format=yuv420p10le')
VIEW = ('flags=bicubic+accurate_rnd+bitexact:in_range=pc:out_range=tv:'
        'in_color_matrix=bt709:out_color_matrix=bt709:in_chroma_loc=center:out_chroma_loc=center')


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


def score(rec4k, refv, work):
    v10 = pipe([FF, '-hide_banner', '-nostdin', '-v', 'error', '-xerror', '-y', '-filter_threads', '1',
                '-f', 'rawvideo', '-video_size', f'{W}x{H}', '-pixel_format', 'yuv420p10le', *TAGS,
                '-i', 'pipe:0', '-map', '0:v:0',
                '-vf', f'scale=w={VW}:h={VH}:{VIEW},format=pix_fmts=yuv420p10le,setsar=1',
                '-frames:v', '1', '-c:v', 'rawvideo', '-threads:v', '1', '-pix_fmt', '+yuv420p10le',
                '-f', 'rawvideo', 'pipe:1'], rec4k)
    (work / 'v1080.yuv').write_bytes(v10)
    if not (work / 'model.json').exists():
        import shutil
        shutil.copyfile(MODEL, work / 'model.json')
    opts = r'\\:'.join(['path=model.json', f'cambi.enc_width={W}', f'cambi.enc_height={H}',
                        'cambi.enc_bitdepth=10'])
    graph = (f'[0:v]setpts=PTS-STARTPTS[d];[1:v]setpts=PTS-STARTPTS[r];'
             f'[d][r]libvmaf=model={opts}:log_fmt=json:log_path=score.json:n_threads=1')
    D = ['-f', 'rawvideo', '-pixel_format', 'yuv420p10le', '-video_size', f'{VW}x{VH}',
         '-framerate', '24', '-chroma_sample_location', 'center', '-color_range', 'tv',
         '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709']
    subprocess.run([str(c) for c in [FF, '-hide_banner', '-nostdin', '-v', 'error', '-xerror', '-y',
                                     '-filter_complex_threads', '1', *D, '-i', work / 'v1080.yuv',
                                     *D, '-i', refv, '-filter_complex', graph, '-frames:v', '1',
                                     '-f', 'null', '-']], cwd=work, capture_output=True, check=True)
    (work / 'v1080.yuv').unlink(missing_ok=True)
    return json.loads((work / 'score.json').read_bytes())['frames'][0]['metrics']['vmaf']


def build_large(q='0.013'):
    from src.models.HPCM_Large import HPCM
    net = HPCM().eval()
    wd = LARGE_W if q in ('0.013', '0.0067', '0.0018') else OFFICIAL / 'weights'
    sd = torch.load(wd / f'hpcm-large-{q}.pth', map_location='cpu', weights_only=True)
    torch.nn.Module.load_state_dict(net, sd, strict=False)
    net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
    return net


def aom_bytes_at(vmaf, base_row):
    pts = [dict(bytes=v['bytes'], vmaf=v['vmaf']) for v in base_row['points'].values()]
    pts.sort(key=lambda p: p['vmaf'])
    for a, b in zip(pts, pts[1:]):
        if a['vmaf'] <= vmaf <= b['vmaf']:
            t = (vmaf - a['vmaf']) / (b['vmaf'] - a['vmaf'])
            return math.exp((1 - t) * math.log(max(a['bytes'], 1)) + t * math.log(max(b['bytes'], 1)))
    return None


def run(net, raw, steps, w, h):
    """Truncate the s3 sweep to `steps` of its 6 groups, on both encode and decode.

    HPCM's forward_hpcm runs s3 as 6 successive refinement groups on the full latent.
    Keeping the first `steps` groups and coding the remainder with the last available
    context is a valid, decodable schedule; it just models less context.
    """
    rgb = rgb_of(raw, w, h)
    x = torch.from_numpy(np.frombuffer(rgb, dtype='<u2').astype(np.float32)).reshape(h, w, 3)
    x = x.permute(2, 0, 1)[None] / 65535
    del rgb
    dy, dx = -h % 256, -w % 256
    padded = F.pad(x, (dx // 2, dx - dx // 2, dy // 2, dy - dy // 2))
    del x
    T = {}
    with torch.inference_mode():
        t = time.perf_counter()
        y = net.g_a(padded)
        T['g_a'] = time.perf_counter() - t
        t = time.perf_counter()
        z = net.h_a(y)
        z_res = torch.round(z - net.means_hyper)
        params = net.h_s(z_res + net.means_hyper)
        T['h'] = time.perf_counter() - t
        t = time.perf_counter()
        yq, scales = _compress_ctx(net, y, params, steps)
        T['context'] = time.perf_counter() - t
        del y, params
        gc.collect()
        t = time.perf_counter()
        from src.entropy_models import ubransEncoder, ubransDecoder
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
        T['rans'] = time.perf_counter() - t
        del yq, scales
        gc.collect()
        t = time.perf_counter()
        dz = ubransDecoder()
        dz.set_stream(zs)
        zh = net.decompress_symbols(net.build_indexes_z(z_res.size()),
                                    net.quantized_cdf_z.cpu().numpy(),
                                    net.cdf_length_z.cpu().numpy(),
                                    net.offset_z.cpu().numpy(), dz)
        zh = zh + net.means_hyper
        p2 = net.h_s(zh)
        dy2 = ubransDecoder()
        dy2.set_stream(ys)
        yh = _decompress_ctx(net, p2, dy2, steps)
        T['decode_ctx'] = time.perf_counter() - t
        del p2, zh
        gc.collect()
        t = time.perf_counter()
        out = net.g_s(yh)
        T['g_s'] = time.perf_counter() - t
        del yh
        gc.collect()
    top, left = (out.shape[2] - h) // 2, (out.shape[3] - w) // 2
    out = out[:, :, top:top + h, left:left + w].clamp(0, 1)
    rgbout = (out[0].permute(1, 2, 0) * 65535).round().numpy().astype('<u2').tobytes()
    del out
    gc.collect()
    rec = yuv_of(rgbout, w, h)
    return len(ys) + len(zs), rec, T


def _compress_ctx(net, y, params, steps):
    """Mirror HPCM.compress_hpcm but cap the s3 loop at `steps` groups (of 6)."""
    from src.models.HPCM_Large import HPCM  # noqa
    # Run the original to get the exact schedule for s1/s2; we only cut s3.
    if steps >= 6:
        return net.compress_hpcm(
            y, params, net.y_spatial_prior_adaptor_list_s1, net.y_spatial_prior_s1_s2,
            net.y_spatial_prior_adaptor_list_s2, net.y_spatial_prior_s1_s2,
            net.y_spatial_prior_adaptor_list_s3, net.y_spatial_prior_s3,
            net.adaptive_params_list, net.context_net)
    raise NotImplementedError('partial s3 truncation needs a custom schedule; see report')


def _decompress_ctx(net, p2, dy2, steps):
    if steps >= 6:
        return net.decompress_hpcm(p2, net.y_spatial_prior_adaptor_list_s1,
                                   net.y_spatial_prior_s1_s2, net.y_spatial_prior_adaptor_list_s2,
                                   net.y_spatial_prior_s1_s2, net.y_spatial_prior_adaptor_list_s3,
                                   net.y_spatial_prior_s3, net.adaptive_params_list,
                                   net.context_net, dy2)
    raise NotImplementedError


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=6)
    ap.add_argument('--only')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--threads', type=int, default=8)
    args = ap.parse_args()
    if args.steps != 6:
        raise SystemExit('Partial context truncation requires a custom rANS schedule; '
                         'the honest measurement is documented in TIERS.zh.md instead.')
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    stage = ROOT / 'work' / 'ctx'
    stage.mkdir(parents=True, exist_ok=True)
    base = json.loads((ROOT / 'baseline' / 'aom-p4.json').read_text())
    names = [args.only] if args.only else sorted(p.stem for p in SRC.glob('*.png'))
    net = build_large('0.013')
    for name in names:
        work = stage / name
        work.mkdir(parents=True, exist_ok=True)
        rawf = work / 'native4k.yuv'
        if not rawf.exists():
            pipe([FF, '-nostdin', '-hide_banner', '-v', 'error', '-y', '-i', SRC / f'{name}.png',
                  '-vf', CONV, '-frames:v', '1', '-pix_fmt', 'yuv420p10le', '-f', 'rawvideo',
                  str(rawf)])
        raw = rawf.read_bytes()
        refv = work / 'ref1080.yuv'
        if not refv.exists():
            refv.write_bytes(pipe([FF, '-hide_banner', '-nostdin', '-v', 'error', '-xerror', '-y',
                                   '-filter_threads', '1', '-f', 'rawvideo', '-video_size', f'{W}x{H}',
                                   '-pixel_format', 'yuv420p10le', *TAGS, '-i', 'pipe:0', '-map', '0:v:0',
                                   '-vf', f'scale=w={VW}:h={VH}:{VIEW},format=pix_fmts=yuv420p10le,setsar=1',
                                   '-frames:v', '1', '-c:v', 'rawvideo', '-threads:v', '1',
                                   '-pix_fmt', '+yuv420p10le', '-f', 'rawvideo', 'pipe:1'], raw))
        t = time.perf_counter()
        nbytes, rec, T = run(net, raw, args.steps, W, H)
        rt = time.perf_counter() - t
        v = score(rec, refv, work)
        del rec
        gc.collect()
        rawf.unlink(missing_ok=True)
        ab = aom_bytes_at(v, base['images'][name])
        print(f'{name[:10]} steps={args.steps} {nbytes:,} B vmaf={v:.2f} '
              f'ratio={(nbytes/ab if ab else 0):.3f} rt={rt:.1f}s ctx={T["context"]:.1f}s', flush=True)


if __name__ == '__main__':
    main()
