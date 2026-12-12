"""Full-set neural RD curve, model loaded once. Proves the 0.7x volume claim on all 20 frames.

Writes work/neural-rd/all.json incrementally, and a joined table of
   neural bytes / AOM-p4 bytes at the same VMAF
which is the number that decides whether the target is met.
"""
import argparse, json, math, os, struct, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT.parent
OFFICIAL = LAB / 'IPL15-baseline' / 'official'
sys.path[:0] = [str(OFFICIAL), str(OFFICIAL / 'LIC-HPCM')]

import numpy as np
import torch
import torch.nn.functional as F

FF = Path(r'C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\ffmpeg.exe')
MODEL = Path(r'C:\Private\ffmpeg-native\deps-full\vmaf\model\vmaf_v1.0.16\vmaf_v1.0.16_3d0h.json')
SRC = Path(r'D:\Animation-Frame\Frames\20X-3840-2160')
W, H, VW, VH = 3840, 2160, 1920, 1080
QN = {1: '0.025', 2: '0.0483', 3: '0.0035', 4: '0.0018', 5: '0.0067', 6: '0.013'}
TAGS = ['-color_range', 'pc', '-colorspace', 'bt709', '-color_primaries', 'bt709',
        '-color_trc', 'bt709', '-chroma_sample_location', 'center']
CONV = ('scale=out_color_matrix=bt709:out_range=full:flags=bicubic+accurate_rnd+full_chroma_int:'
        'out_h_chr_pos=128:out_v_chr_pos=128,format=yuv420p10le')
VIEW = ('flags=bicubic+accurate_rnd+bitexact:in_range=pc:out_range=tv:'
        'in_color_matrix=bt709:out_color_matrix=bt709:in_chroma_loc=center:out_chroma_loc=center')
SCALE_PC = ('flags=bicubic+accurate_rnd+bitexact:in_range=pc:out_range=pc:'
            'in_chroma_loc=center:out_chroma_loc=center')


def pipe(cmd, data=None):
    p = subprocess.run([str(c) for c in cmd], input=data, capture_output=True)
    if p.returncode:
        raise RuntimeError(f'{Path(str(cmd[0])).name}: {p.stderr.decode(errors="replace")[-2500:]}')
    return p.stdout


def to_rgb48(raw, w, h):
    return pipe([FF, '-v', 'error', '-threads', '1', '-filter_threads', '1',
                 '-f', 'rawvideo', '-video_size', f'{w}x{h}', '-pixel_format', 'yuv420p10le',
                 *TAGS, '-i', 'pipe:0', '-vf',
                 'scale=flags=bicubic+accurate_rnd+bitexact:in_range=pc:out_range=pc:'
                 'in_color_matrix=bt709:out_color_matrix=bt709:in_chroma_loc=center:out_chroma_loc=center,'
                 'format=rgb48le', '-frames:v', '1', '-threads', '1', '-pix_fmt', '+rgb48le',
                 '-f', 'rawvideo', 'pipe:1'], raw)


def from_rgb48(rgb, w, h):
    return pipe([FF, '-v', 'error', '-threads', '1', '-filter_threads', '1',
                 '-f', 'rawvideo', '-video_size', f'{w}x{h}', '-pixel_format', 'rgb48le',
                 '-i', 'pipe:0', '-vf',
                 'scale=flags=bicubic+accurate_rnd+bitexact:in_range=pc:out_range=pc:'
                 'in_color_matrix=bt709:out_color_matrix=bt709:in_chroma_loc=center:out_chroma_loc=center,'
                 'format=yuv420p10le', '-frames:v', '1', '-threads', '1', '-pix_fmt', '+yuv420p10le',
                 '-f', 'rawvideo', 'pipe:1'], rgb)


def resize10(raw, sw, sh, dw, dh):
    if (sw, sh) == (dw, dh):
        return raw
    return pipe([FF, '-nostdin', '-hide_banner', '-v', 'error', '-y',
                 '-f', 'rawvideo', '-video_size', f'{sw}x{sh}', '-pixel_format', 'yuv420p10le',
                 *TAGS, '-i', 'pipe:0', '-vf', f'scale={dw}:{dh}:{SCALE_PC}',
                 '-frames:v', '1', '-pix_fmt', 'yuv420p10le', '-f', 'rawvideo', 'pipe:1'], raw)


def vmaf_of(rec4k, w, h, refv, work):
    v10 = pipe([FF, '-hide_banner', '-nostdin', '-v', 'error', '-xerror', '-y', '-filter_threads', '1',
                '-f', 'rawvideo', '-video_size', f'{w}x{h}', '-pixel_format', 'yuv420p10le', *TAGS,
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
    return json.loads((work / 'score.json').read_bytes())['frames'][0]['metrics']['vmaf']


def native(name, work):
    f = work / 'native4k.yuv'
    if not f.exists():
        pipe([FF, '-nostdin', '-hide_banner', '-v', 'error', '-y', '-i', SRC / f'{name}.png',
              '-vf', CONV, '-frames:v', '1', '-pix_fmt', 'yuv420p10le', '-f', 'rawvideo', 'pipe:1'])
        p = subprocess.run([str(FF), '-nostdin', '-hide_banner', '-v', 'error', '-y',
                            '-i', SRC / f'{name}.png', '-vf', CONV, '-frames:v', '1',
                            '-pix_fmt', 'yuv420p10le', '-f', 'rawvideo', str(f)],
                           capture_output=True)
        if p.returncode:
            raise RuntimeError(p.stderr.decode(errors='replace')[-2000:])
    raw = f.read_bytes()
    assert len(raw) == W * H * 3, (name, len(raw))
    return raw


def ref_view(raw, work):
    f = work / 'ref1080.yuv'
    if not f.exists():
        f.write_bytes(pipe([FF, '-hide_banner', '-nostdin', '-v', 'error', '-xerror', '-y',
                            '-filter_threads', '1', '-f', 'rawvideo', '-video_size', f'{W}x{H}',
                            '-pixel_format', 'yuv420p10le', *TAGS, '-i', 'pipe:0', '-map', '0:v:0',
                            '-vf', f'scale=w={VW}:h={VH}:{VIEW},format=pix_fmts=yuv420p10le,setsar=1',
                            '-frames:v', '1', '-c:v', 'rawvideo', '-threads:v', '1',
                            '-pix_fmt', '+yuv420p10le', '-f', 'rawvideo', 'pipe:1'], raw))
    return f


def build(q):
    from src.models.HPCM_Large import HPCM
    net = HPCM().eval()
    wd = OFFICIAL / 'weights' if q in (1, 2, 3) else LAB / 'IPL16-p1' / 'weights'
    net.load_state_dict(torch.load(wd / f'hpcm-large-{QN[q]}.pth', map_location='cpu',
                                   weights_only=True), strict=True)
    net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
    return net


def roundtrip(net, raw, w, h, work):
    """Encode + decode one frame; returns (stream bytes, reconstruction at w x h)."""
    rgb = to_rgb48(raw, w, h)
    x = torch.from_numpy(np.frombuffer(rgb, dtype='<u2').astype(np.float32)).reshape(h, w, 3)
    x = x.permute(2, 0, 1)[None] / 65535
    del rgb
    dy, dx = -h % 256, -w % 256
    padded = F.pad(x, (dx // 2, dx - dx // 2, dy // 2, dy - dy // 2))
    del x
    with torch.inference_mode():
        t = time.perf_counter()
        y = net.g_a(padded)
        ta = time.perf_counter() - t
        t = time.perf_counter()
        z = net.h_a(y)
        z_res = torch.round(z - net.means_hyper)
        params = net.h_s(z_res + net.means_hyper)
        th = time.perf_counter() - t
        t = time.perf_counter()
        yq, scales = net.compress_hpcm(
            y, params, net.y_spatial_prior_adaptor_list_s1, net.y_spatial_prior_s1_s2,
            net.y_spatial_prior_adaptor_list_s2, net.y_spatial_prior_s1_s2,
            net.y_spatial_prior_adaptor_list_s3, net.y_spatial_prior_s3,
            net.adaptive_params_list, net.context_net)
        from src.entropy_models import ubransEncoder
        ez = ubransEncoder()
        net.compress_symbols(z_res, net.build_indexes_z(z_res.size()),
                             net.quantized_cdf_z.cpu().numpy(), net.cdf_length_z.cpu().numpy(),
                             net.offset_z.cpu().numpy(), ez)
        zs = ez.flush()
        ey = ubransEncoder()
        for i in range(len(yq)):
            net.compress_symbols(yq[i], net.build_indexes_conditional(scales[i]),
                                 net.quantized_cdf_y.cpu().numpy(), net.cdf_length_y.cpu().numpy(),
                                 net.offset_y.cpu().numpy(), ey)
        ys = ey.flush()
        tc = time.perf_counter() - t
        from src.entropy_models import ubransDecoder
        t = time.perf_counter()
        dz = ubransDecoder()
        dz.set_stream(zs)
        zh = net.decompress_symbols(net.build_indexes_z(z_res.size()),
                                    net.quantized_cdf_z.cpu().numpy(),
                                    net.cdf_length_z.cpu().numpy(), net.offset_z.cpu().numpy(), dz)
        zh = zh + net.means_hyper
        p2 = net.h_s(zh)
        dy2 = ubransDecoder()
        dy2.set_stream(ys)
        yh = net.decompress_hpcm(p2, net.y_spatial_prior_adaptor_list_s1, net.y_spatial_prior_s1_s2,
                                 net.y_spatial_prior_adaptor_list_s2, net.y_spatial_prior_s1_s2,
                                 net.y_spatial_prior_adaptor_list_s3, net.y_spatial_prior_s3,
                                 net.adaptive_params_list, net.context_net, dy2)
        out = net.g_s(yh)
        td = time.perf_counter() - t
    out = out.clamp(0, 1)
    top, left = (out.shape[2] - h) // 2, (out.shape[3] - w) // 2
    out = out[:, :, top:top + h, left:left + w]
    rgbout = (out[0].permute(1, 2, 0) * 65535).round().numpy().astype('<u2').tobytes()
    del out
    rec = from_rgb48(rgbout, w, h)
    return dict(bytes=len(ys) + len(zs), y_bytes=len(ys), z_bytes=len(zs),
                g_a_s=ta, h_s=th, ctx_enc_s=tc, dec_s=td), rec


def aom_bytes_at(vmaf, base_row):
    """Interpolate AOM p4 bytes at an arbitrary VMAF from the frozen baseline points."""
    pts = [dict(crf=int(k), bytes=v['bytes'], vmaf=v['vmaf']) for k, v in base_row['points'].items()]
    pts.sort(key=lambda p: p['vmaf'])
    for a, b in zip(pts, pts[1:]):
        if a['vmaf'] <= vmaf <= b['vmaf']:
            t = (vmaf - a['vmaf']) / (b['vmaf'] - a['vmaf'])
            return math.exp((1 - t) * math.log(max(a['bytes'], 1)) + t * math.log(max(b['bytes'], 1)))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--qs', type=int, nargs='*', default=[6])
    ap.add_argument('--scales', type=int, nargs='*', default=[8, 16])
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--only', nargs='*')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    outdir = ROOT / 'work' / 'neural-rd'
    outdir.mkdir(parents=True, exist_ok=True)
    dest = outdir / 'all.json'
    data = json.loads(dest.read_text()) if dest.exists() else {}
    base = json.loads((ROOT / 'baseline' / 'aom-p4.json').read_text())
    names = a.only or sorted(p.stem for p in SRC.glob('*.png'))
    for q in a.qs:
        net = build(q)
        for name in names:
            work = outdir / name
            work.mkdir(parents=True, exist_ok=True)
            raw = native(name, work)
            refv = ref_view(raw, work)
            for sc in a.scales:
                key = f'q{q}-s{sc}'
                rows = data.setdefault(name, {})
                if key in rows:
                    continue
                sw, sh = (((v * sc + 16) // 32) * 2 for v in (W, H))
                src = resize10(raw, W, H, sw, sh) if (sw, sh) != (W, H) else raw
                t = time.perf_counter()
                info, rec = roundtrip(net, src, sw, sh, work)
                elapsed = time.perf_counter() - t
                if (sw, sh) != (W, H):
                    rec = resize10(rec, sw, sh, W, H)
                v = vmaf_of(rec, W, H, refv, work)
                ab = aom_bytes_at(v, base['images'][name])
                rows[key] = dict(q=q, scale=sc, size=[sw, sh], vmaf=v,
                                 ratio_vs_aom=(info['bytes'] / ab) if ab else None,
                                 aom_at_vmaf=ab, elapsed_s=elapsed, **info)
                dest.write_text(json.dumps(data, indent=2))
                print(f'{name} {key} {sw}x{sh}: {info["bytes"]:7d} B vmaf={v:6.3f} '
                      f'aom={ab or 0:8.0f} ratio={(info["bytes"]/ab if ab else 0):.3f} '
                      f'{elapsed:6.1f}s', flush=True)
        del net
        import gc
        gc.collect()
    # joined summary
    print('\n=== neural / AOM-p4 at equal VMAF (lower is better, target <= 0.70) ===')
    for key in sorted({k for r in data.values() for k in r}):
        vals = [r[key]['ratio_vs_aom'] for r in data.values() if key in r and r[key]['ratio_vs_aom']]
        if not vals:
            continue
        vals.sort()
        gm = math.exp(sum(math.log(v) for v in vals) / len(vals))
        print(f'{key}: n={len(vals)} geometric mean={gm:.3f} median={vals[len(vals)//2]:.3f} '
              f'min={vals[0]:.3f} max={vals[-1]:.3f}')


if __name__ == '__main__':
    main()
