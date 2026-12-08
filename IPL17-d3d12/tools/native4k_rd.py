"""Native-4K neural RD: encode 3840x2160 directly, no downscale anywhere.

Why this exists: the earlier half-resolution run (scale 8) encoded 1920x1080 and upsampled
the decode back to 4K. That changes the delivered resolution and flatters VMAF, which scores
a 1080p viewport and cannot see true 4K detail. This script keeps resolution intact:
  * input frame           3840x2160 (padded to 3840x2304 for the model)
  * bitstream             encodes the full 4K raster
  * reconstruction        cropped back to exactly 3840x2160, no resampling
  * VMAF                  scored against the same 1080p viewport, as usual

One image per process: the 4K activations need ~3.4 GB per allocation and the model keeps
several alive, so a fresh process per image is what makes it fit in 31 GB.

Usage:  python tools/native4k_rd.py --only <image>            (one image, prints JSON)
        python tools/native4k_rd.py --all --qs 6             (sequential, resumable)
"""
import argparse, gc, json, math, os, struct, subprocess, sys, time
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
        raise RuntimeError(f'{Path(str(cmd[0])).name}: {p.stderr.decode(errors="replace")[-2000:]}')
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


def build(q):
    from src.models.HPCM_Large import HPCM
    net = HPCM().eval()
    wd = OFFICIAL / 'weights' if q in (1, 2, 3) else LAB / 'IPL16-p1' / 'weights'
    net.load_state_dict(torch.load(wd / f'hpcm-large-{QN[q]}.pth', map_location='cpu',
                                   weights_only=True), strict=True)
    net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
    return net


def aom_bytes_at(vmaf, base_row):
    pts = [dict(crf=int(k), bytes=v['bytes'], vmaf=v['vmaf']) for k, v in base_row['points'].items()]
    pts.sort(key=lambda p: p['vmaf'])
    for a, b in zip(pts, pts[1:]):
        if a['vmaf'] <= vmaf <= b['vmaf']:
            t = (vmaf - a['vmaf']) / (b['vmaf'] - a['vmaf'])
            return math.exp((1 - t) * math.log(max(a['bytes'], 1)) + t * math.log(max(b['bytes'], 1)))
    return None


def run_one(name, q, stage_dir):
    """Encode/decode ONE image at native 4K in this process, freeing between stages."""
    work = stage_dir / name
    work.mkdir(parents=True, exist_ok=True)
    rawf = work / 'native4k.yuv'
    if not rawf.exists():
        pipe([FF, '-nostdin', '-hide_banner', '-v', 'error', '-y', '-i', SRC / f'{name}.png',
              '-vf', CONV, '-frames:v', '1', '-pix_fmt', 'yuv420p10le', '-f', 'rawvideo',
              str(rawf)])
    raw = rawf.read_bytes()
    assert len(raw) == W * H * 3, (name, len(raw))
    refv = work / 'ref1080.yuv'
    if not refv.exists():
        refv.write_bytes(pipe([FF, '-hide_banner', '-nostdin', '-v', 'error', '-xerror', '-y',
                               '-filter_threads', '1', '-f', 'rawvideo', '-video_size', f'{W}x{H}',
                               '-pixel_format', 'yuv420p10le', *TAGS, '-i', 'pipe:0', '-map', '0:v:0',
                               '-vf', f'scale=w={VW}:h={VH}:{VIEW},format=pix_fmts=yuv420p10le,setsar=1',
                               '-frames:v', '1', '-c:v', 'rawvideo', '-threads:v', '1',
                               '-pix_fmt', '+yuv420p10le', '-f', 'rawvideo', 'pipe:1'], raw))

    rgb = rgb_of(raw, W, H)
    x = torch.from_numpy(np.frombuffer(rgb, dtype='<u2').astype(np.float32)).reshape(H, W, 3)
    x = x.permute(2, 0, 1)[None] / 65535
    del rgb
    g = torch.Generator().manual_seed(0)
    gc.collect()

    dy, dx = -H % 256, -W % 256
    padded = F.pad(x, (dx // 2, dx - dx // 2, dy // 2, dy - dy // 2))
    del x
    gc.collect()

    net = build(q)
    T = {}
    with torch.inference_mode():
        t = time.perf_counter()
        y = net.g_a(padded)
        T['g_a'] = time.perf_counter() - t
        del padded
        gc.collect()

        t = time.perf_counter()
        z = net.h_a(y)
        z_res = torch.round(z - net.means_hyper)
        params = net.h_s(z_res + net.means_hyper)
        T['h_a_h_s'] = time.perf_counter() - t
        del z
        gc.collect()

        t = time.perf_counter()
        yq, scales = net.compress_hpcm(
            y, params, net.y_spatial_prior_adaptor_list_s1, net.y_spatial_prior_s1_s2,
            net.y_spatial_prior_adaptor_list_s2, net.y_spatial_prior_s1_s2,
            net.y_spatial_prior_adaptor_list_s3, net.y_spatial_prior_s3,
            net.adaptive_params_list, net.context_net)
        T['context_10step'] = time.perf_counter() - t
        del y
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
                                 net.quantized_cdf_y.cpu().numpy(), net.cdf_length_y.cpu().numpy(),
                                 net.offset_y.cpu().numpy(), ey)
        ys = ey.flush()
        T['rans_encode'] = time.perf_counter() - t
        del yq, scales
        gc.collect()

        t = time.perf_counter()
        dz = ubransDecoder()
        dz.set_stream(zs)
        zh = net.decompress_symbols(net.build_indexes_z(z_res.size()),
                                    net.quantized_cdf_z.cpu().numpy(),
                                    net.cdf_length_z.cpu().numpy(), net.offset_z.cpu().numpy(), dz)
        zh = zh + net.means_hyper
        p2 = net.h_s(zh)
        T['dec_hyper'] = time.perf_counter() - t
        del z_res, zh
        gc.collect()

        t = time.perf_counter()
        dy2 = ubransDecoder()
        dy2.set_stream(ys)
        yh = net.decompress_hpcm(p2, net.y_spatial_prior_adaptor_list_s1, net.y_spatial_prior_s1_s2,
                                 net.y_spatial_prior_adaptor_list_s2, net.y_spatial_prior_s1_s2,
                                 net.y_spatial_prior_adaptor_list_s3, net.y_spatial_prior_s3,
                                 net.adaptive_params_list, net.context_net, dy2)
        T['dec_context_rans'] = time.perf_counter() - t
        del p2
        gc.collect()

        t = time.perf_counter()
        out = net.g_s(yh)
        T['g_s'] = time.perf_counter() - t
        del yh
        gc.collect()

    # Crop back to exactly 4K: no resampling, the bitstream covered the full raster.
    top, left = (out.shape[2] - H) // 2, (out.shape[3] - W) // 2
    out = out[:, :, top:top + H, left:left + W].clamp(0, 1)
    rgbout = (out[0].permute(1, 2, 0) * 65535).round().numpy().astype('<u2').tobytes()
    del out
    gc.collect()
    rec = yuv_of(rgbout, W, H)
    del rgbout
    gc.collect()
    v = score(rec, refv, work)
    del rec, net
    gc.collect()
    return dict(image=name, q=q, size=[W, H], bytes=len(ys) + len(zs),
                y_bytes=len(ys), z_bytes=len(zs), vmaf=v,
                stages={k: round(vv, 2) for k, vv in T.items()},
                encode_s=round(T['g_a'] + T['h_a_h_s'] + T['context_10step'] + T['rans_encode'], 2),
                decode_s=round(T['dec_hyper'] + T['dec_context_rans'] + T['g_s'], 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--q', type=int, default=6)
    ap.add_argument('--threads', type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    stage = ROOT / 'work' / 'native4k'
    stage.mkdir(parents=True, exist_ok=True)
    dest = stage / 'all.json'
    data = json.loads(dest.read_text()) if dest.exists() else {}
    base = json.loads((ROOT / 'baseline' / 'aom-p4.json').read_text())

    if args.only:
        if args.only in data:
            print(json.dumps(data[args.only], indent=2))
            return
        row = run_one(args.only, args.q, stage)
        ab = aom_bytes_at(row['vmaf'], base['images'][args.only])
        row['aom_at_vmaf'] = ab
        row['ratio_vs_aom'] = row['bytes'] / ab if ab else None
        data[args.only] = row
        dest.write_text(json.dumps(data, indent=2))
        print(json.dumps(row, indent=2))
        return

    names = sorted(p.stem for p in SRC.glob('*.png'))
    for name in names:
        if name in data:
            print(f'{name}: cached', flush=True)
            continue
        print(f'=== {name} (native 4K, fresh state) ===', flush=True)
        row = run_one(name, args.q, stage)
        ab = aom_bytes_at(row['vmaf'], base['images'][name])
        row['aom_at_vmaf'] = ab
        row['ratio_vs_aom'] = row['bytes'] / ab if ab else None
        data[name] = row
        dest.write_text(json.dumps(data, indent=2))
        print(f"{name}: {row['bytes']} B vmaf={row['vmaf']:.3f} "
              f"aom={ab or 0:.0f} ratio={row['ratio_vs_aom']:.3f} "
              f"enc={row['encode_s']}s dec={row['decode_s']}s", flush=True)


if __name__ == '__main__':
    main()
