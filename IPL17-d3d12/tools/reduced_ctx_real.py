"""Measure the reduced-context schedules on a REAL 4K frame: size, speed, VMAF.

The prep task measured the schedules on random-noise frames (the bpp RATIO is meaningful
there, but the absolute bytes and the VMAF are not). This runs the same schedules on a
real 4K animation frame so we can see what the volume target looks like after the
reduction, and how fast the decode really gets.

For each schedule:
  * encode the real frame, decode it, measure the two byte counts, the VMAF at the 1080p
    viewport (the project's standard), and the wall time of each side.
  * compare against the AOM p4 baseline for the same image.

Usage: python tools/reduced_ctx_real.py --only <image> [--schedules A-4 B-3 C-4]
"""
import argparse, gc, json, math, os, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT.parent
OFFICIAL = LAB / 'IPL15-baseline' / 'official'
sys.path[:0] = [str(OFFICIAL), str(OFFICIAL / 'LIC-HPCM'), str(ROOT / 'prep')]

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


def pipe(cmd, data=None):
    p = subprocess.run([str(c) for c in cmd], input=data, capture_output=True)
    if p.returncode:
        raise RuntimeError(f'{Path(str(cmd[0])).name}: {p.stderr.decode(errors="replace")[-1200:]}')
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='083de90a97cd18c79b4f5811')
    ap.add_argument('--schedules', nargs='*', default=['A-4', 'B-3', 'C-4'])
    ap.add_argument('--threads', type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    from reduced_ctx import HPCMReduced, build_student_from_teacher
    from src.models.HPCM_Large import HPCM

    work = ROOT / 'work' / 'reduced-real' / args.only
    work.mkdir(parents=True, exist_ok=True)
    rawf = work / 'native4k.yuv'
    if not rawf.exists():
        pipe([FF, '-nostdin', '-hide_banner', '-v', 'error', '-y', '-i', SRC / f'{args.only}.png',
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

    base = json.loads((ROOT / 'baseline' / 'aom-p4.json').read_text())
    row = base['images'][args.only]

    def aom_at(v):
        pts = [dict(bytes=p['bytes'], vmaf=p['vmaf']) for p in row['points'].values()]
        pts.sort(key=lambda p: p['vmaf'])
        for a, b in zip(pts, pts[1:]):
            if a['vmaf'] <= v <= b['vmaf']:
                t = (v - a['vmaf']) / (b['vmaf'] - a['vmaf'])
                return math.exp((1 - t) * math.log(max(a['bytes'], 1)) + t * math.log(max(b['bytes'], 1)))
        return None

    teacher_sd = torch.load(LAB / 'IPL16-p1' / 'weights' / 'hpcm-large-0.013.pth',
                            map_location='cpu', weights_only=True)

    def run(net, tag):
        from src.entropy_models import ubransEncoder, ubransDecoder
        rgb = rgb_of(raw, W, H)
        x = torch.from_numpy(np.frombuffer(rgb, dtype='<u2').astype(np.float32)).reshape(H, W, 3)
        x = x.permute(2, 0, 1)[None] / 65535
        del rgb
        dy, dx = -H % 256, -W % 256
        padded = F.pad(x, (dx // 2, dx - dx // 2, dy // 2, dy - dy // 2))
        del x
        gc.collect()
        T = {}
        with torch.inference_mode():
            t = time.perf_counter()
            y = net.g_a(padded)
            del padded
            gc.collect()
            T['g_a'] = time.perf_counter() - t
            t = time.perf_counter()
            z = net.h_a(y)
            z_res = torch.round(z - net.means_hyper)
            params = net.h_s(z_res + net.means_hyper)
            T['h'] = time.perf_counter() - t
            t = time.perf_counter()
            yq, scales = net.compress_hpcm(
                y, params, net.y_spatial_prior_adaptor_list_s1, net.y_spatial_prior_s1_s2,
                net.y_spatial_prior_adaptor_list_s2, net.y_spatial_prior_s1_s2,
                net.y_spatial_prior_adaptor_list_s3, net.y_spatial_prior_s3,
                net.adaptive_params_list, net.context_net)
            T['ctx_enc'] = time.perf_counter() - t
            del y, params
            gc.collect()
            t = time.perf_counter()
            ez = ubransEncoder()
            net.compress_symbols(z_res, net.build_indexes_z(z_res.size()),
                                 net.quantized_cdf_z.cpu().numpy(),
                                 net.cdf_length_z.cpu().numpy(),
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
            T['dec_hyper'] = time.perf_counter() - t
            t = time.perf_counter()
            dy2 = ubransDecoder()
            dy2.set_stream(ys)
            yh = net.decompress_hpcm(p2, net.y_spatial_prior_adaptor_list_s1,
                                     net.y_spatial_prior_s1_s2, net.y_spatial_prior_adaptor_list_s2,
                                     net.y_spatial_prior_s1_s2, net.y_spatial_prior_adaptor_list_s3,
                                     net.y_spatial_prior_s3, net.adaptive_params_list,
                                     net.context_net, dy2)
            T['dec_ctx'] = time.perf_counter() - t
            del p2, zh
            gc.collect()
            t = time.perf_counter()
            out = net.g_s(yh).clamp(0, 1)
            T['g_s'] = time.perf_counter() - t
            del yh
            gc.collect()
        top, left = (out.shape[2] - H) // 2, (out.shape[3] - W) // 2
        out = out[:, :, top:top + H, left:left + W]
        rgbout = (out[0].permute(1, 2, 0) * 65535).round().numpy().astype('<u2').tobytes()
        del out
        gc.collect()
        rec = yuv_of(rgbout, W, H)
        v = score(rec, refv, work)
        del rec
        gc.collect()
        enc_s = T['g_a'] + T['h'] + T['ctx_enc'] + T['rans']
        dec_s = T['dec_hyper'] + T['dec_ctx'] + T['g_s']
        return dict(bytes=len(ys) + len(zs), vmaf=v, enc_s=round(enc_s, 2),
                    dec_s=round(dec_s, 2), stages={k: round(x, 2) for k, x in T.items()})

    results = {}
    # teacher
    net = HPCM().eval()
    torch.nn.Module.load_state_dict(net, teacher_sd, strict=False)
    net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
    results['teacher-10'] = run(net, 'teacher-10')
    print(f"teacher-10: {results['teacher-10']['bytes']:>8,} B  vmaf={results['teacher-10']['vmaf']:.2f}  "
          f"enc={results['teacher-10']['enc_s']:.1f}s dec={results['teacher-10']['dec_s']:.1f}s", flush=True)
    del net
    gc.collect()

    for sch in args.schedules:
        built = build_student_from_teacher(
            teacher_sd,
            ctx_s1=1,
            ctx_s2={'A-4': 1, 'B-3': 1, 'C-4': 2, 'D-2': 1}[sch],
            ctx_s3={'A-4': 2, 'B-3': 1, 'C-4': 1, 'D-2': 0}[sch],
            verbose=False)
        net = built[0] if isinstance(built, tuple) else built
        net = net.eval()
        net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
        results[sch] = run(net, sch)
        r = results[sch]
        ab = aom_at(r['vmaf'])
        r['aom_at_vmaf'] = ab
        r['ratio_vs_aom'] = r['bytes'] / ab if ab else None
        print(f"{sch:<11}: {r['bytes']:>8,} B  vmaf={r['vmaf']:.2f}  enc={r['enc_s']:.1f}s "
              f"dec={r['dec_s']:.1f}s  ratio={r['ratio_vs_aom']:.3f}", flush=True)
        del net
        gc.collect()

    (work / 'results.json').write_text(json.dumps(results, indent=2))
    print(f'\n-> {work / "results.json"}')


if __name__ == '__main__':
    main()
