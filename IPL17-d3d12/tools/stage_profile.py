"""Where do the 34 s go at 1920x1080? Per-stage profile of one HPCM round trip.

Splits the pipeline into every stage that will eventually run on D3D12:
  rgb48 conversion, g_a, h_a/h_s, the 10-step progressive context + rANS encode,
  rANS decode + progressive context decode, g_s, yuv conversion, and VMAF scoring.
"""
import argparse, json, math, struct, subprocess, sys, time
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
W4K, H4K, VW, VH = 3840, 2160, 1920, 1080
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


def resize10(raw, sw, sh, dw, dh):
    return pipe([FF, '-nostdin', '-hide_banner', '-v', 'error', '-y',
                 '-f', 'rawvideo', '-video_size', f'{sw}x{sh}', '-pixel_format', 'yuv420p10le',
                 *TAGS, '-i', 'pipe:0', '-vf', f'scale={dw}:{dh}:{SCALE_PC}',
                 '-frames:v', '1', '-pix_fmt', 'yuv420p10le', '-f', 'rawvideo', 'pipe:1'], raw)


def build(q):
    from src.models.HPCM_Large import HPCM
    net = HPCM().eval()
    wd = OFFICIAL / 'weights' if q in (1, 2, 3) else LAB / 'IPL16-p1' / 'weights'
    net.load_state_dict(torch.load(wd / f'hpcm-large-{QN[q]}.pth', map_location='cpu',
                                   weights_only=True), strict=True)
    net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
    return net


def vmaf_time(rec4k, refv, work):
    D = ['-f', 'rawvideo', '-pixel_format', 'yuv420p10le', '-video_size', f'{VW}x{VH}',
         '-framerate', '24', '-chroma_sample_location', 'center', '-color_range', 'tv',
         '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709']
    t = time.perf_counter()
    v10 = pipe([FF, '-hide_banner', '-nostdin', '-v', 'error', '-xerror', '-y', '-filter_threads', '1',
                '-f', 'rawvideo', '-video_size', f'{W4K}x{H4K}', '-pixel_format', 'yuv420p10le', *TAGS,
                '-i', 'pipe:0', '-map', '0:v:0',
                '-vf', f'scale=w={VW}:h={VH}:{VIEW},format=pix_fmts=yuv420p10le,setsar=1',
                '-frames:v', '1', '-c:v', 'rawvideo', '-threads:v', '1', '-pix_fmt', '+yuv420p10le',
                '-f', 'rawvideo', 'pipe:1'], rec4k)
    t_view = time.perf_counter() - t
    if not (work / 'model.json').exists():
        import shutil
        shutil.copyfile(MODEL, work / 'model.json')
    opts = r'\\:'.join(['path=model.json', f'cambi.enc_width={W4K}', f'cambi.enc_height={H4K}',
                        'cambi.enc_bitdepth=10'])
    graph = (f'[0:v]setpts=PTS-STARTPTS[d];[1:v]setpts=PTS-STARTPTS[r];'
             f'[d][r]libvmaf=model={opts}:log_fmt=json:log_path=score.json:n_threads=1')
    t = time.perf_counter()
    subprocess.run([str(c) for c in [FF, '-hide_banner', '-nostdin', '-v', 'error', '-xerror', '-y',
                                     '-filter_complex_threads', '1', *D, '-i', 'pipe:0',
                                     *D, '-i', refv, '-filter_complex', graph, '-frames:v', '1',
                                     '-f', 'null', '-']],
                   input=v10, capture_output=True, check=True, cwd=work)
    t_score = time.perf_counter() - t
    v = json.loads((work / 'score.json').read_bytes())['frames'][0]['metrics']['vmaf']
    return v, t_view, t_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='083de90a97cd18c79b4f5811')
    ap.add_argument('--scale', type=int, default=8)
    ap.add_argument('--q', type=int, default=6)
    ap.add_argument('--threads', type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    work = ROOT / 'work' / 'stage-profile'
    work.mkdir(parents=True, exist_ok=True)
    fourk = work / 'native4k.yuv'
    if not fourk.exists():
        pipe([FF, '-nostdin', '-hide_banner', '-v', 'error', '-y', '-i', SRC / f'{a.only}.png',
              '-vf', CONV, '-frames:v', '1', '-pix_fmt', 'yuv420p10le', '-f', 'rawvideo', str(fourk)])
    raw4k = fourk.read_bytes()
    refv = work / 'ref1080.yuv'
    if not refv.exists():
        refv.write_bytes(pipe([FF, '-hide_banner', '-nostdin', '-v', 'error', '-xerror', '-y',
                               '-filter_threads', '1', '-f', 'rawvideo', '-video_size', f'{W4K}x{H4K}',
                               '-pixel_format', 'yuv420p10le', *TAGS, '-i', 'pipe:0', '-map', '0:v:0',
                               '-vf', f'scale=w={VW}:h={VH}:{VIEW},format=pix_fmts=yuv420p10le,setsar=1',
                               '-frames:v', '1', '-c:v', 'rawvideo', '-threads:v', '1',
                               '-pix_fmt', '+yuv420p10le', '-f', 'rawvideo', 'pipe:1'], raw4k))

    sw, sh = (((v * a.scale + 16) // 32) * 2 for v in (W4K, H4K))
    t = time.perf_counter()
    src = resize10(raw4k, W4K, H4K, sw, sh) if (sw, sh) != (W4K, H4K) else raw4k
    t_resize = time.perf_counter() - t

    net = build(a.q)
    T = {}

    t = time.perf_counter()
    rgb = rgb_of(src, sw, sh)
    T['ffmpeg_rgb48'] = time.perf_counter() - t

    t = time.perf_counter()
    x = torch.from_numpy(np.frombuffer(rgb, dtype='<u2').astype(np.float32)).reshape(sh, sw, 3)
    x = x.permute(2, 0, 1)[None] / 65535
    dy, dx = -sh % 256, -sw % 256
    padded = F.pad(x, (dx // 2, dx - dx // 2, dy // 2, dy - dy // 2))
    T['torch_prep_pad'] = time.perf_counter() - t
    del x, rgb

    with torch.inference_mode():
        t = time.perf_counter()
        y = net.g_a(padded)
        T['g_a'] = time.perf_counter() - t

        t = time.perf_counter()
        z = net.h_a(y)
        z_res = torch.round(z - net.means_hyper)
        params = net.h_s(z_res + net.means_hyper)
        T['h_a_h_s'] = time.perf_counter() - t

        t = time.perf_counter()
        yq, scales = net.compress_hpcm(
            y, params, net.y_spatial_prior_adaptor_list_s1, net.y_spatial_prior_s1_s2,
            net.y_spatial_prior_adaptor_list_s2, net.y_spatial_prior_s1_s2,
            net.y_spatial_prior_adaptor_list_s3, net.y_spatial_prior_s3,
            net.adaptive_params_list, net.context_net)
        T['context_10step'] = time.perf_counter() - t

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

        t = time.perf_counter()
        dz = ubransDecoder()
        dz.set_stream(zs)
        zh = net.decompress_symbols(net.build_indexes_z(z_res.size()),
                                    net.quantized_cdf_z.cpu().numpy(),
                                    net.cdf_length_z.cpu().numpy(), net.offset_z.cpu().numpy(), dz)
        zh = zh + net.means_hyper
        p2 = net.h_s(zh)
        T['dec_hyper'] = time.perf_counter() - t

        t = time.perf_counter()
        dy2 = ubransDecoder()
        dy2.set_stream(ys)
        yh = net.decompress_hpcm(p2, net.y_spatial_prior_adaptor_list_s1, net.y_spatial_prior_s1_s2,
                                 net.y_spatial_prior_adaptor_list_s2, net.y_spatial_prior_s1_s2,
                                 net.y_spatial_prior_adaptor_list_s3, net.y_spatial_prior_s3,
                                 net.adaptive_params_list, net.context_net, dy2)
        T['dec_context_rans'] = time.perf_counter() - t

        t = time.perf_counter()
        out = net.g_s(yh).clamp(0, 1)
        T['g_s'] = time.perf_counter() - t

    top, left = (out.shape[2] - sh) // 2, (out.shape[3] - sw) // 2
    out = out[:, :, top:top + sh, left:left + sw]
    t = time.perf_counter()
    rgbout = (out[0].permute(1, 2, 0) * 65535).round().numpy().astype('<u2').tobytes()
    T['to_rgb_tensor'] = time.perf_counter() - t
    del out

    t = time.perf_counter()
    rec = yuv_of(rgbout, sw, sh)
    T['ffmpeg_rgb48_to_yuv'] = time.perf_counter() - t
    if (sw, sh) != (W4K, H4K):
        t = time.perf_counter()
        rec = resize10(rec, sw, sh, W4K, H4K)
        T['resize_to_4k'] = time.perf_counter() - t

    v, t_view, t_score = vmaf_time(rec, refv, work)
    T['vmaf_view'] = t_view
    T['vmaf_score'] = t_score

    nbytes = len(ys) + len(zs)
    total = t_resize + sum(T.values())
    T['_resize_source'] = t_resize
    print(json.dumps(dict(image=a.only, size=[sw, sh], bytes=nbytes, vmaf=v,
                          total_s=round(total, 3),
                          stages={k: round(vv, 3) for k, vv in T.items()} | {
                              'pct': {k: round(100 * vv / total, 1) for k, vv in T.items() if vv}},
                          ), indent=2))
    (work / f'profile-{a.only}-s{a.scale}.json').write_text(json.dumps(
        dict(image=a.only, size=[sw, sh], bytes=nbytes, vmaf=v, total_s=total, stages=T), indent=2))


if __name__ == '__main__':
    main()
