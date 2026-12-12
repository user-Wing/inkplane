"""Does the neural codec actually rebuild 4K detail, or just hide it under the 1080p viewport?

VMAF v1 scores a 1920x1080 viewport, so it is blind to true 4K high-frequency content.
To answer the user's question honestly we need a metric that looks at the FULL 4K raster.
This computes full-resolution Y-PSNR and compares three paths against the same source:

  A) native 4K neural   : 3840x2160 encoded, 3840x2160 decoded (no resampling)
  B) half-res neural    : 1920x1080 encoded, Lanczos upsampled to 3840x2160
  C) AOM p4 at 4K       : matched to roughly the same VMAF as (A)

If (B) looks much worse than (A) at full resolution, then the half-res path really was
hiding detail loss under the viewport, and the native-4K number is the honest one.
"""
import json, math, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT.parent
OFFICIAL = LAB / 'IPL15-baseline' / 'official'
sys.path[:0] = [str(OFFICIAL), str(OFFICIAL / 'LIC-HPCM')]

import numpy as np
import torch
import torch.nn.functional as F

FF = Path(r'C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\ffmpeg.exe')
SRC = Path(r'D:\Animation-Frame\Frames\20X-3840-2160')
W, H = 3840, 2160
QN = {1: '0.025', 2: '0.0483', 3: '0.0035', 4: '0.0018', 5: '0.0067', 6: '0.013'}
TAGS = ['-color_range', 'pc', '-colorspace', 'bt709', '-color_primaries', 'bt709',
        '-color_trc', 'bt709', '-chroma_sample_location', 'center']
CONV = ('scale=out_color_matrix=bt709:out_range=full:flags=bicubic+accurate_rnd+full_chroma_int:'
        'out_h_chr_pos=128:out_v_chr_pos=128,format=yuv420p10le')
SCALE_PC = ('flags=bicubic+accurate_rnd+bitexact:in_range=pc:out_range=pc:'
            'in_chroma_loc=center:out_chroma_loc=center')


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


def build(q):
    from src.models.HPCM_Large import HPCM
    net = HPCM().eval()
    wd = OFFICIAL / 'weights' if q in (1, 2, 3) else LAB / 'IPL16-p1' / 'weights'
    net.load_state_dict(torch.load(wd / f'hpcm-large-{QN[q]}.pth', map_location='cpu',
                                   weights_only=True), strict=True)
    net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
    return net


def roundtrip(net, raw, w, h):
    rgb = rgb_of(raw, w, h)
    x = torch.from_numpy(np.frombuffer(rgb, dtype='<u2').astype(np.float32)).reshape(h, w, 3)
    x = x.permute(2, 0, 1)[None] / 65535
    del rgb
    dy, dx = -h % 256, -w % 256
    padded = F.pad(x, (dx // 2, dx - dx // 2, dy // 2, dy - dy // 2))
    del x
    with torch.inference_mode():
        y = net.g_a(padded)
        z = net.h_a(y)
        z_res = torch.round(z - net.means_hyper)
        params = net.h_s(z_res + net.means_hyper)
        yq, scales = net.compress_hpcm(
            y, params, net.y_spatial_prior_adaptor_list_s1, net.y_spatial_prior_s1_s2,
            net.y_spatial_prior_adaptor_list_s2, net.y_spatial_prior_s1_s2,
            net.y_spatial_prior_adaptor_list_s3, net.y_spatial_prior_s3,
            net.adaptive_params_list, net.context_net)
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
    top, left = (out.shape[2] - h) // 2, (out.shape[3] - w) // 2
    out = out[:, :, top:top + h, left:left + w].clamp(0, 1)
    rgbout = (out[0].permute(1, 2, 0) * 65535).round().numpy().astype('<u2').tobytes()
    del out
    return len(ys) + len(zs), yuv_of(rgbout, w, h)


def y_psnr(a, b, w=W, h=H):
    """Full-raster luma PSNR on 10-bit planes, both packed yuv420p10le."""
    pa = np.frombuffer(a, '<u2', w * h).astype(np.int32)
    pb = np.frombuffer(b, '<u2', w * h).astype(np.int32)
    mse = float(np.mean((pa - pb) ** 2))
    return 10 * math.log10(1023.0 ** 2 / mse) if mse > 0 else 99.0


def resize10(raw, sw, sh, dw, dh):
    return pipe([FF, '-nostdin', '-hide_banner', '-v', 'error', '-y',
                 '-f', 'rawvideo', '-video_size', f'{sw}x{sh}', '-pixel_format', 'yuv420p10le',
                 *TAGS, '-i', 'pipe:0', '-vf', f'scale={dw}:{dh}:{SCALE_PC}',
                 '-frames:v', '1', '-pix_fmt', 'yuv420p10le', '-f', 'rawvideo', 'pipe:1'], raw)


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else '083de90a97cd18c79b4f5811'
    work = ROOT / 'work' / 'fidelity' / name
    work.mkdir(parents=True, exist_ok=True)
    rawf = work / 'native4k.yuv'
    if not rawf.exists():
        pipe([FF, '-nostdin', '-hide_banner', '-v', 'error', '-y', '-i', SRC / f'{name}.png',
              '-vf', CONV, '-frames:v', '1', '-pix_fmt', 'yuv420p10le', '-f', 'rawvideo',
              str(rawf)])
    raw = rawf.read_bytes()
    net = build(6)
    out = {}

    # A) native 4K
    nb, rec4k = roundtrip(net, raw, W, H)
    out['native4k'] = dict(bytes=nb, y_psnr=y_psnr(rec4k, raw))
    del rec4k
    import gc
    gc.collect()

    # B) half resolution, then Lanczos back to 4K
    sw, sh = W // 2, H // 2
    small = resize10(raw, W, H, sw, sh)
    nb2, rec_small = roundtrip(net, small, sw, sh)
    del small
    gc.collect()
    rec_up = resize10(rec_small, sw, sh, W, H)
    del rec_small
    gc.collect()
    out['half_upsampled'] = dict(bytes=nb2, y_psnr=y_psnr(rec_up, raw))
    del rec_up, net
    gc.collect()

    # C) a bilinear/bicubic baseline for scale: what pure upsampling of the SOURCE costs
    src_up = resize10(resize10(raw, W, H, sw, sh), sw, sh, W, H)
    out['source_up_down'] = dict(bytes=0, y_psnr=y_psnr(src_up, raw),
                                 note='source down+up, upper bound on what any 1080p rail can reach')

    print(json.dumps(dict(image=name, paths=out), indent=2))
    (work / 'fidelity.json').write_text(json.dumps(dict(image=name, paths=out), indent=2))


if __name__ == '__main__':
    main()
