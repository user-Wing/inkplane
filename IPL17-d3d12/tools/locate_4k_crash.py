"""Locate the native-4K second-device crash: which call dies, and does the patched rANS help.

The 512x512 cross-device test passed (IPL7 detected the disagreement, no crash). At 4K the
second-device path died with 0xC0000005. This isolates the exact call.
"""
import gc, math, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT.parent
sys.path[:0] = [str(LAB / 'IPL15-baseline' / 'official'),
                 str(LAB / 'IPL15-baseline' / 'official' / 'LIC-HPCM'),
                 str(ROOT / 'tools')]

import numpy as np
import torch
import torch.nn.functional as F

from use_patched_rans import install
install()

FF = Path(r'C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\ffmpeg.exe')
SRC = Path(r'D:\Animation-Frame\Frames\20X-3840-2160')
W, H = 3840, 2160
TAGS = ['-color_range', 'pc', '-colorspace', 'bt709', '-color_primaries', 'bt709',
        '-color_trc', 'bt709', '-chroma_sample_location', 'center']
CONV = ('scale=out_color_matrix=bt709:out_range=full:flags=bicubic+accurate_rnd+full_chroma_int:'
        'out_h_chr_pos=128:out_v_chr_pos=128,format=yuv420p10le')


def build():
    from src.models.HPCM_Large import HPCM
    net = HPCM().eval()
    sd = torch.load(LAB / 'IPL16-p1' / 'weights' / 'hpcm-large-0.013.pth',
                    map_location='cpu', weights_only=True)
    torch.nn.Module.load_state_dict(net, sd, strict=False)
    net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
    return net


def main():
    import src.entropy_models as em
    work = ROOT / 'work' / 'ipl7-4k'
    work.mkdir(parents=True, exist_ok=True)
    rawf = work / 'src.yuv'
    if not rawf.exists():
        subprocess.run([str(FF), '-nostdin', '-hide_banner', '-v', 'error', '-y',
                        '-i', str(SRC / '083de90a97cd18c79b4f5811.png'), '-vf', CONV,
                        '-frames:v', '1', '-pix_fmt', 'yuv420p10le', '-f', 'rawvideo',
                        str(rawf)], check=True)
    raw = rawf.read_bytes()

    torch.set_num_threads(8)
    net = build()
    rgb = subprocess.run([str(FF), '-v', 'error', '-threads', '1', '-filter_threads', '1',
                          '-f', 'rawvideo', '-video_size', f'{W}x{H}',
                          '-pixel_format', 'yuv420p10le', *TAGS, '-i', 'pipe:0', '-vf',
                          'scale=flags=bicubic+accurate_rnd+bitexact:in_range=pc:out_range=pc:'
                          'in_color_matrix=bt709:out_color_matrix=bt709:'
                          'in_chroma_loc=center:out_chroma_loc=center,format=rgb48le',
                          '-frames:v', '1', '-threads', '1', '-pix_fmt', '+rgb48le',
                          '-f', 'rawvideo', 'pipe:1'], input=raw, capture_output=True,
                         check=True).stdout
    x = torch.from_numpy(np.frombuffer(rgb, dtype='<u2').astype(np.float32)).reshape(H, W, 3)
    x = x.permute(2, 0, 1)[None] / 65535
    del rgb
    dy, dx = -H % 256, -W % 256
    padded = F.pad(x, (dx // 2, dx - dx // 2, dy // 2, dy - dy // 2))
    del x
    gc.collect()
    torch.save(padded, work / 'padded.pt')

    with torch.inference_mode():
        print('encode ...', flush=True)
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
        ez = em.ubransEncoder()
        net.compress_symbols(z_res, net.build_indexes_z(z_res.size()),
                             net.quantized_cdf_z.cpu().numpy(),
                             net.cdf_length_z.cpu().numpy(),
                             net.offset_z.cpu().numpy(), ez)
        zs = ez.flush()
        ey = em.ubransEncoder()
        for i in range(len(yq)):
            net.compress_symbols(yq[i], net.build_indexes_conditional(scales[i]),
                                 net.quantized_cdf_y.cpu().numpy(),
                                 net.cdf_length_y.cpu().numpy(),
                                 net.offset_y.cpu().numpy(), ey)
        ys = ey.flush()
        del y, params, yq
        gc.collect()
    print(f'encoded y={len(ys)} z={len(zs)}', flush=True)

    torch.set_num_threads(1)
    net2 = build()
    gc.collect()
    padded2 = torch.load(work / 'padded.pt')
    with torch.inference_mode():
        print('2nd device: own scales ...', flush=True)
        y2 = net2.g_a(padded2)
        z2 = net2.h_a(y2)
        z_res2 = torch.round(z2 - net2.means_hyper)
        params2 = net2.h_s(z_res2 + net2.means_hyper)
        _, scales2 = net2.compress_hpcm(
            y2, params2, net2.y_spatial_prior_adaptor_list_s1, net2.y_spatial_prior_s1_s2,
            net2.y_spatial_prior_adaptor_list_s2, net2.y_spatial_prior_s1_s2,
            net2.y_spatial_prior_adaptor_list_s3, net2.y_spatial_prior_s3,
            net2.adaptive_params_list, net2.context_net)
        del y2, params2
        gc.collect()
        print('  ok', flush=True)

        print('2nd device: decode z ...', flush=True)
        dz2 = em.ubransDecoder()
        dz2.set_stream(zs)
        zh2 = net2.decompress_symbols(net2.build_indexes_z(tuple(z_res.size())),
                                      net2.quantized_cdf_z.cpu().numpy(),
                                      net2.cdf_length_z.cpu().numpy(),
                                      net2.offset_z.cpu().numpy(), dz2)
        print('  z done used=', dz2.bytes_used(), 'declared=', dz2.declared_bytes(), flush=True)
        zh2 = zh2 + net2.means_hyper
        p22 = net2.h_s(zh2)
        del zh2
        gc.collect()
        print('2nd device: decode y (decompress_hpcm) ...', flush=True)
        dy22 = em.ubransDecoder()
        dy22.set_stream(ys)
        yh2 = net2.decompress_hpcm(p22, net2.y_spatial_prior_adaptor_list_s1,
                                  net2.y_spatial_prior_s1_s2,
                                  net2.y_spatial_prior_adaptor_list_s2,
                                  net2.y_spatial_prior_s1_s2,
                                  net2.y_spatial_prior_adaptor_list_s3,
                                  net2.y_spatial_prior_s3, net2.adaptive_params_list,
                                  net2.context_net, dy22)
        print('  y done used=', dy22.bytes_used(), 'declared=', dy22.declared_bytes(), flush=True)
    print('NO CRASH')


if __name__ == '__main__':
    main()
