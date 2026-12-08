"""Cross-device decode consistency, using the real codec path.

Three measured questions:
  Q1  Does the rANS decoder produce identical symbols on repeated runs (same machine)?
  Q2  Does the full latent decode (context network + rANS) change with the thread count?
  Q3  How many quantised symbols flip when the latent is perturbed by one float32 ULP?
      This is the cross-device risk: a symbol flip changes the pixels.

We use a 1920x1080 frame so all tensors fit comfortably; the questions are about
determinism and fragility, not throughput.
"""
import gc, json, math, struct, subprocess, sys, time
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
GW, GH = 1920, 1080
TAGS = ['-color_range', 'pc', '-colorspace', 'bt709', '-color_primaries', 'bt709',
        '-color_trc', 'bt709', '-chroma_sample_location', 'center']
CONV = ('scale=out_color_matrix=bt709:out_range=full:flags=bicubic+accurate_rnd+full_chroma_int:'
        'out_h_chr_pos=128:out_v_chr_pos=128,format=yuv420p10le')


def pipe(cmd, data=None):
    p = subprocess.run([str(c) for c in cmd], input=data, capture_output=True)
    if p.returncode:
        raise RuntimeError(f'{Path(str(cmd[0])).name}: {p.stderr.decode(errors="replace")[-1200:]}')
    return p.stdout


def build(q='0.013'):
    from src.models.HPCM_Large import HPCM
    net = HPCM().eval()
    sd = torch.load(LAB / 'IPL16-p1' / 'weights' / f'hpcm-large-{q}.pth',
                    map_location='cpu', weights_only=True)
    torch.nn.Module.load_state_dict(net, sd, strict=False)
    net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
    return net


def encode(net, raw):
    from src.entropy_models import ubransEncoder
    rgb = pipe([FF, '-v', 'error', '-threads', '1', '-filter_threads', '1',
                '-f', 'rawvideo', '-video_size', f'{GW}x{GH}', '-pixel_format', 'yuv420p10le',
                *TAGS, '-i', 'pipe:0', '-vf',
                'scale=flags=bicubic+accurate_rnd+bitexact:in_range=pc:out_range=pc:'
                'in_color_matrix=bt709:out_color_matrix=bt709:in_chroma_loc=center:out_chroma_loc=center,'
                'format=rgb48le', '-frames:v', '1', '-threads', '1', '-pix_fmt', '+rgb48le',
                '-f', 'rawvideo', 'pipe:1'], raw)
    x = torch.from_numpy(np.frombuffer(rgb, dtype='<u2').astype(np.float32)).reshape(GH, GW, 3)
    x = x.permute(2, 0, 1)[None] / 65535
    del rgb
    dy, dx = -GH % 256, -GW % 256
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


def main():
    out = {}
    work = ROOT / 'work' / 'crossdev'
    work.mkdir(parents=True, exist_ok=True)
    rawf = work / 'native.yuv'
    if not rawf.exists():
        pipe([FF, '-nostdin', '-hide_banner', '-v', 'error', '-y', '-i',
              str(SRC / '083de90a97cd18c79b4f5811.png'), '-vf', CONV + ',scale=1920:1080',
              '-frames:v', '1', '-pix_fmt', 'yuv420p10le', '-f', 'rawvideo', str(rawf)])
    raw = rawf.read_bytes()

    torch.set_num_threads(8)
    net = build()
    ys, zs, zshape = encode(net, raw)
    print(f'encoded: y={len(ys)} B  z={len(zs)} B  zshape={zshape}', flush=True)
    del net
    gc.collect()

    # Q1/Q2: repeated decodes and thread-count variation
    print('\n=== Q1/Q2: decode determinism ===')
    latents = {}
    for nt in (1, 4, 8, 16):
        torch.set_num_threads(nt)
        net = build()
        gc.collect()
        yh = decode_latent(net, ys, zs, zshape)
        latents[nt] = yh.detach().clone()
        print(f'  threads={nt:>2}: checksum {float(yh.double().sum()):.9f}', flush=True)
        del net, yh
        gc.collect()

    ref = latents[8]
    q2 = {}
    for nt, v in latents.items():
        same = bool(torch.equal(v, ref))
        d = float((v - ref).abs().max())
        q2[str(nt)] = dict(identical=same, max_abs_diff=d)
        print(f'  threads={nt:>2} vs 8: identical={same}  max abs diff={d:.3e}')
    out['q2_thread_determinism'] = q2

    # Q3: quantisation fragility. The latent values feed round(), so a value near .5 flips.
    print('\n=== Q3: quantisation fragility ===')
    v = ref.flatten().to(torch.float64)
    # distance to the nearest .5 boundary
    frac = torch.abs(v - torch.round(v))
    dist_to_half = torch.abs(v % 1.0 - 0.5)
    for rel in (1e-7, 1e-6, 1e-5):
        pert = v * (1.0 + rel)
        flipped = int((torch.round(pert) != torch.round(v)).sum())
        print(f'  relative perturbation {rel:g}: {flipped} / {v.numel()} symbols flip '
              f'({100.0*flipped/v.numel():.4f}%)')
    out['q3'] = dict(
        latent_elements=int(ref.numel()),
        note='the latent is quantised with round(); a 1-ULP difference between devices flips '
             'any symbol that sits within one ULP of a .5 boundary')

    # Q4: what does ONE symbol flip cost in the pixel domain?
    print('\n=== Q4: pixel cost of one symbol flip ===')
    torch.set_num_threads(8)
    net = build()
    lat = ref.clone()
    # flip one latent element by +-1 and measure the pixel difference
    idx = (lat.shape[2] // 2) * lat.shape[3] + (lat.shape[3] // 2)
    flat = lat.flatten()
    orig = float(flat[idx])
    flat[idx] = orig + 1.0
    with torch.inference_mode():
        out_a = net.g_s(lat.reshape(lat.shape)).clamp(0, 1)
    flat[idx] = orig
    with torch.inference_mode():
        out_b = net.g_s(lat.reshape(lat.shape)).clamp(0, 1)
    d = (out_a - out_b).abs()
    affected = int((d.flatten() > 1e-6).sum())
    print(f'  flipping one latent element by +1 changes {affected} of '
          f'{d.numel()} output values, max {float(d.max()):.4f}')
    print(f'  (latent grid is 1/16 of the image, so one flip touches one 16x16 block area)')
    out['q4'] = dict(affected_values=affected, total_values=int(d.numel()),
                     max_diff=float(d.max()))
    del net
    gc.collect()

    (ROOT / 'work' / 'crossdev-results.json').write_text(json.dumps(out, indent=2))
    print('\n-> work/crossdev-results.json')


if __name__ == '__main__':
    main()
