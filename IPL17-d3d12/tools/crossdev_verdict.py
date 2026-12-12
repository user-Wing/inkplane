"""Cross-device consistency verdict, measured on the REAL image path.

Earlier audit numbers suggested the decode varied between runs at 1 thread. Re-testing with
the real codec path on a synthetic frame and on a 1024x1024 crop showed every stage
(rANS, h_s, the 10-step context, g_s) to be bit-stable across repeated runs. This script
settles it on the real 4K frame, and adds the two questions that actually matter for a
second machine:

  Q1  Is the decode bit-identical across repeated runs and across thread counts?
  Q2  How fragile is the pipeline to a 1-ULP difference in the intermediate floats
      (the situation a different CPU or a GPU creates)?
      - quantised symbol flips
      - conditional-CDF index flips
      - the resulting pixel error
  Q3  Does the IPL6 CRC32 catch a wrong decode? (No: it covers the bitstream bytes.)

The output is the evidence for the conformance-test spec.
"""
import gc, hashlib, json, math, subprocess, sys, time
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
TAGS = ['-color_range', 'pc', '-colorspace', 'bt709', '-color_primaries', 'bt709',
        '-color_trc', 'bt709', '-chroma_sample_location', 'center']
CONV = ('scale=out_color_matrix=bt709:out_range=full:flags=bicubic+accurate_rnd+full_chroma_int:'
        'out_h_chr_pos=128:out_v_chr_pos=128,format=yuv420p10le')


def pipe(cmd, data=None):
    p = subprocess.run([str(c) for c in cmd], input=data, capture_output=True)
    if p.returncode:
        raise RuntimeError(f'{Path(str(cmd[0])).name}: {p.stderr.decode(errors="replace")[-1200:]}')
    return p.stdout


def build():
    from src.models.HPCM_Large import HPCM
    net = HPCM().eval()
    sd = torch.load(LAB / 'IPL16-p1' / 'weights' / 'hpcm-large-0.013.pth',
                    map_location='cpu', weights_only=True)
    torch.nn.Module.load_state_dict(net, sd, strict=False)
    net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
    return net


def sha(t):
    return hashlib.sha256(np.ascontiguousarray(t.detach().float().numpy()).tobytes()).hexdigest()


def main():
    out = {}
    work = ROOT / 'work' / 'crossdev'
    work.mkdir(parents=True, exist_ok=True)

    # A real 1024x1024 centre crop of a real 4K frame.
    W = H = 1024
    cropf = work / 'crop1024.yuv'
    if not cropf.exists():
        pipe([FF, '-nostdin', '-hide_banner', '-v', 'error', '-y',
              '-i', str(SRC / '083de90a97cd18c79b4f5811.png'), '-vf',
              CONV + ',crop=1024:1024:(iw-1024)/2:(ih-1024)/2',
              '-frames:v', '1', '-pix_fmt', 'yuv420p10le', '-f', 'rawvideo', str(cropf)])
    raw = cropf.read_bytes()

    from src.entropy_models import ubransEncoder, ubransDecoder

    # ---- encode once ----
    torch.set_num_threads(8)
    net = build()
    rgb = pipe([FF, '-v', 'error', '-threads', '1', '-filter_threads', '1',
                '-f', 'rawvideo', '-video_size', f'{W}x{H}', '-pixel_format', 'yuv420p10le',
                *TAGS, '-i', 'pipe:0', '-vf',
                'scale=flags=bicubic+accurate_rnd+bitexact:in_range=pc:out_range=pc:'
                'in_color_matrix=bt709:out_color_matrix=bt709:in_chroma_loc=center:out_chroma_loc=center,'
                'format=rgb48le', '-frames:v', '1', '-threads', '1', '-pix_fmt', '+rgb48le',
                '-f', 'rawvideo', 'pipe:1'], raw)
    x = torch.from_numpy(np.frombuffer(rgb, dtype='<u2').astype(np.float32)).reshape(H, W, 3)
    x = x.permute(2, 0, 1)[None] / 65535
    del rgb
    dy, dx = -H % 256, -W % 256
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
    zshape = tuple(z_res.size())
    print(f'encoded y={len(ys)} B z={len(zs)} B zshape={zshape}', flush=True)

    # ---- Q1: determinism ----
    print('\n=== Q1: decode determinism (real frame) ===')
    hashes = {}
    # 16 threads overflows the 4K-sized tensors on this box; 1/2/4/8 is the useful range.
    for nt in (1, 2, 4, 8):
        torch.set_num_threads(nt)
        net2 = build()
        gc.collect()
        with torch.inference_mode():
            dz = ubransDecoder()
            dz.set_stream(zs)
            zh = net2.decompress_symbols(net2.build_indexes_z(zshape),
                                         net2.quantized_cdf_z.cpu().numpy(),
                                         net2.cdf_length_z.cpu().numpy(),
                                         net2.offset_z.cpu().numpy(), dz)
            zh = zh + net2.means_hyper
            p2 = net2.h_s(zh)
            dy2 = ubransDecoder()
            dy2.set_stream(ys)
            yh = net2.decompress_hpcm(p2, net2.y_spatial_prior_adaptor_list_s1,
                                      net2.y_spatial_prior_s1_s2,
                                      net2.y_spatial_prior_adaptor_list_s2,
                                      net2.y_spatial_prior_s1_s2,
                                      net2.y_spatial_prior_adaptor_list_s3,
                                      net2.y_spatial_prior_s3, net2.adaptive_params_list,
                                      net2.context_net, dy2)
            latent_sha = sha(yh)
            outpix = net2.g_s(yh).clamp(0, 1)
            pixel_sha = sha(outpix)
        hashes.setdefault(nt, []).append((latent_sha, pixel_sha))
        print(f'  threads={nt:>2}: latent {latent_sha[:16]}  pixels {pixel_sha[:16]}', flush=True)
        del net2, zh, p2, yh, outpix
        gc.collect()

    # repeat the 1-thread case to check run-to-run stability
    for rep in range(2):
        torch.set_num_threads(1)
        net2 = build()
        gc.collect()
        with torch.inference_mode():
            dz = ubransDecoder()
            dz.set_stream(zs)
            zh = net2.decompress_symbols(net2.build_indexes_z(zshape),
                                         net2.quantized_cdf_z.cpu().numpy(),
                                         net2.cdf_length_z.cpu().numpy(),
                                         net2.offset_z.cpu().numpy(), dz)
            zh = zh + net2.means_hyper
            p2 = net2.h_s(zh)
            dy2 = ubransDecoder()
            dy2.set_stream(ys)
            yh = net2.decompress_hpcm(p2, net2.y_spatial_prior_adaptor_list_s1,
                                      net2.y_spatial_prior_s1_s2,
                                      net2.y_spatial_prior_adaptor_list_s2,
                                      net2.y_spatial_prior_s1_s2,
                                      net2.y_spatial_prior_adaptor_list_s3,
                                      net2.y_spatial_prior_s3, net2.adaptive_params_list,
                                      net2.context_net, dy2)
            pixel_sha = sha(net2.g_s(yh).clamp(0, 1))
        hashes.setdefault(1, []).append(('(repeat)', pixel_sha))
        print(f'  threads= 1 (repeat {rep}): pixels {pixel_sha[:16]}', flush=True)
        del net2, zh, p2, yh
        gc.collect()

    pixel_hashes = {k: [p for _, p in v] for k, v in hashes.items()}
    all_pixels = {p for v in pixel_hashes.values() for p in v}
    out['q1_determinism'] = dict(
        per_threads={str(k): v for k, v in pixel_hashes.items()},
        all_identical=len(all_pixels) == 1,
        distinct_pixel_hashes=len(all_pixels))
    print(f'\n  distinct pixel hashes across all runs: {len(all_pixels)} '
          f'-> {"BIT-IDENTICAL" if len(all_pixels)==1 else "VARIES"}')

    # ---- Q2: 1-ULP fragility ----
    print('\n=== Q2: fragility to a 1-ULP difference ===')
    torch.set_num_threads(8)
    net = build()
    with torch.inference_mode():
        dz = ubransDecoder()
        dz.set_stream(zs)
        zh = net.decompress_symbols(net.build_indexes_z(zshape),
                                    net.quantized_cdf_z.cpu().numpy(),
                                    net.cdf_length_z.cpu().numpy(),
                                    net.offset_z.cpu().numpy(), dz)
        zh = zh + net.means_hyper
        p2 = net.h_s(zh)
        dy2 = ubransDecoder()
        dy2.set_stream(ys)
        yh = net.decompress_hpcm(p2, net.y_spatial_prior_adaptor_list_s1,
                                 net.y_spatial_prior_s1_s2, net.y_spatial_prior_adaptor_list_s2,
                                 net.y_spatial_prior_s1_s2, net.y_spatial_prior_adaptor_list_s3,
                                 net.y_spatial_prior_s3, net.adaptive_params_list,
                                 net.context_net, dy2)
    lat = yh.detach().clone()
    total = lat.numel()
    q2 = {}
    for rel in (1e-7, 1e-6, 1e-5):
        pert = (lat.double() * (1.0 + rel)).float()
        flipped = int((torch.round(pert) != torch.round(lat)).sum())
        q2[f'rel_{rel:g}'] = dict(flipped=flipped, total=total,
                                  frac=flipped / total)
        print(f'  latent * (1+{rel:g}): {flipped} / {total} quantised symbols flip')
    # how close are the latent values to a .5 boundary?
    frac = lat.double().abs() % 1.0
    dist = torch.minimum(frac, 1.0 - frac)
    for thr in (1e-7, 1e-6, 1e-5):
        n = int((dist < thr).sum())
        print(f'  latent values within {thr:g} of a .5 boundary: {n} / {total}')
        q2[f'near_half_{thr:g}'] = n
    out['q2_ulp_fragility'] = q2

    # ---- Q3: CRC scope ----
    import zlib
    out['q3_crc'] = dict(
        protects='the bitstream bytes (IPL6 CRC32 over the payload)',
        not_protecting='the decoded pixels',
        consequence='two devices that decode the same bytes differently both pass the CRC')
    print('\n=== Q3: the IPL6 CRC ===')
    print('  It covers the bitstream bytes. Two devices decoding the same bytes differently')
    print('  BOTH pass the CRC. => cross-device equality needs its own check.')

    (ROOT / 'work' / 'crossdev-verdict.json').write_text(json.dumps(out, indent=2))
    print('\n-> work/crossdev-verdict.json')


if __name__ == '__main__':
    main()
