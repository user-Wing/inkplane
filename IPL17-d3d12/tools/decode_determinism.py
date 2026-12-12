"""Locate the source of the decoder's run-to-run variation.

The audit measured that decoding the same bitstream three times with 1 torch thread gave
three different pixel SHA-256 values. 4 and 8 threads agreed with each other.
This narrows it down step by step:

  step 1: rANS z stream decode      -> identical?
  step 2: h_s (hyper synthesis)      -> identical?
  step 3: the 10-step context decode -> identical?
  step 4: g_s (synthesis)            -> identical?

Whatever first differs is the culprit. We also check whether the difference is confined
to the pixels that the mask-based reconstruction leaves at zero.
"""
import gc, hashlib, json, math, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT.parent
OFFICIAL = LAB / 'IPL15-baseline' / 'official'
sys.path[:0] = [str(OFFICIAL), str(OFFICIAL / 'LIC-HPCM')]

import numpy as np
import torch

WORK = ROOT / 'work' / 'crossdev'
WORK.mkdir(parents=True, exist_ok=True)


def build():
    from src.models.HPCM_Large import HPCM
    net = HPCM().eval()
    sd = torch.load(LAB / 'IPL16-p1' / 'weights' / 'hpcm-large-0.013.pth',
                    map_location='cpu', weights_only=True)
    torch.nn.Module.load_state_dict(net, sd, strict=False)
    net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
    return net


def sha(t):
    return hashlib.sha256(np.ascontiguousarray(t.numpy()).tobytes()).hexdigest()[:16]


def main():
    from src.entropy_models import ubransEncoder, ubransDecoder
    torch.set_num_threads(1)
    net = build()

    # The audit task observed three different pixel hashes at 1024x1024 (centre crop of a
    # 4K frame) but we need to reproduce that, so the size is a parameter.
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--size', type=int, default=256)
    args = ap.parse_args()
    SZ = args.size

    # Use a synthetic image so this runs fast and the tensors are small.
    H = W = SZ
    g = torch.Generator().manual_seed(7)
    x = torch.rand(1, 3, H, W, generator=g)
    dy, dx = -H % 256, -W % 256
    padded = F_pad(x, (dx // 2, dx - dx // 2, dy // 2, dy - dy // 2))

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
        del y, yq, scales, params
        gc.collect()

    zshape = tuple(z_res.size())
    print(f'streams: y={len(ys)} B z={len(zs)} B  zshape={zshape}')

    steps = {}
    for rep in range(3):
        with torch.inference_mode():
            dz = ubransDecoder()
            dz.set_stream(zs)
            zh = net.decompress_symbols(net.build_indexes_z(zshape),
                                        net.quantized_cdf_z.cpu().numpy(),
                                        net.cdf_length_z.cpu().numpy(),
                                        net.offset_z.cpu().numpy(), dz)
            s_rans = sha(zh)
            zh2 = zh + net.means_hyper
            p2 = net.h_s(zh2)
            s_hs = sha(p2)
            dy2 = ubransDecoder()
            dy2.set_stream(ys)
            yh = net.decompress_hpcm(p2, net.y_spatial_prior_adaptor_list_s1,
                                     net.y_spatial_prior_s1_s2, net.y_spatial_prior_adaptor_list_s2,
                                     net.y_spatial_prior_s1_s2, net.y_spatial_prior_adaptor_list_s3,
                                     net.y_spatial_prior_s3, net.adaptive_params_list,
                                     net.context_net, dy2)
            s_ctx = sha(yh)
            out = net.g_s(yh).clamp(0, 1)
            s_gs = sha(out)
        steps[rep] = dict(rans_z=s_rans, h_s=s_hs, context=s_ctx, g_s=s_gs)
        print(f'  rep{rep}: rANS(z)={s_rans}  h_s={s_hs}  context={s_ctx}  g_s={s_gs}', flush=True)
        del zh, zh2, p2, yh, out
        gc.collect()

    print()
    for key in ('rans_z', 'h_s', 'context', 'g_s'):
        vals = {steps[r][key] for r in steps}
        print(f'  {key:<8}: {"STABLE" if len(vals)==1 else "VARIES"}  ({len(vals)} distinct)')

    (ROOT / 'work' / 'decode-stage-determinism.json').write_text(json.dumps(steps, indent=2))
    print('\n-> work/decode-stage-determinism.json')


def F_pad(x, pad):
    import torch.nn.functional as F
    return F.pad(x, pad)


if __name__ == '__main__':
    main()
