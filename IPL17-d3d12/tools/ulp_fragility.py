"""Q2: how fragile is the decode to a 1-ULP difference between devices?

The decode is bit-stable for 2, 4 and 8 torch threads on this machine but differs at 1
thread, which shows the forward pass is sensitive to the floating point summation order.
A different CPU, a different MKL build, or a GPU will produce different sums. This
measures what that costs:

  * how many quantised symbols flip when the latent is perturbed by 1 ULP
  * how many conditional-CDF indices flip (a different index means a different symbol
    for that coefficient, i.e. a much larger error than a 1-ULP shift)
  * the pixel-domain error of a single symbol flip
"""
import gc, json, math, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT.parent
OFFICIAL = LAB / 'IPL15-baseline' / 'official'
sys.path[:0] = [str(OFFICIAL), str(OFFICIAL / 'LIC-HPCM')]

import numpy as np
import torch
import torch.nn.functional as F

W = H = 512


def build():
    from src.models.HPCM_Large import HPCM
    net = HPCM().eval()
    sd = torch.load(LAB / 'IPL16-p1' / 'weights' / 'hpcm-large-0.013.pth',
                    map_location='cpu', weights_only=True)
    torch.nn.Module.load_state_dict(net, sd, strict=False)
    net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
    return net


def main():
    from src.entropy_models import ubransEncoder, ubransDecoder
    torch.set_num_threads(8)
    net = build()
    g = torch.Generator().manual_seed(11)
    x = torch.rand(1, 3, H, W, generator=g)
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
        lat = net.decompress_hpcm(p2, net.y_spatial_prior_adaptor_list_s1,
                                  net.y_spatial_prior_s1_s2, net.y_spatial_prior_adaptor_list_s2,
                                  net.y_spatial_prior_s1_s2, net.y_spatial_prior_adaptor_list_s3,
                                  net.y_spatial_prior_s3, net.adaptive_params_list,
                                  net.context_net, dy2)
        del p2, zh, dy2
        gc.collect()

    out = {}
    total = lat.numel()
    print(f'latent elements: {total}')

    print('\n=== quantised symbol flips vs relative perturbation ===')
    for rel in (1e-7, 1e-6, 1e-5, 1e-4):
        pert = (lat.double() * (1.0 + rel)).float()
        flips = int((torch.round(pert) != torch.round(lat)).sum())
        out[f'flip_rel_{rel:g}'] = flips
        print(f'  x(1+{rel:g}): {flips} flips ({100.0*flips/total:.6f}%)')

    print('\n=== how close are the latent values to a quantisation boundary? ===')
    frac = lat.double().abs() % 1.0
    dist = torch.minimum(frac, 1.0 - frac)
    for thr in (1e-7, 1e-6, 1e-5, 1e-4):
        n = int((dist < thr).sum())
        out[f'near_half_{thr:g}'] = n
        print(f'  within {thr:g} of .5: {n} values ({100.0*n/total:.6f}%)')

    print('\n=== conditional-CDF index flips when the scale moves by 1 ULP ===')
    # build_indexes_conditional: index = #{scale_table entries below the pixel scale}
    table = net.scale_table[:-1].to(torch.device('cpu')).view(1, 1, 1, 1, -1)
    scales_ref = torch.rand(1, 320, lat.shape[2], lat.shape[3]) * 4.0
    for direction, eps in (('up', np.spacing(np.float32(1.0))), ('down', -np.spacing(np.float32(1.0)))):
        pert = (scales_ref.double() + eps).float()
        i0 = (scales_ref.unsqueeze(-1) > table).sum(-1)
        i1 = (pert.unsqueeze(-1) > table).sum(-1)
        changed = int((i0 != i1).sum())
        out[f'index_flips_{direction}_1ulp'] = changed
        print(f'  scale {direction} 1 ULP: {changed} of {i0.numel()} indices change '
              f'({100.0*changed/i0.numel():.6f}%)')

    print('\n=== pixel cost of ONE flipped latent symbol ===')
    lat2 = lat.detach().clone()
    flat = lat2.flatten()
    mid = flat.numel() // 2
    orig = float(flat[mid])
    flat[mid] = orig + 1.0
    with torch.inference_mode():
        a = net.g_s(lat2.reshape(lat2.shape)).clamp(0, 1)
    flat[mid] = orig
    with torch.inference_mode():
        b = net.g_s(lat2.reshape(lat2.shape)).clamp(0, 1)
    d = (a - b).abs()
    affected = int((d.flatten() > 1e-7).sum())
    print(f'  flipping one latent element by +1: {affected} of {d.numel()} output values change, '
          f'max {float(d.max()):.4f}')
    out['single_flip'] = dict(affected=affected, total=int(d.numel()), max_diff=float(d.max()))

    (ROOT / 'work' / 'ulp-fragility.json').write_text(json.dumps(out, indent=2))
    print('\n-> work/ulp-fragility.json')


if __name__ == '__main__':
    main()
