"""Measure the RECOVERY ceiling of the ambiguity-side-list approach, exactly.

The previous run showed the recovery reduced the symbol mismatch from 44.25% to 22.76% but
did not reach zero. The reason is that the side list was defined with a MARGIN of 4x the
cross-device error, while the actual flips were only 40.

Two questions:
  1. If the side list is EXACTLY the set of positions where the two devices disagree
     (which is the best a side list can do), does the recovery reach zero?
  2. Can the decoder DERIVE that set on its own, without being told?

For (1) we substitute the encoder's index at exactly the flipped positions and rescan.
For (2) we check whether the flipped positions are a SUBSET of the "ambiguous" set
(scales within the error margin of a table entry). If they are, the decoder can find them
by itself and the side list only needs to carry the encoder's ROW for those positions.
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

CROSS_DEVICE_ERR = 1.53e-5


def rel_distance_to_table(scale: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """Relative distance from each scale to the nearest table entry."""
    tbl = table.reshape(-1).double().cpu()
    d = (scale.double().unsqueeze(-1) - tbl.view(*([1] * scale.dim()), -1)).abs()
    return (d / tbl.view(*([1] * scale.dim()), -1).clamp(min=1e-12)).min(dim=-1).values


def main():
    torch.set_num_threads(8)
    from src.models.HPCM_Large import HPCM
    net = HPCM().eval()
    sd = torch.load(LAB / 'IPL16-p1' / 'weights' / 'hpcm-large-0.013.pth',
                    map_location='cpu', weights_only=True)
    torch.nn.Module.load_state_dict(net, sd, strict=False)
    net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
    table = net.scale_table

    g = torch.Generator().manual_seed(9)
    x = torch.rand(1, 3, 512, 512, generator=g)
    padded = F.pad(x, (0, 0, 0, 256))

    from src.entropy_models import ubransEncoder, ubransDecoder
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
        enc_idx_t = [net.build_indexes_conditional(s) for s in scales]
        enc_syms = [np.asarray(q).reshape(-1) for q in yq]
        ez = ubransEncoder()
        net.compress_symbols(z_res, net.build_indexes_z(z_res.size()),
                             net.quantized_cdf_z.cpu().numpy(),
                             net.cdf_length_z.cpu().numpy(),
                             net.offset_z.cpu().numpy(), ez)
        zs = ez.flush()
        ey = ubransEncoder()
        for i in range(len(yq)):
            net.compress_symbols(yq[i], enc_idx_t[i],
                                 net.quantized_cdf_y.cpu().numpy(),
                                 net.cdf_length_y.cpu().numpy(),
                                 net.offset_y.cpu().numpy(), ey)
        ys = ey.flush()
    tot_coef = sum(int(s.numel()) for s in scales)
    print(f'encode: {len(yq)} groups, {tot_coef:,} coefficients, y={len(ys)} B')

    # ---- second device ----
    torch.set_num_threads(1)
    net2 = HPCM().eval()
    torch.nn.Module.load_state_dict(net2, sd, strict=False)
    net2.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
    gc.collect()
    with torch.inference_mode():
        y2 = net2.g_a(padded)
        z2 = net2.h_a(y2)
        z_res2 = torch.round(z2 - net2.means_hyper)
        params2 = net2.h_s(z_res2 + net2.means_hyper)
        _, scales2 = net2.compress_hpcm(
            y2, params2, net2.y_spatial_prior_adaptor_list_s1, net2.y_spatial_prior_s1_s2,
            net2.y_spatial_prior_adaptor_list_s2, net2.y_spatial_prior_s1_s2,
            net2.y_spatial_prior_adaptor_list_s3, net2.y_spatial_prior_s3,
            net2.adaptive_params_list, net2.context_net)
    torch.set_num_threads(8)

    # the flipped positions, per group
    flips = []
    for i in range(len(scales)):
        a = net.build_indexes_conditional(scales[i]).reshape(-1)
        b = net2.build_indexes_conditional(scales2[i]).reshape(-1)
        flips.append((a != b).numpy())
    nflip = sum(int(f.sum()) for f in flips)
    print(f'index flips: {nflip:,} of {tot_coef:,} ({100.0*nflip/tot_coef:.4f}%)')

    # ---- Q2: are the flips a subset of the "ambiguous" set? ----
    print('\n=== Q2: can the decoder FIND the flipped positions by itself? ===')
    print(f'{"margin":>12}{"ambiguous":>12}{"flips covered":>16}{"coverage":>11}{"side B":>10}')
    covered_all = True
    for margin_mult in (1, 2, 4, 8, 16, 32, 64):
        margin = margin_mult * CROSS_DEVICE_ERR
        amb_total = 0
        covered = 0
        for i in range(len(scales)):
            rel = rel_distance_to_table(scales2[i], table).reshape(-1).numpy()
            amb = rel < margin
            amb_total += int(amb.sum())
            covered += int((amb & flips[i]).sum())
        cov = covered / max(nflip, 1)
        if cov < 1.0:
            covered_all = False
        print(f'{margin:>12.2e}{amb_total:>12,}{covered:>16,}{100.0*cov:>10.1f}%'
              f'{amb_total*4:>10,}')

    # ---- Q1: exact recovery using the flipped positions ----
    print('\n=== Q1: recovery with the EXACT flipped positions ===')

    def decode_with(index_arrays):
        with torch.inference_mode():
            dec = ubransDecoder()
            dec.set_stream(ys)
            got = []
            for i in range(len(yq)):
                s = net2.decompress_symbols(
                    index_arrays[i],
                    net2.quantized_cdf_y.cpu().numpy(),
                    net2.cdf_length_y.cpu().numpy(),
                    net2.offset_y.cpu().numpy(), dec)
                got.append(np.asarray(s).reshape(-1))
        return got

    # (a) the second device's own indexes -> desync
    idx2 = [net2.build_indexes_conditional(s) for s in scales2]
    got = decode_with(idx2)
    nd = sum(int((enc_syms[i] != got[i]).sum()) for i in range(len(yq)))
    print(f'  without recovery: {nd:,} symbols differ ({100.0*nd/tot_coef:.2f}%)')

    # (b) substitute the encoder's index at the flipped positions
    idx_fix = []
    for i in range(len(yq)):
        a = idx2[i].clone()
        sel = torch.from_numpy(flips[i]).reshape(a.shape)
        a[sel] = enc_idx_t[i][sel]
        idx_fix.append(a)
    got = decode_with(idx_fix)
    nd2 = sum(int((enc_syms[i] != got[i]).sum()) for i in range(len(yq)))
    print(f'  with the flipped positions corrected: {nd2:,} differ '
          f'({100.0*nd2/tot_coef:.4f}%)')
    print(f'  -> {"RECOVERY IS EXACT" if nd2 == 0 else "still not exact"}')

    # (c) substitute only at the ambiguous positions (what a side list of "ambiguous" buys)
    for margin_mult in (2, 4, 8, 16):
        margin = margin_mult * CROSS_DEVICE_ERR
        idx_amb = []
        amb_total = 0
        for i in range(len(scales)):
            rel = rel_distance_to_table(scales2[i], table).reshape(-1)
            amb = (rel < margin).reshape(idx2[i].shape)
            amb_total += int(amb.sum())
            a = idx2[i].clone()
            a[amb] = enc_idx_t[i][amb]
            idx_amb.append(a)
        got = decode_with(idx_amb)
        nda = sum(int((enc_syms[i] != got[i]).sum()) for i in range(len(yq)))
        print(f'  margin {margin:.2e}: {amb_total:,} ambiguous substituted -> '
              f'{nda:,} differ ({100.0*nda/tot_coef:.4f}%), side list {amb_total*4:,} B '
              f'= {100.0*amb_total*4/(len(ys)+len(zs)):.1f}%')

    (ROOT / 'work' / 'ambiguity-recovery.json').write_text(json.dumps(dict(
        coefficients=tot_coef, index_flips=nflip,
        symbols_differing_no_recovery=nd,
        symbols_differing_exact_recovery=nd2,
        exact_recovery=bool(nd2 == 0),
        bitstream=len(ys) + len(zs)), indent=2))
    print('\n-> work/ambiguity-recovery.json')


if __name__ == '__main__':
    main()
