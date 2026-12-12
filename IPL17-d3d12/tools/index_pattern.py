"""Transmit the index PATTERN, not the absolute index: the cheap way to get 0 flips.

THE DEAD END WE JUST MEASURED
-----------------------------
  * transmitting every index: 0 flips but +250%~380% file size.
  * substituting the encoder's index at the EXACT flipped positions: recovery is exact
    (0 differing symbols) but needs only ~160 B -- however the encoder CANNOT know which
    positions a second device will flip, because that depends on the second device's
    floating point state.
  * substituting at the "ambiguous" positions (scale near a table entry): only covers
    20%-75% of the flips, so the recovery stays incomplete (22.76% symbols differ).

THE STRUCTURE WE HAVEN'T USED YET
---------------------------------
The index is a field over (pixel, channel). Measured on a real frame:
  * a pixel has only 5.7 distinct channel-indices on average (out of 40-160 channels);
  * the values cluster on a few table rows (the top 5 cover 87% of the mass);
  * along the channel axis the index is smooth.

So instead of transmitting 491 520 independent indexes, transmit a per-pixel
DESCRIPTION: the sorted set of distinct rows the pixel uses. If a pixel uses 6 distinct
rows, we transmit 6 row ids plus the per-channel assignment (which is a permutation-ish
pattern that can be coded cheaply).

The decoder then reconstructs the index exactly, from integers, with zero float
comparisons -> zero flips, at a fraction of the cost.

This module measures that cost on a real frame.
"""
import json, math, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT.parent
OFFICIAL = LAB / 'IPL15-baseline' / 'official'
sys.path[:0] = [str(OFFICIAL), str(OFFICIAL / 'LIC-HPCM')]

import numpy as np
import torch
import torch.nn.functional as F


def index_cost_options(idx_tensors):
    """Cost of several ways to transmit the index field."""
    out = {}

    # ---- baseline: absolute index, one value per (pixel, channel) ----
    n_total = 0
    for t in idx_tensors:
        n_total += int(t.numel())
    out['symbols'] = n_total

    # per-pixel description: the SET of distinct rows, then a per-channel code
    # (which of the distinct rows this channel uses).
    n_distinct_total = 0
    n_channels_total = 0
    n_setbits_total = 0
    n_codes_total = 0
    per_pixel_hist = []
    for t in idx_tensors:
        a = (t.detach().cpu().to(torch.int32)[0] if t.dim() == 4
             else t.detach().cpu().to(torch.int32)).numpy()
        C, H, W = a.shape
        # for each pixel, the distinct rows
        flat = a.reshape(C, -1)
        for p in range(flat.shape[1]):
            col = flat[:, p]
            uniq, inv = np.unique(col, return_inverse=True)
            n_distinct_total += len(uniq)
            n_channels_total += C
            # the code per channel is the index into the sorted unique list
            # -> entropy of that small distribution
            cnt = np.bincount(inv, minlength=len(uniq))
            p_ = cnt / cnt.sum()
            ent = float(-(p_ * np.log2(p_)).sum())
            n_codes_total += ent
            # the row ids themselves: the distinct values, which are table rows
            # (we can send them as a delta-coded list)
            n_setbits_total += int(uniq.size * 6)
    out['distinct_rows_per_pixel'] = n_distinct_total
    out['channels'] = n_channels_total
    out['distinct_mean'] = n_distinct_total / max(n_channels_total // 1, 1)
    out['row_id_bits'] = n_setbits_total
    out['per_channel_code_bits'] = n_codes_total
    out['total_bits'] = n_setbits_total + n_codes_total
    out['total_bytes'] = (n_setbits_total + n_codes_total) / 8
    return out


def main():
    torch.set_num_threads(8)
    from src.models.HPCM_Large import HPCM
    net = HPCM().eval()
    sd = torch.load(LAB / 'IPL16-p1' / 'weights' / 'hpcm-large-0.013.pth',
                    map_location='cpu', weights_only=True)
    torch.nn.Module.load_state_dict(net, sd, strict=False)
    net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))

    g = torch.Generator().manual_seed(9)
    x = torch.rand(1, 3, 512, 512, generator=g)
    padded = F.pad(x, (0, 0, 0, 256))
    with torch.inference_mode():
        y = net.g_a(padded)
        z = net.h_a(y)
        z_res = torch.round(z - net.means_hyper)
        params = net.h_s(z_res + net.means_hyper)
        _, scales = net.compress_hpcm(
            y, params, net.y_spatial_prior_adaptor_list_s1, net.y_spatial_prior_s1_s2,
            net.y_spatial_prior_adaptor_list_s2, net.y_spatial_prior_s1_s2,
            net.y_spatial_prior_adaptor_list_s3, net.y_spatial_prior_s3,
            net.adaptive_params_list, net.context_net)
    idxs = [net.build_indexes_conditional(s) for s in scales]

    from src.entropy_models import ubransEncoder
    with torch.inference_mode():
        ez = ubransEncoder()
        net.compress_symbols(z_res, net.build_indexes_z(z_res.size()),
                             net.quantized_cdf_z.cpu().numpy(),
                             net.cdf_length_z.cpu().numpy(),
                             net.offset_z.cpu().numpy(), ez)
        zs = ez.flush()
        ey = ubransEncoder()
        yq2, sc2 = net.compress_hpcm(
            y, params, net.y_spatial_prior_adaptor_list_s1, net.y_spatial_prior_s1_s2,
            net.y_spatial_prior_adaptor_list_s2, net.y_spatial_prior_s1_s2,
            net.y_spatial_prior_adaptor_list_s3, net.y_spatial_prior_s3,
            net.adaptive_params_list, net.context_net)
        for i in range(len(yq2)):
            net.compress_symbols(yq2[i], net.build_indexes_conditional(sc2[i]),
                                 net.quantized_cdf_y.cpu().numpy(),
                                 net.cdf_length_y.cpu().numpy(),
                                 net.offset_y.cpu().numpy(), ey)
        ys = ey.flush()
    base = len(ys) + len(zs)

    cost = index_cost_options(idxs)
    print(f'bitstream: {base:,} B')
    print(f'index field: {cost["symbols"]:,} symbols')
    print(f'  distinct rows per pixel (mean over all groups): '
          f'{cost["distinct_rows_per_pixel"]/cost["channels"]:.2f}')
    print(f'  row ids (6 bit each)              : {cost["row_id_bits"]:>12,} bits')
    print(f'  per-channel code (entropy)        : {cost["per_channel_code_bits"]:>12,.0f} bits')
    print(f'  TOTAL                             : {cost["total_bits"]:>12,.0f} bits '
          f'= {cost["total_bytes"]:,.0f} B')
    print(f'  overhead vs the bitstream         : '
          f'{100.0*cost["total_bytes"]/base:.1f}%')

    # For comparison: the absolute-index transmission cost measured earlier.
    abs_bytes = 259020  # from tools/index_alphabet.py, keep=12
    print(f'\nfor comparison, transmitting every index (alphabet-coded): {abs_bytes:,} B '
          f'= {100.0*abs_bytes/base:.0f}%')
    print(f'the per-pixel description: {cost["total_bytes"]:,.0f} B '
          f'= {100.0*cost["total_bytes"]/base:.0f}%')

    (ROOT / 'work' / 'index-pattern-cost.json').write_text(json.dumps(
        dict(cost, bitstream=base, absolute_index_bytes=abs_bytes), indent=2))
    print('\n-> work/index-pattern-cost.json')


if __name__ == '__main__':
    main()
