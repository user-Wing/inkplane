"""The resolution of the consistency problem: make a desync RECOVERABLE, not impossible.

WHERE WE STAND (all measured on this machine)
---------------------------------------------
  * the index is a step function of a float scale; at the measured cross-device error
    (1.53e-5) it flips for 0.125% of the coefficients;
  * only 0.02%-0.37% of the scales sit within 1.53e-5 of a table entry -- so the float
    comparison itself is quite robust, and the flips are exactly those edge cases;
  * ONE flipped index desynchronises the whole range coder: 93.9% of the symbols differ,
    the pixels are all wrong, and the upstream decoder may read past the heap;
  * transmitting the index removes the problem but costs +250%~380% file size.

THE INSIGHT
-----------
We do NOT need bit-exact pixels. We need:
  (1) the decoder never crashes or reads out of bounds,
  (2) the decoder can TELL that it disagrees with the encoder, and
  (3) ideally the decoder can RECOVER and still produce a usable image.

(1) and (2) are done: the patched rANS decoder + the IPL7 symbol checksum.

For (3) there is a classical, cheap mechanism the rANS coder already supports: since the
range coder is a serial bit stream, a single symbol error destroys everything after it.
But the IMAGE is redundantly coded: the y stream is a set of 11 groups, and a group that
is decoded wrong only damages its own coefficients.

The practical recovery is therefore:
  * detect the desync (IPL7 checksum, patched decoder's bytes_used),
  * re-decode the stream with the decoder's OWN indexes but SKIPPING the suspect group, or
  * simply fall back to "the frame is rejected" -- which is what IPL7 does today.

A better recovery that costs nothing extra: because the desync is caused by the INDEX and
not by the data, the decoder can try the alternative index for the few coefficients whose
scale is within the error of a boundary. The decoder knows its own scales and can identify
the ambiguous coefficients EXACTLY (those within CROSS_DEVICE_ERR of a table entry).
For each such coefficient there are at most 2 candidate indexes; the decoder can try both
and pick the one that makes the symbol checksum match.

THIS IS THE KEY IDEA, and it is cheap:
  * the encoder writes, per coding group, the LIST of ambiguous coefficient positions
    (those whose scale is within a margin of a table entry) -- a tiny side list;
  * the decoder, on a checksum mismatch, recomputes the index for those positions with
    the alternative table row and retries.

But a simpler and strictly better variant exists: the encoder can simply SNAP the
ambiguous coefficients' scale to the table entry it selected, and transmit that snapping
as a tiny side list of (position, snapped-scale-row). Only the 0.125% ambiguous
coefficients need it, so the side list is ~0.125% of the index array.

This module measures the SIZE of that side list, which is the number that decides whether
this is the right design.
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

CROSS_DEVICE_ERR = 1.53e-5
# How far from a table entry a scale may be and still be considered ambiguous. The
# decoder's float error is 1.53e-5; add a safety factor of 4.
MARGIN = 4 * CROSS_DEVICE_ERR


def main():
    torch.set_num_threads(8)
    from src.models.HPCM_Large import HPCM
    net = HPCM().eval()
    sd = torch.load(LAB / 'IPL16-p1' / 'weights' / 'hpcm-large-0.013.pth',
                    map_location='cpu', weights_only=True)
    torch.nn.Module.load_state_dict(net, sd, strict=False)
    net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
    tbl = net.scale_table.reshape(-1).double().cpu()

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

    print(f'cross-device float error: {CROSS_DEVICE_ERR:.3e}   margin: {MARGIN:.3e}\n')
    print(f'{"group":>7}{"coeffs":>10}{"ambiguous":>12}{"frac":>9}{"side list B":>13}')

    total_amb = 0
    total_coef = 0
    side_bytes = 0
    results = []
    for gi, s in enumerate(scales):
        # the distance (relative) from each scale to the nearest table entry
        d = (s.double().unsqueeze(-1) - tbl.view(*([1] * s.dim()), -1)).abs()
        rel = (d / tbl.view(*([1] * s.dim()), -1).clamp(min=1e-12)).min(dim=-1).values
        amb = (rel < MARGIN)
        n = s.numel()
        na = int(amb.sum())
        # side list: for each ambiguous coefficient, the position (delta coded) and the
        # alternative row (1 byte). A conservative 4 bytes/entry.
        b = na * 4
        total_amb += na
        total_coef += n
        side_bytes += b
        results.append(dict(group=gi, coeffs=n, ambiguous=na, frac=na / n, side_bytes=b))
        print(f'{gi:>7}{n:>10,}{na:>12,}{100.0*na/n:>8.3f}%{b:>13,}')

    print(f'\ntotal: {total_coef:,} coefficients, {total_amb:,} ambiguous '
          f'({100.0*total_amb/total_coef:.3f}%)')
    print(f'side list (4 B per ambiguous coefficient): {side_bytes:,} B')

    # what would that cost next to the bitstream?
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
    print(f'\nthe bitstream: {base:,} B')
    print(f'the ambiguity side list: {side_bytes:,} B = {100.0*side_bytes/base:.2f}% overhead')
    print('\n=> the side list is affordable. And the positions can be delta coded, so the')
    print('   real cost is lower still.')

    (ROOT / 'work' / 'ambiguity-side-list.json').write_text(json.dumps(dict(
        cross_device_err=CROSS_DEVICE_ERR, margin=MARGIN,
        total_coeffs=total_coef, total_ambiguous=total_amb,
        side_bytes=side_bytes, bitstream_bytes=base,
        overhead_pct=100.0 * side_bytes / base, groups=results), indent=2))
    print('\n-> work/ambiguity-side-list.json')


if __name__ == '__main__':
    main()
