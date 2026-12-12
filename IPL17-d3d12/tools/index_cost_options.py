"""How to make the transmitted index CHEAP.

The naive side stream (one index per pixel-channel pair, rANS-coded with a transmitted
histogram) costs 355.8% of the bitstream. That is too much.

But the index has structure we are not using:
  * the index counts how many of the 60 table entries are below the scale;
  * the scale comes from a CONTEXT NETWORK whose output is SMOOTH across channels and
    across pixels, so the index is smooth too;
  * the histogram measured on a real frame is very peaked (6.02 bit/symbol is nearly
    log2 of the entropy, but the symbols are highly repetitive: 491 520 symbols with only
    a handful of distinct values).

Two much cheaper representations are possible, and both are FORMAT changes:

  A. TRANSMIT THE SCALE FIELD, NOT THE INDEX. The scale field is a float per
     (pixel, channel) -- but it is what the context network produced, so transmitting it
     costs as much as the network's own output. Not viable.

  B. TRANSMIT A PER-PIXEL BASE INDEX + A PER-CHANNEL DELTA. The index is
     (roughly) base(pixel) + delta(channel). If the per-channel delta is small and
     repetitive, the side stream collapses.

  C. MAKE THE DECODER'S SCALE QUANTISED TO THE TABLE. This is the elegant one:
     the encoder SNAPS each scale to the table (so the scale takes only 60 distinct
     values), and then the index is a function of a QUANTISED value. The decoder still
     has to compute the scale in float, so the snap point is still float-sensitive --
     UNLESS the transmitted data is the quantised scale itself.

  D. THE REAL FIX: MAKE THE CONTEXT NETWORK DETERMINISTIC IN THE PART THAT MATTERS.
     The index depends on the scales, which come from the context network. If the
     context network's OUTPUT is quantised to a coarse grid BEFORE the comparison
     (e.g. round the scale to 12 significant bits), then the comparison against the
     table becomes robust: two devices whose floats differ by 1.53e-5 will agree after
     rounding to 12 bits (the relative spacing of 12-bit significands is ~2.4e-4, which
     is 16x LARGER than the measured error... no wait, that is the wrong direction).

This module measures the options instead of guessing: for a real frame it reports
  * the entropy of the index field,
  * the cost of (B) per-pixel base + per-channel delta,
  * the cost of (D) with different quantisation levels,
so the format change can be chosen from data.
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


def entropy_bits(symbols: np.ndarray) -> float:
    """Empirical 0-th order entropy of a symbol array, in bits/symbol."""
    if symbols.size == 0:
        return 0.0
    _, counts = np.unique(symbols, return_counts=True)
    p = counts / symbols.size
    return float(-(p * np.log2(p)).sum())


def rANS_cost(symbols: np.ndarray) -> int:
    """Actual bytes the project's rANS coder produces for a symbol array (1 row CDF)."""
    from src.entropy_models import ubransEncoder
    hist = np.bincount(symbols.astype(np.int64), minlength=64)[:64]
    h = np.maximum(hist.astype(np.int64), 1)
    for i in range(1, len(h)):
        if h[i] <= h[i - 1]:
            h[i] = h[i - 1] + 1
    tot = int(h.sum())
    c = np.cumsum(h)
    c = (c * (1 << 16)) // tot
    for i in range(1, len(c)):
        if c[i] <= c[i - 1]:
            c[i] = c[i - 1] + 1
    c[-1] = 1 << 16
    cdf = c.astype(np.int32)
    enc = ubransEncoder()
    enc.encode_with_indexes(symbols.astype(np.int32), np.zeros(symbols.size, dtype=np.int32),
                            cdf.reshape(1, -1), np.array([cdf.size + 1], dtype=np.int32),
                            np.array([0], dtype=np.int32))
    return len(enc.flush())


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
    allidx = np.concatenate([(t.detach().cpu().to(torch.int32)[0] if t.dim() == 4
                              else t.detach().cpu().to(torch.int32)).reshape(-1).numpy()
                             for t in idxs])
    n = allidx.size
    print(f'index symbols: {n:,}')
    print(f'0-order entropy: {entropy_bits(allidx):.3f} bit/symbol '
          f'-> {entropy_bits(allidx)*n/8:,.0f} B if ideally coded')
    print(f'rANS with transmitted histogram: {rANS_cost(allidx):,} B '
          f'({rANS_cost(allidx)*8/n:.3f} bit/symbol)')

    # ---- (B) per-pixel base + per-channel delta ----
    # The index tensor is (B, C, H, W) -> per pixel we have C values; the base is the
    # value at channel 0 and the deltas are the differences along the channel axis.
    tot_delta = 0
    tot_base = 0
    for t in idxs:
        a = (t.detach().cpu().to(torch.int32)[0] if t.dim() == 4
             else t.detach().cpu().to(torch.int32)).numpy()
        # a is (C, H, W)
        base = a[0:1]
        delta = np.diff(a, axis=0)
        tot_base += base.size
        tot_delta += delta.size
    print(f'\nper-pixel base values: {tot_base:,}   per-channel deltas: {tot_delta:,}')

    # delta entropy across the whole array
    deltas = []
    for t in idxs:
        a = (t.detach().cpu().to(torch.int32)[0] if t.dim() == 4
             else t.detach().cpu().to(torch.int32)).numpy()
        deltas.append(np.diff(a, axis=0).reshape(-1))
    alld = np.concatenate(deltas)
    print(f'delta entropy: {entropy_bits(alld):.3f} bit/symbol -> '
          f'{entropy_bits(alld)*alld.size/8:,.0f} B')

    # ---- (D) quantise the scale before the comparison ----
    print('\n--- (D) quantise the scale before comparing with the table ---')
    print(f'{"bits":>6}{"index flips @1.53e-5":>24}{"side cost if snapped":>24}')
    for bits in (24, 20, 16, 14, 12, 10, 8):
        def snap(s, b=bits):
            # round to b significant bits of the float32 mantissa
            e = np.floor(np.log2(np.abs(s.double().cpu().numpy()) + 1e-300))
            step = np.power(2.0, e - (b - 1))
            return (np.round(s.double().cpu().numpy() / step) * step).astype(np.float32)
        flips = 0
        total = 0
        for s in scales:
            s2 = torch.from_numpy(snap(s))
            i0 = net.build_indexes_conditional(s)
            i1 = net.build_indexes_conditional(s2)
            flips += int((i0 != i1).sum())
            total += i0.numel()
        # if the scale is snapped to b bits, the index is a function of the snapped value;
        # two devices agree iff their snapped values agree.
        # measure that directly: snap both the original and a perturbed copy
        agree_flips = 0
        for s in scales:
            pert = (s.double() * (1.0 + 1.53e-5)).float()
            sp = torch.from_numpy(snap(s))
            sq = torch.from_numpy(snap(pert))
            agree_flips += int((net.build_indexes_conditional(sp) !=
                                net.build_indexes_conditional(sq)).sum())
        print(f'{bits:>6}{flips:>10} (vs original){agree_flips:>14} (snapped vs snapped)')

    (ROOT / 'work' / 'index-cost-options.json').write_text(json.dumps(dict(
        symbols=int(n), entropy_bps=entropy_bits(allidx),
        rans_bytes=rANS_cost(allidx),
        base_values=int(tot_base), channel_deltas=int(tot_delta),
        delta_entropy_bps=entropy_bits(alld)), indent=2))
    print('\n-> work/index-cost-options.json')


if __name__ == '__main__':
    main()
