"""The third way: make the CONTEXT NETWORK's contribution to the scale deterministic.

We ruled out two options with measurements (tools/index_cost_options.py):
  * snapping the scale to a coarse grid (D): at 12 bits the snapped-vs-snapped index still
    flips 143 times -- quantisation pushes scales ONTO table boundaries, making it worse;
  * transmitting the index: 356% size overhead.

The root cause is that the INDEX is a step function of a float. Any float difference can
cross a step. So we must remove the float from the decision.

THE IDEA
--------
The conditional index is derived from the scale, which comes from the context network:

    scales = context_net(y_hat_so_far, hyper_prior)     <- float
    index  = #{table entries < scales}                 <- step function of a float

If instead we make the CONTEXT NETWORK output a QUANTISED scale (a value on a coarse,
EXACT grid that both devices agree on), the index becomes a function of an INTEGER.

The measurement in (D) failed because it quantised the scale ARBITRARILY and then
compared against the table, so the quantised value could still sit at a boundary.
The correct formulation is:

  * the encoder computes the scale, then SNAPS it to the table row it selects
    (index i -> the representative scale of row i, e.g. the midpoint of the row);
  * the encoder TRANSMITS the index (an integer) -- or, equivalently, the encoder
    transmits a per-pixel base index and the decoder derives the rest;
  * the decoder uses the transmitted index.

That is option (C)/(B) again, and its cost is the problem.

A CHEAPER VARIANT: transmit the index only where it is NOT predictable
---------------------------------------------------------------------
The index field is highly redundant: 0-order entropy 2.80 bit/symbol, and the deltas along
the channel axis have 3.29 bit/symbol. The reason the rANS stream cost 6.0 bit/symbol is
that we coded the RAW index values with a single global CDF, ignoring the redundancy.

The right coder for this field is a CONTEXT MODEL over the index array itself:
  * symbol = index at (pixel, channel)
  * context = (index at (pixel, channel-1), index at (pixel-1, channel))
which is exactly the structure the entropy coder already uses elsewhere in this project
(the IPL10 'residual-atlas' work and IP8-core). With that, the cost should approach the
0-order entropy of 2.8 bit/symbol or better, i.e. ~172 KB instead of 370 KB.

This module measures the achievable cost with a simple order-1 context model over the
index array, to see whether the format change becomes affordable.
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


def build_cdf_from_hist(hist, min_count=1):
    h = np.maximum(np.asarray(hist, dtype=np.int64).copy(), min_count)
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
    return c.astype(np.int32)


def rans_cost(sym, idx, cdf):
    from src.entropy_models import ubransEncoder
    enc = ubransEncoder()
    enc.encode_with_indexes(sym.astype(np.int32), idx.astype(np.int32),
                            cdf.reshape(1, -1),
                            np.array([cdf.size + 1], dtype=np.int32),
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
    results = {}

    # ---- option 1: order-0 (global CDF) ----
    flat = []
    for t in idxs:
        a = (t.detach().cpu().to(torch.int32)[0] if t.dim() == 4
             else t.detach().cpu().to(torch.int32)).numpy()
        flat.append(a.reshape(-1))
    allsym = np.concatenate(flat)
    n = allsym.size
    hist = np.bincount(allsym.astype(np.int64), minlength=64)[:64]
    cdf0 = build_cdf_from_hist(hist)
    b0 = rans_cost(allsym, np.zeros(n, dtype=np.int32), cdf0)
    print(f'order-0 (one global CDF): {b0:,} B  ({b0*8/n:.3f} bit/sym)')
    results['order0_bytes'] = b0

    # ---- option 2: order-1 context over the index array ----
    # Context: (previous channel's index, previous row's index at the same channel).
    # We use ONE CDF per context CLASS, where the class is a coarse bucket of the
    # previous symbol; this is a standard "context mixing by bucketing" scheme.
    buckets = 8
    per_bucket_bytes = 0
    total_hist = np.zeros((buckets, 64), dtype=np.int64)
    ctx_all = []
    sym_all = []
    for t in idxs:
        a = (t.detach().cpu().to(torch.int32)[0] if t.dim() == 4
             else t.detach().cpu().to(torch.int32)).numpy()
        C, H, W = a.shape
        prev_ch = np.zeros_like(a)
        prev_ch[1:] = a[:-1]
        prev_row = np.zeros_like(a)
        prev_row[:, 1:, :] = a[:, :-1, :]
        ctx = (prev_ch.reshape(-1).astype(np.int64) * 2 +
               (prev_row.reshape(-1).astype(np.int64) & 1))
        ctx = np.minimum(ctx, buckets - 1)
        sym_all.append(a.reshape(-1))
        ctx_all.append(ctx)
    ctx_all = np.concatenate(ctx_all)
    sym_all = np.concatenate(sym_all)
    for b in range(buckets):
        m = ctx_all == b
        if not m.any():
            continue
        hb = np.bincount(sym_all[m].astype(np.int64), minlength=64)[:64]
        cb = build_cdf_from_hist(hb)
        per_bucket_bytes += rans_cost(sym_all[m], np.zeros(int(m.sum()), dtype=np.int32), cb)
    print(f'order-1 (8 buckets):        {per_bucket_bytes:,} B  '
          f'({per_bucket_bytes*8/n:.3f} bit/sym)')
    results['order1_bytes'] = per_bucket_bytes

    # ---- option 3: the index as a per-pixel base + per-channel DELTA ----
    # The decoder can reconstruct the index from a base plus a delta that is ALSO
    # transmitted -- but the delta is what costs. Measure its conditional entropy.
    d_syms = []
    for t in idxs:
        a = (t.detach().cpu().to(torch.int32)[0] if t.dim() == 4
             else t.detach().cpu().to(torch.int32)).numpy()
        d_syms.append(np.diff(a, axis=0).reshape(-1))
    alld = np.concatenate(d_syms)
    hd = np.bincount(np.abs(alld.astype(np.int64)), minlength=64)[:64]
    # zig-zag so negative deltas are small positive
    zz = ((alld.astype(np.int64) << 1) ^ (alld.astype(np.int64) >> 63))
    hz = np.bincount(zz, minlength=128)[:128]
    cdfd = build_cdf_from_hist(hz)
    bd = rans_cost(zz, np.zeros(alld.size, dtype=np.int32), cdfd)
    print(f'channel delta (zigzag):     {bd:,} B  ({bd*8/alld.size:.3f} bit/sym)')

    # ---- what the bitstream itself costs ----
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
    print(f'\nthe bitstream itself: {base:,} B')
    for name, b in (('order-0', b0), ('order-1 (8 ctx)', per_bucket_bytes),
                    ('channel delta', bd)):
        print(f'  index side with {name:<18}: {b:>9,} B  = {100.0*b/base:6.1f}% of the bitstream')
    results.update(bitstream_bytes=base, order1_bits_per_symbol=per_bucket_bytes * 8 / n,
                   delta_bytes=bd)
    (ROOT / 'work' / 'index-cost-options.json').write_text(json.dumps(results, indent=2))
    print('\n-> work/index-cost-options.json')


if __name__ == '__main__':
    main()

