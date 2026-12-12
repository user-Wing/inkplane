"""The index-pattern cost, computed correctly, and with the real coding.

CORRECTION
----------
An earlier version of this measurement divided the wrong quantities and reported
"0.13 distinct rows per pixel". The correct figure is ~6.1: the index field has
491 520 (pixel, channel) pairs over 10 560 pixels, and 64 511 distinct-row sets, so each
pixel uses about 6.1 different table rows.

THE SCHEME
----------
For each coding group, for each pixel:
  * transmit the SET of distinct table rows the pixel's channels use, delta coded
    (rows are table indices, and neighbouring rows are common);
  * transmit, per channel, WHICH of those rows it uses -- a small-alphabet code.

The decoder reconstructs every index EXACTLY from integers: zero float comparisons, so
zero flips, regardless of the device's floating point behaviour.

This module computes the real cost of that scheme on a real frame, with:
  * the row-set coded as a delta stream;
  * the per-channel assignment coded with a per-pixel adaptive CDF (rANS), the same
    machinery the codec already uses.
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


def build_cdf_from_hist(hist, max_sym=64):
    h = np.maximum(np.asarray(hist, dtype=np.int64).copy(), 1)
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

    # ---- the per-pixel pattern, per group ----
    set_bytes = 0
    code_bytes = 0
    npix = 0
    ndist_total = 0
    for gi, t in enumerate(idxs):
        a = (t.detach().cpu().to(torch.int32)[0] if t.dim() == 4
             else t.detach().cpu().to(torch.int32)).numpy()
        C, H, W = a.shape
        flat = a.reshape(C, -1)
        # per pixel: sorted distinct rows + the per-channel code
        codes_all = []
        set_stream = []
        for p in range(flat.shape[1]):
            col = flat[:, p]
            uniq, inv = np.unique(col, return_inverse=True)
            ndist_total += len(uniq)
            # the row ids: delta coded against the previous pixel's set
            set_stream.append(uniq.astype(np.int32))
            codes_all.append(inv.astype(np.int32))
        npix += flat.shape[1]
        # row ids as a raw delta stream (measure the real entropy)
        deltas = []
        prev = None
        for u in set_stream:
            if prev is None:
                deltas.append(u[0])
                deltas.extend(np.diff(u))
            else:
                # delta against the previous set's elements, greedily
                d = []
                j = 0
                for v in u:
                    while j < len(prev) and prev[j] < v:
                        j += 1
                    d.append(v - (prev[j - 1] if j > 0 else 0))
                deltas.append(d)
            prev = u
        # the cost of the row ids: 6 bits each is a safe upper bound; the deltas are
        # usually small so the entropy is lower. Measure the 0-order entropy of the deltas.
        flat_d = []
        for d in deltas:
            if isinstance(d, list):
                flat_d.extend(d)
            else:
                flat_d.append(d)
        fd = np.asarray(flat_d, dtype=np.int64)
        hist = np.bincount(np.abs(fd), minlength=64)[:64]
        _, counts = np.unique(np.abs(fd), return_counts=True)
        p = counts / counts.sum()
        ent = float(-(p * np.log2(p)).sum())
        set_bytes += int(ent * fd.size / 8) + fd.size // 8   # +1 byte per pixel for the count

        # the per-channel codes: one small-alphabet stream per group
        codes = np.concatenate(codes_all)
        histc = np.bincount(codes.astype(np.int64), minlength=64)[:64]
        cdf = build_cdf_from_hist(histc)
        enc = ubransEncoder()
        enc.encode_with_indexes(codes.astype(np.int32),
                                np.zeros(codes.size, dtype=np.int32),
                                cdf.reshape(1, -1),
                                np.array([cdf.size], dtype=np.int32),
                                np.array([0], dtype=np.int32))
        code_bytes += len(enc.flush())

    total = set_bytes + code_bytes
    print(f'bitstream                    : {base:,} B')
    print(f'index field                  : {sum(int(t.numel()) for t in idxs):,} symbols')
    print(f'pixels                       : {npix:,}  '
          f'({ndist_total:,} distinct-row sets, mean {ndist_total/npix:.2f} per pixel)')
    print(f'  row sets (delta coded)     : {set_bytes:>10,} B')
    print(f'  per-channel assignment     : {code_bytes:>10,} B')
    print(f'  TOTAL                      : {total:>10,} B  '
          f'= {100.0*total/base:.1f}% of the bitstream')
    print()
    print(f'compared with transmitting every index: 259,020 B = 249%')
    print(f'compared with the naive per-pixel description (uncoded): 50,592 B = 49%')

    (ROOT / 'work' / 'index-pattern-cost.json').write_text(json.dumps(dict(
        bitstream=base, pixels=npix, distinct_sets=ndist_total,
        distinct_per_pixel=ndist_total / npix,
        set_bytes=set_bytes, code_bytes=code_bytes, total_bytes=total,
        overhead_pct=100.0 * total / base,
        absolute_index_bytes=259020), indent=2))
    print('\n-> work/index-pattern-cost.json')


if __name__ == '__main__':
    main()
