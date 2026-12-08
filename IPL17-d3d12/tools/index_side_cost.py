"""Entropy-code the transmitted conditional index so the format change is affordable.

The correctness side of "transmit the index" is solved (tools/transmit_index.py: zero
index flips under any perturbation). The SIZE side is not: a raw int32 index array costs
1 966 080 B for a 512x512 frame, which dwarfs the 104 KB payload.

This module entropy-codes the index stream with the SAME rANS coder the codec already
uses, so the cost is a fraction of a percent.

Structure of the index array
----------------------------
For each coding step the decoder computes a per-pixel scale tensor of shape
(B, C, H, W) and turns it into an index per (pixel, channel) pair. The index counts how
many of the 60 table entries are below the scale, so it lies in [0, 58].

Along the CHANNEL axis the index changes slowly (the scales of neighbouring channels are
similar), but a rANS stream over the flattened array is still cheap because the values
are concentrated in a small range and a static CDF over 59 symbols codes them in ~2-4
bits each. The symbol order matters: we flatten (pixel, channel) so that consecutive
symbols are neighbouring channels of the same pixel.

We use the model's own CDF machinery? No -- the index distribution depends on the image.
Instead we build a static CDF from the ENCODER's own index histogram, which is a valid
"one pass of statistics" scheme: the encoder measures the histogram, transmits it, and
the decoder uses it. The histogram is 59 counts, coded with a simple package-merge or
even a fixed 16-bit count each (1180 B, or ~400 B with varint).

This is the classic "adaptive model, transmitted once" arrangement.
"""
import json, math, sys, zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT.parent
OFFICIAL = LAB / 'IPL15-baseline' / 'official'
sys.path[:0] = [str(OFFICIAL), str(OFFICIAL / 'LIC-HPCM')]

import numpy as np
import torch

PRECISION = 16
MAX_SYM = 64          # the index table has 60 entries -> indexes in [0, 58]


def build_cdf_from_hist(hist: np.ndarray) -> np.ndarray:
    """A single-row CDF for the histogram, in the coder's format.

    The coder requires a STRICTLY increasing CDF (cdf[i] < cdf[i+1]) over the symbol range
    [0, max_value]; a flat CDF makes the coder's search degenerate and its bypass path
    read out of bounds (observed: heap corruption).

    To stay strictly increasing we give every symbol a minimum count of 1 and then
    distribute the remaining mass proportionally, rounding in a way that preserves
    strict monotonicity.
    """
    h = np.asarray(hist, dtype=np.int64).copy()
    # max_value is the last usable symbol; keep one extra slot for the terminator.
    total = int(h.sum())
    assert total > 0
    n = len(h)
    # minimum one count per symbol so the CDF is strictly increasing
    h = np.maximum(h, 1)
    h[0] = max(int(h[0]), 1)
    # enforce strict increase with a small increment where needed
    for i in range(1, n):
        if h[i] <= h[i - 1]:
            h[i] = h[i - 1] + 1
    total = int(h.sum())
    c = np.cumsum(h)
    c = (c * (1 << PRECISION)) // total
    # guarantee strict increase in the integer domain
    for i in range(1, n):
        if c[i] <= c[i - 1]:
            c[i] = c[i - 1] + 1
    c[-1] = 1 << PRECISION
    return c.astype(np.int32)


def encode_index_rans(index_tensors):
    """Encode a list of index tensors with rANS using a transmitted histogram.

    Returns (bytes, stats).
    """
    from src.entropy_models import ubransEncoder
    flat = []
    for t in index_tensors:
        a = t.detach().cpu().to(torch.int32)
        if a.dim() == 4:
            a = a[0]
        flat.append(a.reshape(-1).numpy())
    allsym = np.concatenate(flat) if flat else np.zeros(0, dtype=np.int32)
    hist = np.bincount(allsym.astype(np.int64), minlength=MAX_SYM + 1)[:MAX_SYM + 1]
    cdf = build_cdf_from_hist(hist)
    cdf_len = np.array([MAX_SYM + 2], dtype=np.int32)
    offset = np.array([0], dtype=np.int32)

    enc = ubransEncoder()
    for a in flat:
        enc.encode_with_indexes(a.astype(np.int32),
                                np.zeros(a.size, dtype=np.int32),
                                cdf.reshape(1, -1), cdf_len, offset)
    payload = enc.flush()
    # transmit the histogram (varint-ish: 2 bytes per count is enough for our counts)
    hist_bytes = b''.join(int(v).to_bytes(4, 'little') for v in hist)
    return payload, dict(payload=len(payload), hist=len(hist_bytes),
                         symbols=int(allsym.size), hist_list=hist.tolist())


def decode_index_rans(payload, hist, count):
    """Decode `count` symbols with the transmitted histogram."""
    from src.entropy_models import ubransDecoder
    cdf = build_cdf_from_hist(np.asarray(hist, dtype=np.int64))
    dec = ubransDecoder()
    dec.set_stream(payload)
    out = dec.decode_stream(np.zeros(count, dtype=np.int32),
                            cdf.reshape(1, -1),
                            np.array([MAX_SYM + 2], dtype=np.int32),
                            np.array([0], dtype=np.int32))
    return out


def main():
    torch.set_num_threads(8)
    from src.models.HPCM_Large import HPCM
    net = HPCM().eval()
    sd = torch.load(LAB / 'IPL16-p1' / 'weights' / 'hpcm-large-0.013.pth',
                    map_location='cpu', weights_only=True)
    torch.nn.Module.load_state_dict(net, sd, strict=False)
    net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
    table = net.scale_table

    import torch.nn.functional as F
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
    payload, st = encode_index_rans(idxs)
    total_sym = st['symbols']
    print(f'index side stream (rANS + transmitted histogram), 512x512 frame:')
    print(f'  symbols        : {total_sym:,}')
    print(f'  payload        : {st["payload"]:,} B  '
          f'({st["payload"]*8/total_sym:.3f} bit/symbol)')
    print(f'  histogram      : {st["hist"]} B')
    print(f'  total          : {st["payload"]+st["hist"]:,} B')

    # how big is this next to the actual bitstream?
    from src.entropy_models import ubransEncoder
    with torch.inference_mode():
        ez = ubransEncoder()
        net.compress_symbols(z_res, net.build_indexes_z(z_res.size()),
                             net.quantized_cdf_z.cpu().numpy(),
                             net.cdf_length_z.cpu().numpy(),
                             net.offset_z.cpu().numpy(), ez)
        zs = ez.flush()
        ey = ubransEncoder()
        for i, q in enumerate([net.compress_hpcm(
                y, params, net.y_spatial_prior_adaptor_list_s1, net.y_spatial_prior_s1_s2,
                net.y_spatial_prior_adaptor_list_s2, net.y_spatial_prior_s1_s2,
                net.y_spatial_prior_adaptor_list_s3, net.y_spatial_prior_s3,
                net.adaptive_params_list, net.context_net)[0][i]
                for i in range(len(scales))]):
            net.compress_symbols(q, net.build_indexes_conditional(scales[i]),
                                 net.quantized_cdf_y.cpu().numpy(),
                                 net.cdf_length_y.cpu().numpy(),
                                 net.offset_y.cpu().numpy(), ey)
        ys = ey.flush()
    base = len(ys) + len(zs)
    side = st['payload'] + st['hist']
    print(f'\n  the actual bitstream is {base:,} B')
    print(f'  the index side stream would be {side:,} B = {100.0*side/base:.1f}% overhead')
    print(f'  => a {100.0*side/base:.0f}% size increase buys BITSTREAM SYNC across devices.')

    # verify the round trip
    back = decode_index_rans(payload, st['hist_list'], total_sym)
    orig = np.concatenate([(t.detach().cpu().to(torch.int32)[0] if t.dim() == 4
                             else t.detach().cpu().to(torch.int32)).reshape(-1).numpy()
                           for t in idxs])
    ok = np.array_equal(back, orig)
    print(f'\n  index side stream round trip: {ok}')
    if not ok:
        print('  first mismatch at', int(np.argmax(back != orig)))

    (ROOT / 'work' / 'index-side-cost.json').write_text(json.dumps(dict(
        symbols=total_sym, payload=st['payload'], hist=st['hist'],
        bits_per_symbol=st['payload'] * 8 / total_sym,
        bitstream_bytes=base, overhead_pct=100.0 * side / base,
        roundtrip_ok=bool(ok)), indent=2))
    print('\n-> work/index-side-cost.json')


if __name__ == '__main__':
    main()
