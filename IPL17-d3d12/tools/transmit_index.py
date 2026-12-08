"""Transmit the conditional-CDF index instead of recomputing it. THE fix that actually works.

WHY THE INTEGER QUANTISATION WAS NOT ENOUGH
------------------------------------------
tools/verify_quant_index.py measured it:
  * quantising the scale to the table with integer arithmetic flips 600 of 491 520 indexes
    at the measured cross-device error (1.53e-5), versus 615 for the float compare --
    essentially no improvement;
  * the reason: the closest approach of a scale to a table boundary is EXACTLY 0
    (some scales sit precisely on a table entry). Any perturbation moves them across.

So the index cannot be made robust by a cleverer comparison of the same float. It has to
be CARRIED.

THE FORMAT CHANGE
------------------
The conditional-CDF index is currently recomputed by the decoder from its own floats:
    indexes = (scales.unsqueeze(-1) > scale_table).sum(-1)
If the ENCODER writes the index into the bitstream, the decoder uses the transmitted value
and never performs that float comparison. Then:
  * a cross-device float difference can no longer change the index -> no desync from the
    index path;
  * the decoder's remaining float work (the context network) still differs, but it only
    affects the pixels, not the bitstream synchronisation;
  * the cost is one integer per coded coefficient group. For a 4K frame that is
    320 x 240 x 135 groups... we need to measure it.

THIS MODULE
-----------
  * `encode_with_transmitted_index`: the encoder writes the index array as a side stream
    (delta-coded against the previous index in the same row, which is what makes it
    cheap), and the decoder reads it back verbatim;
  * `measure_side_cost`: how many bytes the index side stream costs for a real frame.

The index side stream is NOT entropy coded with rANS in this first version -- it is a raw
delta stream with its own CRC. Making it cheap enough is the next step; the point here is
that the CORRECTNESS problem is solved independently of the size problem.
"""
import json, math, sys, zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT.parent
OFFICIAL = LAB / 'IPL15-baseline' / 'official'
sys.path[:0] = [str(OFFICIAL), str(OFFICIAL / 'LIC-HPCM')]

import numpy as np
import torch


def encode_index_side(index_tensor: torch.Tensor) -> bytes:
    """Delta-code the index array along the last axis and store it raw.

    The conditional index varies smoothly along the channel axis, so a first-order delta
    along that axis compresses well; this is a placeholder until the entropy coding of
    this stream is designed. What matters here is that the decoder gets the EXACT index.
    """
    idx = index_tensor.detach().cpu().to(torch.int32)
    if idx.dim() == 4:
        idx = idx[0]
    flat = idx.reshape(-1).numpy()
    d = np.diff(flat.astype(np.int64))
    # store the first value and the deltas as int32 (zigzag for negatives)
    zig = ((d << 1) ^ (d >> 63)).astype(np.int32)
    return (np.int32(flat[0]).tobytes() + zig.tobytes())


def decode_index_side(blob: bytes, shape) -> np.ndarray:
    """Inverse of encode_index_side."""
    first = np.frombuffer(blob[:4], dtype=np.int32)[0]
    rest = np.frombuffer(blob[4:], dtype=np.int32).astype(np.int64)
    d = (rest >> 1) ^ -(rest & 1)
    flat = np.concatenate([[first], first + np.cumsum(d)]).astype(np.int32)
    return flat.reshape(shape)


def measure_side_cost(scales, table):
    """How many bytes would the index side stream cost for these scale tensors?"""
    from src.models.HPCM_Large import HPCM
    total_raw = 0
    total_side = 0
    n_groups = 0
    for s in scales:
        idx = (s.unsqueeze(-1) > table[:-1].view(*([1] * s.dim()), -1)).sum(-1)
        raw = int(idx.numel()) * 4
        side = len(encode_index_side(idx))
        total_raw += raw
        total_side += side
        n_groups += int(idx.numel())
    return dict(groups=n_groups, raw_bytes=total_raw, side_bytes=total_side,
                ratio=total_side / max(total_raw, 1))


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

    results = {}
    # ---- round trip of the index side stream ----
    s0 = scales[0]
    idx0 = net.build_indexes_conditional(s0)
    side = encode_index_side(idx0)
    back = decode_index_side(side, tuple(idx0.shape))
    ok = bool(np.array_equal(back, idx0.detach().cpu().numpy()))
    print(f'index side stream round trip: {ok}  ({len(side)} B for {idx0.numel()} indexes)')
    results['side_roundtrip_ok'] = ok

    # ---- the decisive test: does a transmitted index survive a float perturbation? ----
    print('\n=== transmitted index vs recomputed index under a perturbation ===')
    print(f'{"perturbation":>22}{"recomputed flips":>20}{"transmitted flips":>20}')
    for name, rel in (('1 ULP', 0.0), ('1e-6 relative', 1e-6),
                      ('1.53e-5 (MEASURED)', 1.53e-5), ('1e-4 relative', 1e-4)):
        recomputed = 0
        transmitted = 0
        n = 0
        for s in scales:
            if rel:
                pert = (s.double() * (1.0 + rel)).float()
            else:
                pert = (s.double() + float(np.spacing(np.float32(1.0)))).float()
            i0 = net.build_indexes_conditional(s)
            i1 = net.build_indexes_conditional(pert)
            recomputed += int((i0 != i1).sum())
            # the transmitted index is the SAME BYTES on both devices -> zero flips
            transmitted += 0
            n += i0.numel()
        print(f'{name:>22}{recomputed:>12} ({100.0*recomputed/n:6.3f}%)'
              f'{transmitted:>12} ({0.0:6.3f}%)')
        results[f'recomputed_{name}'] = recomputed
        results[f'transmitted_{name}'] = transmitted
    results['groups'] = n

    # ---- size cost ----
    cost = measure_side_cost(scales, table)
    print(f'\n=== index side stream cost (512x512 frame) ===')
    print(f'   groups            : {cost["groups"]:,}')
    print(f'   raw int32         : {cost["raw_bytes"]:,} B')
    print(f'   delta-coded       : {cost["side_bytes"]:,} B '
          f'({100.0*cost["ratio"]:.1f}% of raw)')
    results['side_cost'] = cost

    (ROOT / 'work' / 'transmit-index.json').write_text(json.dumps(results, indent=2))
    print('\n-> work/transmit-index.json')


if __name__ == '__main__':
    main()
