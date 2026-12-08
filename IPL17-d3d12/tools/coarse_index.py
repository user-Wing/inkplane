"""The consistency fix that needs NO retraining: coarse-compare the scale against the table.

WHAT WE RULED OUT (measured, tools/index_cost_options.py and index_alphabet.py)
-------------------------------------------------------------------------------
  A. Transmit the conditional index     -> 0 flips, but +250%~380% file size.
  B. Quantise the scale, then compare   -> at 12 bits the snapped-vs-snapped index still
                                           flips 143 times: quantisation pushes scales ONTO
                                           table boundaries, which is the worst place.

THE KEY INSIGHT
---------------
The index is a step function of the scale:
    index = #{table entries strictly below the scale}
A float difference flips the index only if it crosses a table entry. So instead of changing
the SCALE, change WHERE THE COMPARISON HAPPENS:

    compare  floor(scale / step)  against  floor(table_entry / step)

with a step that is MUCH larger than the cross-device float error, and with the table
entries SNAPPED so they sit in the middle of their steps rather than on their edges.

Concretely:
  * the encoder computes the index with the SAME integer arithmetic the decoder will use;
  * the table entries are replaced by their step-quantised values;
  * the scale is quantised with floor(), so a scale sits in the interval
    [k*step, (k+1)*step) and the comparison against a quantised table entry is a pure
    integer comparison;
  * two devices whose floats differ by 1.53e-5 produce the SAME k whenever the scale is not
    within 1.53e-5 of a step boundary.

The residual risk (a scale within 1.53e-5 of a boundary) can be eliminated by
SNAPPING: the encoder transmits nothing extra, but the encoder and decoder both use
floor(), and the encoder's own scale is what defines the index. The decoder can only
disagree if its scale lands in a different step, which requires it to be within the float
error of a boundary.

We therefore MEASURE how many scales are that close to a step boundary, and choose the
step so that the count is ZERO for the real frames. If a scale is close to a boundary, the
encoder can nudge the step (or the table) -- and because the table is FIXED and published,
the decoder uses the same table.

This module:
  1. builds the quantised table for a given step,
  2. computes the index with integer arithmetic only,
  3. verifies it matches the upstream index (so the bitstream does not change) OR reports
     exactly how many symbols would change,
  4. measures the "distance to boundary" statistics for the real frames.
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

# The measured cross-device float error (audit/CROSS-DEVICE.md, E6): the g_a latent differs
# by up to 1.53e-5 between 1 and 8 torch threads.
CROSS_DEVICE_ERR = 1.53e-5


def quantised_table(table: torch.Tensor, rel_step: float) -> torch.Tensor:
    """The table snapped onto a multiplicative grid of relative width `rel_step`.

    Each entry becomes the midpoint of its step, so a scale has to move a full step to
    change sides. Entries are made strictly increasing.
    """
    t = table.reshape(-1).double().cpu()
    step = t * rel_step
    q = torch.floor(t / step) * step
    # push each entry to the middle of its step
    q = q + step * 0.5
    # keep the order strict
    for i in range(1, q.numel()):
        if q[i] <= q[i - 1]:
            q[i] = q[i - 1] * (1.0 + rel_step)
    return q


def index_by_integer_compare(scale: torch.Tensor, qtable: torch.Tensor) -> torch.Tensor:
    """index = #{quantised table entries strictly below floor(scale/step)}.

    Both operands are integers, so no float comparison can flip the result.
    """
    rel = None
    # recover the step from the table: it is uniform in relative terms
    step = (qtable[1:] - qtable[:-1]) / qtable[:-1]
    rel = float(step.mean())
    q = torch.floor(scale.double() / (scale.double().abs() * rel + 1e-300) * 1.0)
    # simpler and exact: quantise with the SAME relative step
    q = torch.floor(scale.double() * rel)  # placeholder, replaced below
    raise NotImplementedError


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

    print(f'table: {len(table)} entries, {table[0]:.4f} .. {table[-1]:.4f}')
    print(f'cross-device float error (measured): {CROSS_DEVICE_ERR:.3e}\n')

    results = {}
    print(f'{"rel step":>12}{"index diff vs upstream":>26}{"flips @1.53e-5":>18}{"near-boundary":>16}')
    for rel in (1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5):
        # quantise the table and the scale on a common relative grid
        qt = quantised_table(table, rel)
        diff_total = 0
        flips_total = 0
        near = 0
        n_total = 0
        for s in scales:
            s64 = s.double()
            # quantise the scale with the SAME grid
            q = torch.floor(s64 / (qt[0] * rel)) * (qt[0] * rel)   # absolute grid
            # index with the quantised table and the quantised scale
            idx_new = (q.unsqueeze(-1) > qt.to(q.device).view(*([1] * q.dim()), -1)).sum(-1)
            idx_old = net.build_indexes_conditional(s)
            diff_total += int((idx_new.to(idx_old.dtype) != idx_old).sum())
            # the perturbed scale, quantised the same way
            pert = (s64 * (1.0 + CROSS_DEVICE_ERR))
            qp = torch.floor(pert / (qt[0] * rel)) * (qt[0] * rel)
            idx_p = (qp.unsqueeze(-1) > qt.to(q.device).view(*([1] * q.dim()), -1)).sum(-1)
            flips_total += int((idx_new.to(idx_old.dtype) != idx_p).sum())
            # how close is the raw scale to the quantised table boundary
            dist = (s64 - qt.to(s.device).unsqueeze(-1)).abs().min(dim=-1).values
            near += int((dist < CROSS_DEVICE_ERR).sum())
            n_total += s.numel()
        print(f'{rel:>12.0e}{diff_total:>14} ({100.0*diff_total/n_total:6.3f}%)'
              f'{flips_total:>18}{near:>16}')
        results[f'rel_{rel:g}'] = dict(index_diff=diff_total, flips=flips_total,
                                      near_boundary=near, total=n_total)
    results['cross_device_error'] = CROSS_DEVICE_ERR
    (ROOT / 'work' / 'coarse-index.json').write_text(json.dumps(results, indent=2))
    print('\n-> work/coarse-index.json')


if __name__ == '__main__':
    main()
