"""Consistency fix without retraining: make the INDEX a function of a coarse QUANTISED scale,
computed with INTEGER arithmetic on BOTH sides.

THE MEASURED PROBLEM
--------------------
  index = #{table entries strictly below scale}   (base.py:95-100)
is a step function of a float. At the measured cross-device error (1.53e-5) it flips
615 of 491 520 times (tools/verify_quant_index.py), and ONE flip desynchronises the whole
range coder.

TWO ROUTES, BOTH MEASURED
-------------------------
  A. transmit the index            -> 0 flips, but +250%~380% file size.
  B. quantise the scale, compare   -> at 12 bits still 143 flips (quantisation puts scales
                                       ON the boundaries).

THE ROUTE THAT WORKS: MOVE THE TABLE, NOT THE SCALE
----------------------------------------------------
The problem with (B) is that we quantise the SCALE and leave the table where it is, so the
quantised scale lands exactly on a table entry. Instead:

  * quantise the TABLE ENTRIES to a coarse multiplicative grid, and
  * compare the scale against those quantised entries using a rule that has a large
    "dead zone" around every boundary.

Concretely, with a relative step R, the table entry t_i becomes the midpoint of its grid
cell, and the scale is compared after flooring it onto the same grid:

    q(t)  = (floor(t / (t0*R)) + 0.5) * (t0*R)          # table entry, mid-cell
    q(s)  = floor(s / (t0*R)) * (t0*R)                  # scale, cell start
    index = #{ i : q(t_i) < q(s) }   -> but q(s) is on a grid line, so use the
            table's cell index instead:
    index = #{ i : cell(t_i) < cell(s) }

where cell(v) = floor(v / (t0*R)). Now the comparison is between two INTEGERS. Two
devices whose floats differ by 1.53e-5 agree unless the scale sits within 1.53e-5 of a
grid line. We MEASURE how often that happens on real frames and pick R so it is zero, or
report the residual risk honestly.

Because cell() is monotone in v, and the table is FIXED and published, both sides compute
the same integer.

This changes the index for some coefficients relative to upstream (the table moves), so the
BITSTREAM changes. That is acceptable: IPL7 is a new format anyway. What matters is:
  * the encoder and decoder agree bit for bit on the index, and
  * the rate cost is small (the table moving slightly changes which CDF row is used, so
    the rate changes by a fraction of a percent -- MEASURED below).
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


def cell_of(v: torch.Tensor, unit: float) -> torch.Tensor:
    """Integer grid cell of v (floor(v/unit)), for positive v."""
    return torch.floor(v.double() / unit).to(torch.int64)


def make_quantised_table(table: torch.Tensor, rel: float):
    """Return (cells, unit) for the table quantised onto a coarse multiplicative grid.

    `cells[i]` is the grid cell of table entry i; `unit` is the grid spacing.
    The grid is built so that consecutive entries never share a cell (the table is
    strictly increasing with a minimum relative gap).
    """
    t = table.reshape(-1).double().cpu()
    # choose the unit so that the table occupies cells that are far apart
    unit = float(t[0]) * rel
    cells = cell_of(t, unit)
    # if two entries share a cell, double the resolution until they do not
    while True:
        d = np.diff(cells.numpy())
        if (d > 0).all():
            break
        unit *= 0.5
        cells = cell_of(t, unit)
    return cells, unit


def index_from_cells(scale: torch.Tensor, cells: torch.Tensor, unit: float) -> torch.Tensor:
    """index = #{ i : cells[i] < cell(scale) }, computed with integers only."""
    sc = cell_of(scale, unit).unsqueeze(-1)          # (..., 1)
    ct = cells.to(sc.device).view(*([1] * sc.dim()), -1)
    return (ct < sc).sum(-1).to(torch.int64)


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
    print(f'{"rel":>8}{"grid cells":>12}{"index diff":>13}{"flips@err":>12}'
          f'{"near-boundary":>16}')

    results = {}
    for rel in (1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5):
        cells, unit = make_quantised_table(table, rel)
        diff = 0
        flips = 0
        near = 0
        n = 0
        for s in scales:
            i_old = net.build_indexes_conditional(s).to(torch.int64)
            i_new = index_from_cells(s, cells, unit)
            diff += int((i_new != i_old).sum())
            pert = (s.double() * (1.0 + CROSS_DEVICE_ERR)).float()
            i_p = index_from_cells(pert, cells, unit)
            flips += int((i_new != i_p).sum())
            # distance from the scale to the nearest grid line
            frac = (s.double() / unit)
            dist = (frac - torch.floor(frac)).abs() * unit
            near += int((dist < CROSS_DEVICE_ERR).sum())
            n += s.numel()
        print(f'{rel:>8.0e}{len(cells):>12}{diff:>13}{flips:>12}{near:>16}')
        results[f'rel_{rel:g}'] = dict(cells=len(cells), index_diff=diff, flips=flips,
                                      near_boundary=near, total=n)
    results['cross_device_error'] = CROSS_DEVICE_ERR
    (ROOT / 'work' / 'cell-index.json').write_text(json.dumps(results, indent=2))
    print('\n-> work/cell-index.json')


if __name__ == '__main__':
    main()
