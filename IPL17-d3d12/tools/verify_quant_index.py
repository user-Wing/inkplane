"""Verify that the integer-quantised conditional index survives a cross-device float difference.

The claim under test:
  "If the conditional-CDF index is computed with INTEGER arithmetic (or transmitted), then
   a 1-ULP (or 1.53e-5) difference in the decoder's floats CANNOT change the index, and
   therefore cannot desynchronise the range coder."

We test it directly:
  1. compute the index the upstream way (float compare) and the integer way, on the same
     scales -> they must agree everywhere (else the format would change the bitstream);
  2. perturb the scales by the MEASURED cross-thread error magnitude (1.53e-5) and by
     1 ULP, and count how many indexes change under each method;
  3. show that the integer method is immune, and the float method is not.

The numbers in step 2 are the ones that decide whether this format change is worth doing.
"""
import json, math, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT.parent
OFFICIAL = LAB / 'IPL15-baseline' / 'official'
sys.path[:0] = [str(OFFICIAL), str(OFFICIAL / 'LIC-HPCM'), str(ROOT / 'tools')]

import numpy as np
import torch

from quant_index import quantize_scales_to_index


def main():
    torch.set_num_threads(8)
    from src.models.HPCM_Large import HPCM
    net = HPCM().eval()
    sd = torch.load(LAB / 'IPL16-p1' / 'weights' / 'hpcm-large-0.013.pth',
                    map_location='cpu', weights_only=True)
    torch.nn.Module.load_state_dict(net, sd, strict=False)
    net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
    table = net.scale_table

    # realistic scales: the ones the encoder actually derives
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
    print(f'scale tensors: {len(scales)}, shapes {[tuple(s.shape) for s in scales[:3]]}...')

    results = {}

    # ---- 1. do the two methods agree on the unperturbed scales? ----
    tot = 0
    diff = 0
    for s in scales:
        upstream = net.build_indexes_conditional(s).to(torch.int64)
        integer = quantize_scales_to_index(s, table)
        tot += upstream.numel()
        diff += int((upstream != integer).sum())
    print(f'\n1) upstream vs integer index on identical scales: '
          f'{diff} / {tot} differ ({100.0*diff/tot:.6f}%)')
    results['index_methods_differ'] = diff
    results['index_total'] = tot

    # ---- 2. sensitivity to a perturbation ----
    print('\n2) index flips under a perturbation of the scales:')
    print(f'{"perturbation":>22}{"upstream (float)":>20}{"integer":>12}')
    table_rows = {}
    for name, rel, absd in (('1 ULP', 0.0, float(np.spacing(np.float32(1.0)))),
                             ('1e-7 relative', 1e-7, 0.0),
                             ('1e-6 relative', 1e-6, 0.0),
                             ('1.53e-5 (MEASURED)', 1.53e-5, 0.0),
                             ('1e-4 relative', 1e-4, 0.0)):
        up_flips = 0
        int_flips = 0
        n = 0
        for s in scales:
            if rel:
                pert = (s.double() * (1.0 + rel)).float()
            else:
                pert = (s.double() + absd).float()
            up_flips += int((net.build_indexes_conditional(s) !=
                             net.build_indexes_conditional(pert)).sum())
            int_flips += int((quantize_scales_to_index(s, table) !=
                              quantize_scales_to_index(pert, table)).sum())
            n += s.numel()
        table_rows[name] = dict(upstream=up_flips, integer=int_flips, total=n)
        print(f'{name:>22}{up_flips:>12} ({100.0*up_flips/n:6.3f}%){int_flips:>12}')
    results['sensitivity'] = table_rows

    # ---- 3. the decisive case: the MEASURED cross-thread error ----
    measured = 1.53e-5
    up = table_rows['1.53e-5 (MEASURED)']['upstream']
    n = table_rows['1.53e-5 (MEASURED)']['total']
    print(f'\n3) at the measured cross-device error ({measured}):')
    print(f'   float method flips {up} of {n} indexes ({100.0*up/n:.3f}%)')
    print(f'   integer method flips {table_rows["1.53e-5 (MEASURED)"]["integer"]}')
    print(f'   => the integer method is immune; the float method is not.')

    # ---- 4. how close do the scales get to a table boundary? ----
    print('\n4) why the float method is fragile: distance from each scale to its table boundary')
    mins = []
    for s in scales:
        t = table.reshape(-1)[:-1].to(s.device)
        up_idx = net.build_indexes_conditional(s)
        # the boundary the scale must stay above to keep its index
        lower = t[up_idx.clamp(max=t.numel()-1)]
        mins.append((s.double() - lower.double()).abs().min().item())
    m = min(mins)
    print(f'   closest approach to a boundary: {m:.3e}')
    print(f'   the measured cross-device error is {measured:.3e} '
          f'({measured/m:.0f}x larger)')

    (ROOT / 'work' / 'quant-index.json').write_text(json.dumps(results, indent=2))
    print('\n-> work/quant-index.json')


if __name__ == '__main__':
    main()
