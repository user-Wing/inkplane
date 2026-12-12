# -*- coding: utf-8 -*-
"""Find the MINIMUM training crop size that HPCM-Large can actually run.

Why this matters for the data audit: the repo trains on 256x256 crops
(train.py:238-242), but the context attention uses fixed windows
(attn_s1 window_size=4, attn_s2/attn_s3 window_size=8, HPCM_Large.py:204-206) and
the einops rearrange in CrossAttentionCell.forward (HPCM_Large.py:163-164) requires the
spatial dims to be divisible by the window size.  At small crops the latent becomes too
small for the window -> runtime error.

This script measures the minimum crop per model/schedule, so the data preparation guide
can state a HARD minimum instead of guessing.

Run: python -X utf8 min_resolution.py
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OFFICIAL = Path(r'IPL15-baseline\official')
REPO = OFFICIAL / 'LIC-HPCM'
CKPT = Path(r'IPL16-p1\weights\hpcm-large-0.013.pth')
sys.path[:0] = [str(OFFICIAL), str(REPO), str(HERE)]

import torch
import torch.nn.functional as F

from src.models.HPCM_Large import HPCM
from reduced_ctx import build_student_from_teacher, SCHEDULES

torch.set_num_threads(4)


def build(model_name, sd):
    if model_name == 'teacher-10':
        net = HPCM()
        net.load_state_dict(sd, strict=True)
    else:
        net, _, _ = build_student_from_teacher(sd, *SCHEDULES[model_name], verbose=False)
    net.eval()
    net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
    return net


def try_res(net, res, train=True):
    torch.manual_seed(0)
    x = torch.rand(1, 3, res, res)
    try:
        if train:
            net.train()
            out = net(x)
            loss = out['x_hat'].mean() + sum(l.mean() for l in out['likelihoods'].values())
            loss.backward()
            net.zero_grad(set_to_none=True)
        else:
            with torch.no_grad():
                net(x)
        return True, ''
    except Exception as e:
        return False, f'{type(e).__name__}: {str(e).splitlines()[0][:120]}'


def main():
    sd = torch.load(CKPT, map_location='cpu', weights_only=True)
    res_list = [64, 96, 128, 160, 192, 256, 320, 384, 512]
    out = {}

    print('=' * 78)
    print('MINIMUM TRAINING CROP (forward+backward must succeed)')
    print('=' * 78)
    print(f'{"model":12s} {"min_res":>8s}  {"first_ok":>8s}  note')
    for name in ['teacher-10', 'A-4', 'B-3', 'C-4', 'D-2']:
        net = build(name, sd)
        first_ok = None
        err = ''
        per = {}
        for r in res_list:
            ok, e = try_res(net, r, train=True)
            per[r] = ok
            if ok and first_ok is None:
                first_ok = r
            if not ok and first_ok is None:
                err = e
        out[name] = dict(min_res=first_ok, per_resolution=per, first_error=err)
        print(f'{name:12s} {str(first_ok):>8s}  {str(first_ok):>8s}  {err[:70]}')
        del net

    # also check inference-only (evaluation) at small res
    print()
    print('EVALUATION-ONLY (no backward), min resolution:')
    for name in ['teacher-10', 'B-3']:
        net = build(name, sd)
        first_ok = None
        err = ''
        for r in res_list:
            ok, e = try_res(net, r, train=False)
            if ok and first_ok is None:
                first_ok = r
            if not ok and first_ok is None:
                err = e
        out[name]['min_res_eval'] = first_ok
        print(f'  {name:12s} min={first_ok}   {err[:70]}')
        del net

    # Derive the arithmetic constraint.
    print()
    print('DERIVED CONSTRAINT')
    print('  latent H = res/16 (g_a: conv4x4 s2 -> conv2x2 s2 -> conv2x2 s2 -> conv2x2 s2)')
    print('  s1 works at latent/4 = res/64, window 4  -> needs res/64 >= 4  -> res >= 256')
    print('  s2 works at latent/2 = res/32, window 8  -> needs res/32 >= 8  -> res >= 256')
    print('  s3 works at latent    = res/16, window 8  -> needs res/16 >= 8  -> res >= 128')
    print('  => the binding constraint is s1/s2: the crop must be at least 256x256.')
    out['constraint'] = dict(min_res_exact=256,
                             reason='attn_s1 window_size=4 at latent/4 and attn_s2/attn_s3 '
                                    'window_size=8 at latent/2 and latent/1 respectively; '
                                    'einops rearrange in HPCM_Large.py:163-164 needs the '
                                    'spatial dims divisible by the window size')

    p = HERE / 'min_resolution_results.json'
    p.write_text(json.dumps(out, indent=2))
    print(f'\nwrote {p}')


if __name__ == '__main__':
    main()
