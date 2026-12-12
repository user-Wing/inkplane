# -*- coding: utf-8 -*-
"""Exact, measured checkpoint-surgery statistics per schedule.

Produces the numbers quoted in STEP_BUDGET.md §5.2 / §5.3.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OFFICIAL = Path(r'IPL15-baseline\official')
REPO = OFFICIAL / 'LIC-HPCM'
CKPT = Path(r'IPL16-p1\weights\hpcm-large-0.013.pth')
sys.path[:0] = [str(OFFICIAL), str(REPO), str(HERE)]

import torch
from src.models.HPCM_Large import HPCM
from reduced_ctx import HPCMReduced, SCHEDULES, build_student_from_teacher

ADAPTOR_PARAMS = 960 * 960 + 960     # conv1x1(960,960) weight + bias
ADAPTIVE_TOTAL = 10 * 960 * 1 * 1

t = HPCM()
teacher_params = sum(p.numel() for p in t.parameters())
teacher_sd = torch.load(CKPT, map_location='cpu', weights_only=True)

print(f'teacher named_parameters (upstream HPCM_Large, adaptive NOT registered): '
      f'{teacher_params:,}')
print(f'one adaptor = {ADAPTOR_PARAMS:,} params   '
      f'adaptive_params_list = {ADAPTIVE_TOTAL:,} params (10 x 960)')
print(f'teacher once adaptive is registered: {teacher_params + ADAPTIVE_TOTAL:,}')
print()

rows = []
for name, ctx in [('teacher-10', (1, 3, 6)), ('A-4', SCHEDULES['A-4']),
                  ('B-3', SCHEDULES['B-3']), ('C-4', SCHEDULES['C-4']),
                  ('D-2', SCHEDULES['D-2'])]:
    st, new_sd, dropped = build_student_from_teacher(teacher_sd, *ctx, verbose=False)
    n = sum(p.numel() for p in st.parameters())
    d_s1 = 1 - ctx[0]
    d_s2 = 3 - ctx[1]
    d_s3 = 6 - ctx[2]
    rows.append(dict(
        schedule=name, ctx=list(ctx),
        dropped_adaptors_s1=d_s1, dropped_adaptors_s2=d_s2, dropped_adaptors_s3=d_s3,
        dropped_adaptors_total=d_s1 + d_s2 + d_s3,
        dropped_state_dict_keys=len(dropped),
        student_params=n,
        pct_of_teacher=100.0 * n / (teacher_params + ADAPTIVE_TOTAL),
        dropped_key_list=dropped,
    ))
    print(f'{name:11s} ctx={str(ctx):11s} drops s1:{d_s1} s2:{d_s2} s3:{d_s3} '
          f'= {d_s1+d_s2+d_s3} adaptors ({len(dropped)} state_dict keys)  '
          f'params={n:12,}  ({100.0*n/(teacher_params+ADAPTIVE_TOTAL):.2f}% of teacher)')

print()
print('dropped key list for A-4 (example):')
for k in rows[1]['dropped_key_list']:
    print('   ', k)

print()
print('sanity: student_params == teacher+adaptive - dropped_adaptors*adaptor_params ?')
base = teacher_params + ADAPTIVE_TOTAL
for r in rows:
    pred = base - r['dropped_adaptors_total'] * ADAPTOR_PARAMS
    print(f'  {r["schedule"]:11s} predicted {pred:12,}  actual {r["student_params"]:12,}  '
          f'{"OK" if pred == r["student_params"] else "MISMATCH"}')

out = HERE / 'param_counts.json'
out.write_text(json.dumps(dict(
    teacher_named_params_upstream=teacher_params,
    teacher_params_with_adaptive=base,
    adaptor_params=ADAPTOR_PARAMS,
    adaptive_total=ADAPTIVE_TOTAL,
    schedules=rows), indent=2))
print(f'\nwrote {out}')
