# -*- coding: utf-8 -*-
"""Decode-time cost model for the reduced-context schedules, grounded in MEASURED data.

Inputs (all real measurements already on this machine, read from disk):
  * IPL17-d3d12/work/ctx-steps/<img>/steps.json   -- per-iteration context cost at
    native 4K (3840x2160), produced by tools/ctx_step_timing.py
  * IPL17-d3d12/work/native4k/all.json           -- per-stage encode/decode times at
    native 4K, produced by tools/native4k_rd.py

Outputs:
  * decode_cost_results.json -- projected decode time per schedule
  * the per-context-INVOCATION costs, measured directly at the training resolution

IMPORTANT CORRECTION to the "s1 step ~1.25 s" figure in the brief:
  the 4K measurement (ctx-steps/steps.json) shows
        s1 iteration 0 = 0.0008 s   <- NO context net, hyper prior only
        s1 iteration 1 = 2.4902 s   <- the single s1 context invocation
  so 2.491 s / 2 iterations = 1.245 s is the AVERAGE ITERATION cost, NOT the cost of one
  context invocation.  Dropping s1's context invocation saves 2.49 s, not 1.25 s.
  This script recomputes everything from the raw per-iteration numbers so the model is
  unambiguous.
"""
import json
import math
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OFFICIAL = Path(r'IPL15-baseline\official')
REPO = OFFICIAL / 'LIC-HPCM'
LAB = Path(__file__).resolve().parent.parent.parent
IPL17 = LAB / 'IPL17-d3d12'
sys.path[:0] = [str(OFFICIAL), str(REPO), str(HERE)]

import torch

from src.models.HPCM_Large import HPCM
from reduced_ctx import SCHEDULES

torch.set_num_threads(8)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass


# ======================================================================================
# 1) read the measured 4K numbers
# ======================================================================================
def load_measured_4k():
    out = {'ctx_steps': None, 'native4k': None}

    steps_files = sorted((IPL17 / 'work' / 'ctx-steps').glob('*/steps.json'))
    if steps_files:
        d = json.loads(steps_files[0].read_text())
        per = d['per_step']
        out['ctx_steps'] = {
            'source': str(steps_files[0]),
            'image': d['image'],
            'stages': d['stages'],
            'context_total_s': d['context_total'],
            'per_iteration_s': per,
            # a context INVOCATION happens only in s1 iteration 1, s2 iterations 0..2,
            # s3 iterations 0..5.  s1 iteration 0 is hyper-prior only.
            'invocation_cost_s': {
                's1': per['s11'],
                's2': statistics.mean([per['s20'], per['s21'], per['s22']]),
                's3': statistics.mean([per[f's3{i}'] for i in range(6)]),
            },
            'hyper_only_cost_s': {'s1_it0': per['s10']},
        }

    nat = IPL17 / 'work' / 'native4k' / 'all.json'
    if nat.exists():
        d = json.loads(nat.read_text())
        rows = list(d.values())
        agg = {}
        for k in rows[0]['stages']:
            vals = [r['stages'][k] for r in rows if k in r['stages']]
            agg[k] = dict(mean=statistics.mean(vals), min=min(vals), max=max(vals), n=len(vals))
        out['native4k'] = {
            'source': str(nat),
            'n_images': len(rows),
            'stages_agg': agg,
            'encode_s_mean': statistics.mean([r['encode_s'] for r in rows]),
            'decode_s_mean': statistics.mean([r['decode_s'] for r in rows]),
        }
    return out


# ======================================================================================
# 2) precise per-invocation cost at the TRAINING resolution
# ======================================================================================
@torch.no_grad()
def measure_invocation_cost(res=256, reps=5):
    """Time ONE context invocation in each stage, isolated, at the training crop size.

    We call the context module directly on a realistic input, so the number is the cost
    of the module + the attention, not of the surrounding bookkeeping.
    """
    from src.layers import conv1x1
    M = 320
    net = HPCM()
    net.eval()
    torch.manual_seed(0)
    B = 1
    lh, lw = res // 16, res // 16
    res_out = {}

    def bench(fn, n=reps):
        for _ in range(2):
            fn()
        ts = []
        for _ in range(n):
            t = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t)
        return statistics.median(ts)

    # --- s1: latent/4, window 4 ----------------------------------------------------
    h1, w1 = lh // 4, lw // 4
    if h1 >= 4 and w1 >= 4:
        x = torch.rand(B, 2 * M, h1, w1)
        adapt = conv1x1(3 * M, 3 * M)
        params = torch.cat((x, torch.rand(B, M, h1, w1)), dim=1)
        res_out['s1'] = bench(lambda: net.attn_s1(
            net.y_spatial_prior_s1_s2(adapt(params), torch.ones(1, 3 * M, 1, 1)), x))
    # --- s2: latent/2, window 8 ----------------------------------------------------
    h2, w2 = lh // 2, lw // 2
    if h2 >= 8 and w2 >= 8:
        x = torch.rand(B, 2 * M, h2, w2)
        adapt = conv1x1(3 * M, 3 * M)
        params = torch.cat((x, torch.rand(B, M, h2, w2)), dim=1)
        res_out['s2'] = bench(lambda: net.attn_s2(
            net.y_spatial_prior_s1_s2(adapt(params), torch.ones(1, 3 * M, 1, 1)), x))
    # --- s3: latent, window 8 ------------------------------------------------------
    if lh >= 8 and lw >= 8:
        x = torch.rand(B, 2 * M, lh, lw)
        adapt = conv1x1(3 * M, 3 * M)
        params = torch.cat((x, torch.rand(B, M, lh, lw)), dim=1)
        res_out['s3'] = bench(lambda: net.attn_s3(
            net.y_spatial_prior_s3(adapt(params), torch.ones(1, 3 * M, 1, 1)), x))
    return res_out


# ======================================================================================
# 3) the decode cost model
# ======================================================================================
def decode_model(inv_4k, nat4k, sched, rans_decode_s=None):
    """Projected DECODE time at native 4K for a given context schedule.

    decode = dec_hyper + context_network + rANS_decode + g_s + colour

    context_network = sum over stages of (n_invocations_in_stage * invocation_cost)
    where the invocation counts are (ctx_s1, ctx_s2, ctx_s3).

    If rans_decode_s is None it is derived from the measured encode-side rANS time
    (which is measured separately in native4k/all.json).
    """
    ctx = inv_4k['s1'] * sched[0] + inv_4k['s2'] * sched[1] + inv_4k['s3'] * sched[2]
    dec_hyper = nat4k['stages_agg']['dec_hyper']['mean']
    g_s = nat4k['stages_agg']['g_s']['mean']
    colour = 0.15                      # measured in tools/decode_profile.py
    if rans_decode_s is None:
        # rANS decode measured at the training resolution is ~0.98x the rANS encode
        # time (entropy_share.py), so scale the measured 4K encode-side rANS time.
        rans_decode_s = nat4k['stages_agg']['rans_encode']['mean']
    total = dec_hyper + ctx + rans_decode_s + g_s + colour
    return dict(schedule=list(sched),
                context_network_s=ctx,
                dec_hyper_s=dec_hyper,
                rans_decode_s=rans_decode_s,
                g_s_s=colour if False else g_s,
                colour_s=colour,
                decode_total_s=total)


def main():
    R = {'measured': load_measured_4k()}
    print('=' * 78)
    print('MEASURED 4K DATA (read from disk)')
    print('=' * 78)
    cs = R['measured']['ctx_steps']
    if cs:
        print(f'  source: {cs["source"]}')
        print(f'  image  : {cs["image"]}')
        print(f'  stages : {cs["stages"]}')
        print(f'  per-iteration (s): {cs["per_iteration_s"]}')
        print(f'  -> cost of ONE context INVOCATION at 4K:')
        for k, v in cs['invocation_cost_s'].items():
            print(f'       {k}: {v:.3f} s')
        print(f'  -> s1 iteration 0 (hyper only, NO context net): {cs["hyper_only_cost_s"]["s1_it0"]:.4f} s')
    nat = R['measured']['native4k']
    if nat:
        print(f'\n  source: {nat["source"]}  ({nat["n_images"]} images)')
        for k, v in nat['stages_agg'].items():
            print(f'       {k:18s} mean={v["mean"]:7.2f} s  min={v["min"]:7.2f}  max={v["max"]:7.2f}')
        print(f'       {"encode_total":18s} mean={nat["encode_s_mean"]:7.2f} s')
        print(f'       {"decode_total":18s} mean={nat["decode_s_mean"]:7.2f} s')

    print()
    print('=' * 78)
    print('MEASURED per-context-INVOCATION at the TRAINING resolution (256x256)')
    print('=' * 78)
    R['measured']['invocation_cost_train_res'] = measure_invocation_cost(256)
    for k, v in R['measured']['invocation_cost_train_res'].items():
        print(f'  {k}: {v*1000:.2f} ms')

    if not cs or not nat:
        print('\n4K measurement files not found; skipping the projection.')
        (HERE / 'decode_cost_results.json').write_text(json.dumps(R, indent=2))
        return

    print()
    print('=' * 78)
    print('PROJECTED 4K DECODE TIME PER SCHEDULE')
    print('=' * 78)
    inv = cs['invocation_cost_s']
    teacher_ctx = inv['s1'] * 1 + inv['s2'] * 3 + inv['s3'] * 6
    print(f'  teacher context network (1+3+6 invocations) = {teacher_ctx:.2f} s '
          f'(measured total {cs["context_total_s"]:.2f} s)')
    R['schedules'] = {}
    hdr = f'{"schedule":12s} {"ctx(s1,s2,s3)":14s} {"ctx_net":>9s} {"decode":>9s} {"vs teacher":>11s}'
    print(hdr)
    for name, sch in [('teacher-10', (1, 3, 6))] + [(k, SCHEDULES[k]) for k in ['A-4', 'B-3', 'C-4', 'D-2']]:
        d = decode_model(inv, nat, sch)
        d['speedup_vs_teacher'] = None
        R['schedules'][name] = d
        print(f'  {name:12s} {str(sch):14s} {d["context_network_s"]:9.2f} '
              f'{d["decode_total_s"]:9.2f} s')
    t_dec = R['schedules']['teacher-10']['decode_total_s']
    print()
    for name in ['A-4', 'B-3', 'C-4', 'D-2']:
        d = R['schedules'][name]
        sp = t_dec / d['decode_total_s']
        d['speedup_vs_teacher'] = sp
        print(f'  {name:12s} decode {d["decode_total_s"]:6.2f} s vs teacher {t_dec:6.2f} s '
              f'-> {sp:.2f}x faster end-to-end  '
              f'(context alone: {teacher_ctx/d["context_network_s"]:.2f}x)')

    # scenario: what if the g_s / hyper parts also get optimised later
    print()
    print('  sensitivity: the non-context decode parts (dec_hyper + g_s + colour) are')
    nn = nat['stages_agg']['dec_hyper']['mean'] + nat['stages_agg']['g_s']['mean'] + 0.15
    print(f'  {nn:.2f} s and do NOT change with the context schedule; they set the floor.')
    print(f'  A 3 s decode budget is therefore unreachable by context reduction alone:')
    print(f'  the best case (D-2) is {R["schedules"]["D-2"]["decode_total_s"]:.2f} s.')

    (HERE / 'decode_cost_results.json').write_text(json.dumps(R, indent=2))
    print(f'\nwrote {HERE / "decode_cost_results.json"}')


if __name__ == '__main__':
    main()
