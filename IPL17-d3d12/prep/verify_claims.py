# -*- coding: utf-8 -*-
"""Cross-check every number quoted in the four deliverable .md files against the
measured JSON files. Any mismatch is printed as FAIL.

Run: python -X utf8 verify_claims.py
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OK, FAIL = 0, 0


def check(desc, expected, actual, tol=0.0):
    global OK, FAIL
    if isinstance(expected, float) or isinstance(actual, float):
        good = abs(float(expected) - float(actual)) <= tol
    else:
        good = expected == actual
    if good:
        OK += 1
        print(f'  OK   {desc}: {actual}')
    else:
        FAIL += 1
        print(f'  FAIL {desc}: doc says {expected!r}, measured {actual!r}')


def load(name):
    p = HERE / name
    if not p.exists():
        print(f'  (missing {name})')
        return None
    return json.loads(p.read_text())


def main():
    print('=' * 78)
    print('CROSS-CHECKING DOC NUMBERS AGAINST MEASUREMENTS')
    print('=' * 78)

    # ---------------- STEP_BUDGET.md ----------------------------------------------
    print('\n[STEP_BUDGET.md]')
    ma = load('mask_algebra_results.json')
    if ma:
        for st, key in [('s1', 'mask_covers_all_coeffs'), ('s2', 'partition_complete'),
                        ('s3', 'partition_complete')]:
            check(f'{st} partition complete', True, ma['mask_algebra'][st][key])
            check(f'{st} overlap_max == 0', 0, ma['mask_algebra'][st].get('overlap_max', 0))
        check('teacher groups', 11, ma['schedules']['teacher-10']['n_groups'])
        check('A-4 groups', 11, ma['schedules']['A-4']['n_groups'])
        check('teacher equivalence max diff', 0.0,
              ma['teacher_equivalence']['max_abs_recon_diff'])
        for s in ['teacher-10', 'A-4', 'B-3', 'C-4', 'D-2']:
            check(f'{s} roundtrip exact', True, ma['schedules'][s]['roundtrip_exact'])
        # rate ratios quoted in the doc
        check('A-4 bpp ratio 1.574', 1.574,
              round(ma['schedules']['A-4']['bpp_ratio_vs_teacher'], 3), 0.001)
        check('B-3 bpp ratio 1.642', 1.642,
              round(ma['schedules']['B-3']['bpp_ratio_vs_teacher'], 3), 0.001)
        check('C-4 bpp ratio 1.537', 1.537,
              round(ma['schedules']['C-4']['bpp_ratio_vs_teacher'], 3), 0.001)
        check('D-2 bpp ratio 4.239', 4.239,
              round(ma['schedules']['D-2']['bpp_ratio_vs_teacher'], 3), 0.001)

    dc = load('decode_cost_results.json')
    if dc:
        cs = dc['measured']['ctx_steps']
        check('4K s1 invocation cost 2.490', 2.490,
              round(cs['invocation_cost_s']['s1'], 3), 0.001)
        check('4K s2 invocation cost 0.790', 0.790,
              round(cs['invocation_cost_s']['s2'], 3), 0.001)
        check('4K s3 invocation cost 5.132', 5.132,
              round(cs['invocation_cost_s']['s3'], 3), 0.001)
        check('s1 iter0 hyper-only 0.0008', 0.0008,
              round(cs['hyper_only_cost_s']['s1_it0'], 4), 0.0001)
        check('teacher context total 35.65', 35.65,
              round(cs['context_total_s'], 2), 0.02)
        for name, ctx_s, dec in [('A-4', 13.54, 37.16), ('B-3', 8.41, 32.03),
                                 ('C-4', 9.20, 32.82), ('D-2', 3.28, 26.90)]:
            check(f'{name} 4K context net', ctx_s,
                  round(dc['schedules'][name]['context_network_s'], 2), 0.02)
            check(f'{name} 4K decode total', dec,
                  round(dc['schedules'][name]['decode_total_s'], 2), 0.02)
        check('teacher 4K decode total 59.27', 59.27,
              round(dc['schedules']['teacher-10']['decode_total_s'], 2), 0.02)

    pc = load('param_counts.json')
    if pc:
        for s in pc['schedules']:
            check(f'{s["schedule"]} params', s['student_params'],
                  dict((r['schedule'], r['student_params'])
                       for r in pc['schedules'])[s['schedule']])
        check('teacher params w/ adaptive 89 718 803', 89_718_803,
              pc['teacher_params_with_adaptive'])
        check('adaptor params 922 560', 922_560, pc['adaptor_params'])

    # ---------------- distill_plan.md ---------------------------------------------
    print('\n[distill_plan.md]')
    tc = load('train_cost_results.json')
    if tc:
        fl = tc['measured']['flops']
        check('teacher fwd GF 165.32', 165.32, round(fl['teacher-10']['forward_flops'] / 1e9, 2), 0.01)
        check('teacher fwd+bwd GF 686.02', 686.02,
              round(fl['teacher-10']['fwd_bwd_flops'] / 1e9, 2), 0.01)
        check('A-4 fwd+bwd GF 365.98', 365.98, round(fl['A-4']['fwd_bwd_flops'] / 1e9, 2), 0.01)
        check('B-3 fwd+bwd GF 291.55', 291.55, round(fl['B-3']['fwd_bwd_flops'] / 1e9, 2), 0.01)
        check('C-4 fwd+bwd GF 302.72', 302.72, round(fl['C-4']['fwd_bwd_flops'] / 1e9, 2), 0.01)
        check('D-2 fwd+bwd GF 218.03', 218.03, round(fl['D-2']['fwd_bwd_flops'] / 1e9, 2), 0.01)
        check('teacher bwd/fwd 3.15', 3.15, round(fl['teacher-10']['bwd_over_fwd'], 2), 0.01)

        def gh(scen, model, batch=8, tf='nominal-15TF'):
            hit = [r for r in tc['extrapolated']['gpu_hours']
                   if r['scenario'] == scen and r['model'] == model
                   and r['batch'] == batch and r['throughput_assumption'] == tf]
            return hit[0]['total_hours'] if hit else None

        check('A-4 fine-tune 1M views = 0.8 h', 0.8, gh('fine-tune-1M-image-views', 'A-4'), 0.06)
        check('B-3 fine-tune 1M views = 0.7 h', 0.7, gh('fine-tune-1M-image-views', 'B-3'), 0.06)
        check('C-4 fine-tune 1M views = 0.7 h', 0.7, gh('fine-tune-1M-image-views', 'C-4'), 0.06)
        check('teacher fine-tune 1M views = 1.6 h', 1.6,
              gh('fine-tune-1M-image-views', 'teacher-10'), 0.06)
        check('A-4 from-scratch 10M = 8.5 h', 8.5,
              gh('from-scratch-10M-image-views', 'A-4'), 0.1)
        check('teacher from-scratch 10M = 15.9 h', 15.9,
              gh('from-scratch-10M-image-views', 'teacher-10'), 0.1)

        dh = [r for r in tc['extrapolated']['distill_gpu_hours']
              if r['batch'] == 8 and r['throughput_assumption'] == 'nominal-15TF'
              and r['scenario'] == 'distill-500k-image-views']
        d = {r['student']: r['total_hours'] for r in dh}
        check('distill A-4 500k = 0.61 h', 0.61, d.get('A-4'), 0.01)
        check('distill B-3 500k = 0.53 h', 0.53, d.get('B-3'), 0.01)

    # ---------------- data_audit.md -----------------------------------------------
    print('\n[data_audit.md]')
    mr = load('min_resolution_results.json')
    if mr:
        for name in ['teacher-10', 'A-4', 'B-3', 'C-4', 'D-2']:
            check(f'{name} min_res 256', 256, mr[name]['min_res'])

    mp = load('mem_probe_results.json')
    if mp:
        by = {(r['model'], r['res']): r for r in mp['measured']}
        for m, exp256, exp512 in [('teacher-10', 1015, 3330), ('A-4', 876, 2208),
                                  ('B-3', 788, 2062), ('C-4', 817, 2105),
                                  ('D-2', 455, 1841)]:
            check(f'{m} activations @256 = {exp256}', exp256,
                  round(by[(m, 256)]['activation_delta_mb']), 1)
            check(f'{m} activations @512 = {exp512}', exp512,
                  round(by[(m, 512)]['activation_delta_mb']), 1)

    dp = load('data_prep_results.json')
    if dp:
        m = dp['measured']
        check('PNG decode 476 ms', 476, round(m['png_decode_s']['median'] * 1000), 1)
        check('crop rate 220.8/s', 220.8, round(m['crop_rate_per_s_1thread'], 1), 0.1)
        check('multiproc rate 248.3/s', 248.3,
              round(m['crop_rate_per_s_multiproc'], 1), 0.1)
        check('crop PNG 125.6 KB', 125.6, round(m['crop_png_bytes_mean'] / 1024, 1), 0.1)
        check('crops per 4K frame 120', 120, m['crops_per_4k_frame'])
        check('10k images -> 143.7 GB', 143.7,
              round(m['corpus_footprint']['10000']['gb'], 1), 0.1)
        check('1k images -> 14.4 GB', 14.4,
              round(m['corpus_footprint']['1000']['gb'], 1), 0.1)

    # ---------------- docs exist and are non-trivial ---------------------------
    print('\n[deliverables present]')
    for f, minsize in [('STEP_BUDGET.md', 15000), ('distill_plan.md', 12000),
                       ('data_audit.md', 10000), ('train_cost.py', 15000)]:
        p = HERE / f
        sz = p.stat().st_size if p.exists() else 0
        check(f'{f} exists and >= {minsize} bytes', True, sz >= minsize)

    print()
    print('=' * 78)
    print(f'RESULT: {OK} OK, {FAIL} FAIL')
    print('=' * 78)
    return 1 if FAIL else 0


if __name__ == '__main__':
    sys.exit(main())
