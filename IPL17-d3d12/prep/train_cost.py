# -*- coding: utf-8 -*-
"""Training-cost model for a reduced-context HPCM-Large student on a 4070 Laptop.

Run (from this directory):
    python -X utf8 train_cost.py --stage all

WHAT IS MEASURED HERE (on THIS machine)
    * teacher (10-step context) forward and forward+backward wall time at the repo's
      training crop size (256x256, train.py:238-242), batch 1 and batch 2;
    * the same for the reduced-context student (schedules A/B/C/D);
    * per-stage context cost (s1 / s2 / s3) at the training resolution, so the reduced
      schedules can be costed from measurements rather than guesses;
    * rANS encode / decode time and its share of a training step;
    * FLOP counts (forward and forward+backward) - hardware independent;
    * peak RSS (activation memory proxy) for a training step.

WHAT IS EXTRAPOLATED
    * the 4070 Laptop GPU-hours. The extrapolation is driven by the MEASURED FLOP count
      and a STATED effective-throughput assumption; the formula is printed so the user
      can substitute their own measured throughput.

READ-ONLY: this script trains nothing, downloads nothing, and writes only
train_cost_results.json + train_cost.log next to itself.
"""
import argparse
import gc
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OFFICIAL = Path(r'IPL15-baseline\official')
REPO = OFFICIAL / 'LIC-HPCM'
CKPT = Path(r'IPL16-p1\weights\hpcm-large-0.013.pth')
sys.path[:0] = [str(OFFICIAL), str(REPO), str(HERE)]

import numpy as np
import torch
import torch.nn as nn

from src.models.HPCM_Large import HPCM
from reduced_ctx import HPCMReduced, build_student_from_teacher, SCHEDULES

try:
    import psutil
    _PROC = psutil.Process(os.getpid())
except Exception:                                     # pragma: no cover
    _PROC = None


def rss_mb():
    return _PROC.memory_info().rss / (1024 ** 2) if _PROC else float('nan')


def peak_rss_mb():
    if _PROC is None:
        return float('nan')
    try:
        return _PROC.memory_info().rss / (1024 ** 2)
    except Exception:
        return float('nan')


# ======================================================================================
# model construction
# ======================================================================================
def load_teacher():
    net = HPCM()
    sd = torch.load(CKPT, map_location='cpu', weights_only=True)
    net.load_state_dict(sd, strict=True)
    net.eval()
    net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
    return net


def load_student(ctx):
    teacher_sd = torch.load(CKPT, map_location='cpu', weights_only=True)
    st, _, _ = build_student_from_teacher(teacher_sd, *ctx, verbose=False)
    st.eval()
    st.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
    return st


# ======================================================================================
# timing helpers
# ======================================================================================
def timeit(fn, warmup=1, reps=3):
    """Median wall time of fn() over `reps` runs, after `warmup` untimed runs."""
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(reps):
        gc.collect()
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return dict(median=statistics.median(ts), min=min(ts), max=max(ts), reps=reps)


# ======================================================================================
# 1) teacher / student forward and forward+backward at the training resolution
# ======================================================================================
def measure_train_step(model, patch, batch, do_backward=True, reps=3, seed=0):
    """One training step: forward -> RD loss -> (backward) -> optimizer-free step.

    The loss is the repo's own RateDistortionLoss (train.py:36-59) so the measured time
    includes the entropy-likelihood computation that dominates the non-conv cost.
    """
    import torch.nn.functional as F
    torch.manual_seed(seed)
    x = torch.rand(batch, 3, patch, patch)
    opt = torch.optim.Adam(model.parameters(), lr=1e-5)   # only used to zero grads
    lmbda = 0.013

    def step():
        opt.zero_grad(set_to_none=True)
        model.train()
        out = model(x)
        num_pixels = batch * patch * patch
        bpp = sum((torch.log(l).sum() / (-math.log(2) * num_pixels))
                  for l in out['likelihoods'].values())
        mse = F.mse_loss(out['x_hat'], x)
        loss = lmbda * 255 ** 2 * mse + bpp
        if do_backward:
            loss.backward()
            opt.step()
        return float(loss.detach())

    rss0 = rss_mb()
    t = timeit(step, warmup=1, reps=reps)
    rss1 = rss_mb()
    t['rss_delta_mb'] = rss1 - rss0
    t['rss_after_mb'] = rss1
    return t


# ======================================================================================
# 2) per-stage context cost at the training resolution (measured, not guessed)
# ======================================================================================
@torch.no_grad()
def measure_stage_costs(model, patch, batch=1, reps=3):
    """Time s1/s2/s3 context-network invocations separately at the training crop size.

    Mirrors the structure of IPL17-d3d12/tools/ctx_step_timing.py (which does the same
    at native 4K) but at the training resolution.
    """
    torch.manual_seed(0)
    x = torch.rand(batch, 3, patch, patch)
    model.eval()
    out = {'per_invocation': {}, 'n_invocation': {}}

    def one_pass():
        T = {}
        y = model.g_a(x)
        z = model.h_a(y)
        z_res = torch.round(z - model.means_hyper)
        params = model.h_s(z_res + model.means_hyper)

        B, C, H, W = y.size()
        dtype, device = params.dtype, params.device
        mask_list_s2 = model.get_mask_for_s2(B, C, H, W, dtype, device)
        y_s2 = model.get_s1_s2_with_mask(y, mask_list_s2, B, C, H // 2, W // 2, reduce=8)
        mask_list_rec_s2 = model.get_mask_for_rec_s2(B, C, H // 2, W // 2, dtype, device)
        y_s1 = model.get_s1_s2_with_mask(y_s2, mask_list_rec_s2, B, C, H // 4, W // 4, reduce=4)
        scales_all, means_all = params.chunk(2, 1)
        s_s2 = model.get_s1_s2_with_mask(scales_all, mask_list_s2, B, C, H // 2, W // 2, reduce=8)
        s_s1 = model.get_s1_s2_with_mask(s_s2, mask_list_rec_s2, B, C, H // 4, W // 4, reduce=4)
        m_s2 = model.get_s1_s2_with_mask(means_all, mask_list_s2, B, C, H // 2, W // 2, reduce=8)
        m_s1 = model.get_s1_s2_with_mask(m_s2, mask_list_rec_s2, B, C, H // 4, W // 4, reduce=4)
        context_next = torch.cat((s_s1, m_s1), dim=1)

        # s1 : 1 context invocation (iteration 0 is hyper-only)
        ctx_s1 = getattr(model, 'ctx_s1', 1)
        mask_list = model.get_mask_two_parts(B, C, H // 4, W // 4, dtype, device)
        y_hat_list = []
        for i in range(2):
            t0 = time.perf_counter()
            if i == 0 or ctx_s1 == 0:
                _, _, y_hat_0, _ = model.process_with_mask(y_s1, s_s1, m_s1, mask_list[i])
                y_hat_list.append(y_hat_0)
            else:
                y_hat_so_far = torch.sum(torch.stack(y_hat_list), dim=0)
                p = torch.cat((context_next, y_hat_so_far), dim=1)
                context = model.y_spatial_prior_s1_s2(
                    model.y_spatial_prior_adaptor_list_s1[i - 1](p),
                    model.adaptive_params_list[i - 1])
                context_next = model.attn_s1(context, context_next)
                sc, me = context.chunk(2, 1)
                _, _, y_hat_1, _ = model.process_with_mask(y_s1, sc, me, mask_list[i])
                y_hat_list.append(y_hat_1)
            T.setdefault('s1', []).append(time.perf_counter() - t0)

        y_hat = torch.sum(torch.stack(y_hat_list), dim=0)
        y_hat = model.recon_for_s2_s3(y_hat, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
        cn_s, cn_m = context_next.chunk(2, 1)
        cn_s = model.recon_for_s2_s3(cn_s, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
        cn_m = model.recon_for_s2_s3(cn_m, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
        context = torch.cat((cn_s, cn_m), dim=1)

        # s2 : 3 context invocations (teacher schedule)
        ctx_s2 = getattr(model, 'ctx_s2', 3)
        mask_list_s1 = model.get_mask_for_s1(B, C, H, W, dtype, device)
        s2s = model.get_s2_hyper_with_mask(scales_all, mask_list_s1, mask_list_s2, mask_list_rec_s2,
                                           B, C, H // 2, W // 2, dtype, device)
        m2s = model.get_s2_hyper_with_mask(means_all, mask_list_s1, mask_list_s2, mask_list_rec_s2,
                                           B, C, H // 2, W // 2, dtype, device)
        context = context + torch.cat((s2s, m2s), dim=1)
        context_next = model.context_net[0](context)
        mask_list = model.get_mask_four_parts(B, C, H // 2, W // 2, dtype, device)[1:]
        y_hat_list = [y_hat]
        s2_scales, s2_means = s2s, m2s
        for i in range(3):
            t0 = time.perf_counter()
            if i < ctx_s2:
                y_hat_so_far = torch.sum(torch.stack(y_hat_list), dim=0)
                p = torch.cat((context_next, y_hat_so_far), dim=1)
                context = model.y_spatial_prior_s1_s2(
                    model.y_spatial_prior_adaptor_list_s2[i - 1](p),
                    model.adaptive_params_list[i + 1])
                context_next = model.attn_s2(context, context_next)
                s2_scales, s2_means = context.chunk(2, 1)
            _, _, y_hat_1, _ = model.process_with_mask(y_s2, s2_scales, s2_means, mask_list[i])
            y_hat_list.append(y_hat_1)
            T.setdefault('s2', []).append(time.perf_counter() - t0)

        y_hat = torch.sum(torch.stack(y_hat_list), dim=0)
        y_hat = model.recon_for_s2_s3(y_hat, mask_list_s2, B, C, H, W, dtype, device)
        cn_s, cn_m = context_next.chunk(2, 1)
        cn_s = model.recon_for_s2_s3(cn_s, mask_list_s2, B, C, H, W, dtype, device)
        cn_m = model.recon_for_s2_s3(cn_m, mask_list_s2, B, C, H, W, dtype, device)
        context = torch.cat((cn_s, cn_m), dim=1)

        # s3 : 6 context invocations (teacher schedule)
        ctx_s3 = getattr(model, 'ctx_s3', 6)
        s3s = model.get_s3_hyper_with_mask(scales_all, mask_list_s2, B, C, H, W, dtype, device)
        m3s = model.get_s3_hyper_with_mask(means_all, mask_list_s2, B, C, H, W, dtype, device)
        context = context + torch.cat((s3s, m3s), dim=1)
        context_next = model.context_net[1](context)
        mask_list = model.get_mask_eight_parts(B, C, H, W, dtype, device)[2:]
        y_hat_list = [y_hat]
        s3_scales, s3_means = s3s, m3s
        for i in range(6):
            t0 = time.perf_counter()
            if i < ctx_s3:
                y_hat_so_far = torch.sum(torch.stack(y_hat_list), dim=0)
                p = torch.cat((context_next, y_hat_so_far), dim=1)
                context = model.y_spatial_prior_s3(
                    model.y_spatial_prior_adaptor_list_s3[i - 1](p),
                    model.adaptive_params_list[i + 4])
                context_next = model.attn_s3(context, context_next)
                s3_scales, s3_means = context.chunk(2, 1)
            _, _, y_hat_1, _ = model.process_with_mask(y, s3_scales, s3_means, mask_list[i])
            y_hat_list.append(y_hat_1)
            T.setdefault('s3', []).append(time.perf_counter() - t0)
        return T

    T = one_pass()   # warm-up
    agg = {}
    for k, v in T.items():
        agg[k] = dict(per_invocation_s=v, total_s=sum(v),
                      mean_invocation_s=sum(v) / len(v))
    out['per_invocation'] = agg
    out['n_invocation'] = {k: len(v) for k, v in T.items()}
    out['context_total_s'] = sum(sum(v) for v in T.values())
    return out


# ======================================================================================
# 3) rANS entropy-coding share
# ======================================================================================
@torch.no_grad()
def measure_rans(model, patch, batch=1, reps=3):
    """Time the rANS encode/decode of the y stream and its share of a full train step."""
    from src.entropy_models import ubransEncoder, ubransDecoder
    torch.manual_seed(0)
    x = torch.rand(batch, 3, patch, patch)
    model.eval()

    y = model.g_a(x)
    z = model.h_a(y)
    z_res = torch.round(z - model.means_hyper)
    params = model.h_s(z_res + model.means_hyper)

    t0 = time.perf_counter()
    y_q_list, scales_list = model.compress_hpcm(
        y, params, model.y_spatial_prior_adaptor_list_s1, model.y_spatial_prior_s1_s2,
        model.y_spatial_prior_adaptor_list_s2, model.y_spatial_prior_s1_s2,
        model.y_spatial_prior_adaptor_list_s3, model.y_spatial_prior_s3,
        model.adaptive_params_list, model.context_net)
    ctx_write_s = time.perf_counter() - t0

    # --- rANS encode, per group -----------------------------------------------------
    per_group_enc = []
    enc = ubransEncoder()
    t0 = time.perf_counter()
    for i in range(len(y_q_list)):
        g0 = time.perf_counter()
        idx = model.build_indexes_conditional(scales_list[i])
        model.compress_symbols(y_q_list[i], idx, model.quantized_cdf_y.cpu().numpy(),
                               model.cdf_length_y.cpu().numpy(), model.offset_y.cpu().numpy(), enc)
        per_group_enc.append(time.perf_counter() - g0)
    y_string = enc.flush()
    y_enc_s = time.perf_counter() - t0

    # --- z stream ------------------------------------------------------------------
    ez = ubransEncoder()
    t0 = time.perf_counter()
    model.compress_symbols(z_res, model.build_indexes_z(z_res.size()),
                           model.quantized_cdf_z.cpu().numpy(), model.cdf_length_z.cpu().numpy(),
                           model.offset_z.cpu().numpy(), ez)
    z_string = ez.flush()
    z_enc_s = time.perf_counter() - t0

    # --- rANS decode, per group -----------------------------------------------------
    dec = ubransDecoder()
    dec.set_stream(y_string)
    per_group_dec = []
    for i in range(len(y_q_list)):
        g0 = time.perf_counter()
        idx = model.build_indexes_conditional(scales_list[i])
        model.decompress_symbols(idx, model.quantized_cdf_y.cpu().numpy(),
                                 model.cdf_length_y.cpu().numpy(), model.offset_y.cpu().numpy(), dec)
        per_group_dec.append(time.perf_counter() - g0)

    dz = ubransDecoder()
    dz.set_stream(z_string)
    t0 = time.perf_counter()
    model.decompress_symbols(model.build_indexes_z(z_res.size()),
                             model.quantized_cdf_z.cpu().numpy(), model.cdf_length_z.cpu().numpy(),
                             model.offset_z.cpu().numpy(), dz)
    z_dec_s = time.perf_counter() - t0

    return dict(
        n_groups=len(y_q_list),
        ctx_write_s=ctx_write_s,
        y_enc_s=y_enc_s, z_enc_s=z_enc_s, enc_total_s=y_enc_s + z_enc_s,
        y_dec_s=sum(per_group_dec), z_dec_s=z_dec_s,
        dec_total_s=sum(per_group_dec) + z_dec_s,
        per_group_enc_s=per_group_enc, per_group_dec_s=per_group_dec,
        y_bytes=len(y_string), z_bytes=len(z_string),
    )


# ======================================================================================
# 4) FLOP counts (hardware independent)
# ======================================================================================
def count_flops(model, patch, batch=1):
    """FLOPs for forward and for forward+backward, via torch.utils.flop_counter."""
    result = {}
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except Exception as e:                                    # pragma: no cover
        return {'error': f'FlopCounterMode unavailable: {e}'}

    torch.manual_seed(0)
    x = torch.rand(batch, 3, patch, patch)

    model.eval()
    with torch.no_grad():
        with FlopCounterMode(display=False) as fc:
            model(x)
        result['forward_flops'] = fc.get_total_flops()

    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-5)
    import torch.nn.functional as F
    opt.zero_grad(set_to_none=True)
    with FlopCounterMode(display=False) as fc:
        out = model(x)
        bpp = sum((torch.log(l).sum() / (-math.log(2) * (batch * patch * patch)))
                  for l in out['likelihoods'].values())
        loss = 0.013 * 255 ** 2 * F.mse_loss(out['x_hat'], x) + bpp
        loss.backward()
    result['fwd_bwd_flops'] = fc.get_total_flops()
    result['backward_flops'] = result['fwd_bwd_flops'] - result['forward_flops']
    result['bwd_over_fwd'] = result['backward_flops'] / result['forward_flops']
    opt.zero_grad(set_to_none=True)
    return result


# ======================================================================================
# 5) projection to 4070 Laptop GPU-hours
# ======================================================================================
def project(fwd_bwd_flops_per_step, images_seen, batch, effective_flops_per_s):
    """GPU-hours = steps * flops_per_step / throughput.

    effective_flops_per_s is the EFFECTIVE throughput in FLOPS/s (not TFLOP/s).
    Formula is printed so the user can substitute their own measurement.
    """
    steps = images_seen / batch
    seconds_per_step = fwd_bwd_flops_per_step / effective_flops_per_s
    total_s = steps * seconds_per_step
    return dict(steps=steps, seconds_per_step=seconds_per_step,
                total_hours=total_s / 3600.0, total_days=total_s / 86400.0)


def project_teacher_only(forward_flops_per_step, images_seen, batch, effective_flops_per_s):
    """GPU-hours for a teacher-only forward (inference / teacher-side distillation)."""
    steps = images_seen / batch
    seconds_per_step = forward_flops_per_step / effective_flops_per_s
    total_s = steps * seconds_per_step
    return dict(steps=steps, seconds_per_step=seconds_per_step,
                total_hours=total_s / 3600.0, total_days=total_s / 86400.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='all')
    ap.add_argument('--patch', type=int, default=256)
    ap.add_argument('--batch', type=int, nargs='*', default=[1, 2])
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--threads', type=int, default=8)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.manual_seed(0)

    R = {
        'meta': {
            'machine_cpu': 'AMD Ryzen 7 7840HS (8C/16T), 31.3 GB RAM',
            'torch': torch.__version__,
            'threads': args.threads,
            'patch': args.patch,
            'checkpoint': str(CKPT),
            'note': 'MEASURED = this machine (CPU). EXTRAPOLATED = 4070 Laptop projections.',
        },
        'measured': {},
        'extrapolated': {},
    }

    print('=' * 78)
    print('MEASUREMENT 1: teacher vs student, forward and forward+backward')
    print('=' * 78)
    teacher = load_teacher()
    models = {'teacher-10': teacher}
    for name in ['A-4', 'B-3', 'C-4', 'D-2']:
        ctx = SCHEDULES[name]
        models[name] = load_student(ctx)

    R['measured']['train_step'] = {}
    for mname, m in models.items():
        R['measured']['train_step'][mname] = {}
        for b in args.batch:
            try:
                fwd = measure_train_step(m, args.patch, b, do_backward=False,
                                         reps=args.reps)
                fb = measure_train_step(m, args.patch, b, do_backward=True,
                                        reps=args.reps)
                R['measured']['train_step'][mname][f'batch{b}'] = {
                    'forward_s': fwd['median'], 'fwd_bwd_s': fb['median'],
                    'fwd_bwd_per_image_s': fb['median'] / b,
                    'rss_delta_mb': fb['rss_delta_mb'],
                    'rss_after_mb': fb['rss_after_mb'],
                }
                print(f'  {mname:12s} b={b}  fwd={fwd["median"]:.4f}s  '
                      f'fwd+bwd={fb["median"]:.4f}s  per-img={fb["median"]/b:.4f}s  '
                      f'rss_delta={fb["rss_delta_mb"]:.0f}MB')
            except RuntimeError as e:
                print(f'  {mname:12s} b={b}  FAILED: {e}')
                R['measured']['train_step'][mname][f'batch{b}'] = {'error': str(e)}
            gc.collect()

    print()
    print('=' * 78)
    print('MEASUREMENT 2: per-stage context cost at the training resolution')
    print('=' * 78)
    R['measured']['stage_cost'] = {}
    for mname, m in models.items():
        try:
            sc = measure_stage_costs(m, args.patch, batch=1, reps=args.reps)
            R['measured']['stage_cost'][mname] = sc
            for k, v in sc['per_invocation'].items():
                print(f'  {mname:12s} {k}: {v["mean_invocation_s"]*1000:.1f} ms/invocation '
                      f'x {sc["n_invocation"][k]}  = {v["total_s"]*1000:.1f} ms')
            print(f'  {mname:12s} context total = {sc["context_total_s"]*1000:.1f} ms')
        except Exception as e:
            print(f'  {mname:12s} FAILED: {e}')
        gc.collect()

    print()
    print('=' * 78)
    print('MEASUREMENT 3: rANS entropy-coding share (teacher schedule)')
    print('=' * 78)
    try:
        rans = measure_rans(teacher, args.patch, batch=1, reps=args.reps)
        R['measured']['rans'] = rans
        print(f'  y groups = {rans["n_groups"]}   ctx(write) = {rans["ctx_write_s"]*1000:.1f} ms')
        print(f'  rANS encode: y={rans["y_enc_s"]*1000:.1f} ms  z={rans["z_enc_s"]*1000:.1f} ms')
        print(f'  rANS decode: y={rans["y_dec_s"]*1000:.1f} ms  z={rans["z_dec_s"]*1000:.1f} ms')
        print(f'  per-group encode ms: {[round(v*1000,2) for v in rans["per_group_enc_s"]]}')
    except Exception as e:
        print(f'  FAILED: {e}')
        R['measured']['rans'] = {'error': str(e)}

    print()
    print('=' * 78)
    print('MEASUREMENT 4: FLOP counts')
    print('=' * 78)
    R['measured']['flops'] = {}
    for mname, m in models.items():
        try:
            fl = count_flops(m, args.patch, batch=1)
            R['measured']['flops'][mname] = fl
            if 'error' in fl:
                print(f'  {mname:12s} {fl["error"]}')
            else:
                print(f'  {mname:12s} fwd={fl["forward_flops"]/1e9:.2f} GF  '
                      f'bwd={fl["backward_flops"]/1e9:.2f} GF  '
                      f'fwd+bwd={fl["fwd_bwd_flops"]/1e9:.2f} GF  '
                      f'(bwd/fwd={fl["bwd_over_fwd"]:.2f})')
        except Exception as e:
            print(f'  {mname:12s} FAILED: {e}')
        gc.collect()

    # ---------------------------------------------------------------------------------
    # 5) projections
    # ---------------------------------------------------------------------------------
    print()
    print('=' * 78)
    print('EXTRAPOLATION: 4070 Laptop GPU-hours')
    print('=' * 78)

    # Effective-throughput assumption. A 4070 Laptop has ~15.8 TFLOP/s FP32 dense
    # (no tensor cores in FP32) and ~63 TFLOP/s FP16 with tensor cores. For a mixed
    # conv/attention network at fp16/AMP we assume 25% end-to-end utilisation of the
    # fp16 tensor-core peak -> ~15 TFLOP/s effective. We also report a conservative
    # 8 TFLOP/s and an optimistic 25 TFLOP/s so the user can see the sensitivity.
    TP = {'conservative-8TF': 8e12, 'nominal-15TF': 15e12, 'optimistic-25TF': 25e12}

    flops = R['measured'].get('flops', {})
    teacher_fl = flops.get('teacher-10', {}).get('fwd_bwd_flops')
    teacher_fwd = flops.get('teacher-10', {}).get('forward_flops')

    # images_seen scenarios
    scen = {
        'fine-tune-100k-image-views': 100_000,
        'fine-tune-1M-image-views': 1_000_000,
        'distill-500k-image-views': 500_000,
        'from-scratch-10M-image-views': 10_000_000,
    }

    R['extrapolated']['gpu_hours'] = []
    print(f'{"scenario":32s} {"model":10s} {"batch":>6s} {"TF":>6s} {"hours":>10s} {"days":>8s}')
    for sname, imgs in scen.items():
        for mname in ['teacher-10', 'A-4', 'B-3', 'C-4', 'D-2']:
            f = flops.get(mname, {}).get('fwd_bwd_flops')
            if not f:
                continue
            for batch in (4, 8, 16):
                for tname, thr in TP.items():
                    p = project(f, imgs, batch, thr)
                    R['extrapolated']['gpu_hours'].append({
                        'scenario': sname, 'images_seen': imgs, 'model': mname,
                        'batch': batch, 'throughput_assumption': tname,
                        'effective_tflops': thr / 1e12,
                        'fwd_bwd_flops_per_step': f,
                        **p,
                    })
                    if tname == 'nominal-15TF':
                        print(f'{sname:32s} {mname:10s} {batch:6d} {thr/1e12:6.0f} '
                              f'{p["total_hours"]:10.1f} {p["total_days"]:8.2f}')

    # teacher-only forward (used by the distillation teacher pass)
    if teacher_fwd:
        print()
        print('  -- teacher-only forward pass (no gradients) --')
        R['extrapolated']['teacher_forward_gpu_hours'] = []
        for sname in ['distill-500k-image-views', 'fine-tune-1M-image-views']:
            imgs = scen[sname]
            for batch in (4, 8, 16):
                for tname, thr in TP.items():
                    p = project_teacher_only(teacher_fwd, imgs, batch, thr)
                    R['extrapolated']['teacher_forward_gpu_hours'].append({
                        'scenario': sname, 'images_seen': imgs, 'batch': batch,
                        'throughput_assumption': tname, 'effective_tflops': thr / 1e12,
                        'forward_flops_per_step': teacher_fwd, **p,
                    })
                    if tname == 'nominal-15TF':
                        print(f'{sname:32s} {"teacher-fwd":10s} {batch:6d} {thr/1e12:6.0f} '
                              f'{p["total_hours"]:10.1f} {p["total_days"]:8.2f}')

    # distillation: teacher forward (no grad) + student forward+backward
    print()
    print('  -- distillation (teacher forward + student fwd/bwd) --')
    R['extrapolated']['distill_gpu_hours'] = []
    for sname in ['distill-500k-image-views', 'fine-tune-1M-image-views']:
        imgs = scen[sname]
        for mname in ['A-4', 'B-3', 'C-4', 'D-2']:
            f_student = flops.get(mname, {}).get('fwd_bwd_flops')
            f_teacher = teacher_fwd
            if not f_student or not f_teacher:
                continue
            f_total = f_student + f_teacher
            for batch in (4, 8, 16):
                for tname, thr in TP.items():
                    p = project(f_total, imgs, batch, thr)
                    R['extrapolated']['distill_gpu_hours'].append({
                        'scenario': sname, 'images_seen': imgs, 'student': mname,
                        'batch': batch, 'throughput_assumption': tname,
                        'effective_tflops': thr / 1e12,
                        'student_fwd_bwd_flops': f_student,
                        'teacher_fwd_flops': f_teacher,
                        'total_flops_per_step': f_total, **p,
                    })
                    if tname == 'nominal-15TF':
                        print(f'{sname:32s} {mname:10s} {batch:6d} {thr/1e12:6.0f} '
                              f'{p["total_hours"]:10.1f} {p["total_days"]:8.2f}')

    # data throughput
    print()
    print('  -- data throughput --')
    R['extrapolated']['data'] = {}
    for mname in ['teacher-10', 'A-4', 'B-3']:
        f = flops.get(mname, {}).get('fwd_bwd_flops')
        if not f:
            continue
        p = project(f, 1_000_000, 8, 15e12)
        R['extrapolated']['data'][mname] = p
        print(f'  {mname:12s} 1M image views, bs=8, 15 TF -> {p["total_hours"]:.1f} h; '
              f'patch bytes on disk ~200 KB -> '
              f'{1e6*200e3/p["total_hours"]/3600/1e9:.2f} GB/h read')

    out = HERE / 'train_cost_results.json'
    out.write_text(json.dumps(R, indent=2))
    print(f'\nwrote {out}')

    # ---------------------------------------------------------------------------------
    # 6) consolidated report
    # ---------------------------------------------------------------------------------
    print()
    print('=' * 78)
    print('CONSOLIDATED REPORT')
    print('=' * 78)

    ts = R['measured'].get('train_step', {})
    print('\n[A] MEASURED on THIS machine (CPU, torch %s, %d threads, %dx%d crop)'
          % (torch.__version__, args.threads, args.patch, args.patch))
    print(f'{"model":12s} {"ctx":>6s} {"fwd (s)":>9s} {"fwd+bwd (s)":>12s} '
          f'{"fwd+bwd GF":>11s} {"bwd/fwd":>8s}')
    for mname in ['teacher-10', 'A-4', 'B-3', 'C-4', 'D-2']:
        b1 = ts.get(mname, {}).get('batch1')
        fl = R['measured'].get('flops', {}).get(mname, {})
        if not b1:
            continue
        ctxs = SCHEDULES.get(mname, (1, 3, 6))
        print(f'{mname:12s} {sum(ctxs):6d} {b1["forward_s"]:9.4f} '
              f'{b1["fwd_bwd_s"]:12.4f} {fl.get("fwd_bwd_flops", 0)/1e9:11.1f} '
              f'{fl.get("bwd_over_fwd", 0):8.2f}')

    rans = R['measured'].get('rans', {})
    if 'error' not in rans:
        print(f'\n[B] Entropy coding (256x256 crop, teacher schedule)')
        print(f'    rANS encode : y={rans["y_enc_s"]*1000:.2f} ms  z={rans["z_enc_s"]*1000:.2f} ms'
              f'  ({rans["n_groups"]} groups)')
        print(f'    rANS decode : y={rans["y_dec_s"]*1000:.2f} ms  z={rans["z_dec_s"]*1000:.2f} ms')
        print(f'    -> the rANS coder is NOT in the training loop; training pays the')
        print(f'       DIFFERENTIABLE GGM likelihood instead (see entropy_share.py).')

    print('\n[C] EXTRAPOLATED to a 4070 Laptop')
    print('    Assumed effective throughput (fp16/AMP tensor cores at 25% utilisation):')
    for tname, thr in TP.items():
        print(f'      {tname:18s} = {thr/1e12:5.0f} TFLOP/s')
    print('\n    Headline numbers (nominal-15TF, bs=8):')
    print(f'      {"scenario":34s} {"teacher-10":>12s} {"A-4":>10s} {"B-3":>10s} {"C-4":>10s}')
    for sname in ['fine-tune-100k-image-views', 'fine-tune-1M-image-views',
                  'distill-500k-image-views', 'from-scratch-10M-image-views']:
        row = {}
        for mname in ['teacher-10', 'A-4', 'B-3', 'C-4']:
            hit = [r for r in R['extrapolated']['gpu_hours']
                   if r['scenario'] == sname and r['model'] == mname
                   and r['batch'] == 8 and r['throughput_assumption'] == 'nominal-15TF']
            row[mname] = hit[0]['total_hours'] if hit else float('nan')
        print(f'      {sname:34s} {row["teacher-10"]:12.1f} {row["A-4"]:10.1f} '
              f'{row["B-3"]:10.1f} {row["C-4"]:10.1f}   (GPU-hours)')

    dh = [r for r in R['extrapolated'].get('distill_gpu_hours', [])
          if r['batch'] == 8 and r['throughput_assumption'] == 'nominal-15TF'
          and r['scenario'] == 'distill-500k-image-views']
    if dh:
        print('\n    Distillation (teacher forward + student fwd/bwd), 500k views, bs=8:')
        for r in dh:
            print(f'      {r["student"]:8s} = {r["total_hours"]:.2f} h')

    print('\n[D] MEMORY (measured in an isolated process, see mem_probe.py)')
    mp = HERE / 'mem_probe_results.json'
    if mp.exists():
        md = json.loads(mp.read_text()).get('measured', [])
        for r in md:
            if r['res'] == 256:
                wga = r['weights_mb'] + r['grads_mb'] + r['adam_state_mb']
                print(f'      {r["model"]:12s} 256x256: activations={r["activation_delta_mb"]:6.0f} MB'
                      f'  weights+grads+adam={wga:6.0f} MB')
        print('      -> on an 8 GB 4070 Laptop: batch 4-6 (not 32); use AMP.')

    print()
    print('FORMULA (plug in your own 4070 measurement):')
    print('  gpu_hours = images_seen / batch')
    print('              * (flops_fwd_bwd_per_step'
          ' + flops_teacher_forward_if_distilling)')
    print('              / (effective_FLOPS_per_s)')
    print('              / 3600')
    print('  where effective_FLOPS_per_s = measured_throughput_on_your_4070')
    print('  (measure it with a 100-iteration loop on a fixed 256x256 batch).')


if __name__ == '__main__':
    main()
