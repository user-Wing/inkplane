# -*- coding: utf-8 -*-
"""Entropy-coding share and activation-memory estimate for HPCM training.

MEASURED on this machine (AMD Ryzen 7 7840HS, torch 2.7.1+cpu, 8 threads):

  1. the DIFFERENTIABLE entropy-estimation cost (GGM likelihood) per training step --
     this is what training actually pays; the rANS coder is NOT in the training loop;
  2. the REAL rANS encode/decode cost and its share of the encode / decode path;
  3. the peak activation memory of a training step, measured with a peak-RSS sampler
     thread, and an analytic estimate of the activation footprint of the 320-channel
     latent at the 10-step schedule.

Writes entropy_share_results.json + entropy_share.log next to itself.
"""
import gc
import json
import math
import os
import statistics
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OFFICIAL = Path(r'IPL15-baseline\official')
REPO = OFFICIAL / 'LIC-HPCM'
CKPT = Path(r'IPL16-p1\weights\hpcm-large-0.013.pth')
sys.path[:0] = [str(OFFICIAL), str(REPO), str(HERE)]

import torch
import torch.nn.functional as F

from src.models.HPCM_Large import HPCM
from src.entropy_models.entropy_models import GGM
from reduced_ctx import build_student_from_teacher, SCHEDULES

import psutil

PROC = psutil.Process(os.getpid())
torch.set_num_threads(8)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass


class PeakRSS:
    """Sample RSS in a background thread to catch the transient peak."""

    def __init__(self, interval=0.01):
        self.interval = interval
        self.peak = PROC.memory_info().rss
        self._stop = threading.Event()
        self._t = None

    def _run(self):
        while not self._stop.is_set():
            try:
                r = PROC.memory_info().rss
                if r > self.peak:
                    self.peak = r
            except Exception:
                pass
            time.sleep(self.interval)

    def __enter__(self):
        self.peak = PROC.memory_info().rss
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        if self._t:
            self._t.join(timeout=1.0)
        try:
            self.peak = max(self.peak, PROC.memory_info().rss)
        except Exception:
            pass
        return False

    @property
    def mb(self):
        return self.peak / (1024 ** 2)


def load_teacher():
    net = HPCM()
    net.load_state_dict(torch.load(CKPT, map_location='cpu', weights_only=True), strict=True)
    net.eval()
    net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
    return net


def main():
    R = {'measured': {}, 'analytic': {}}
    net = load_teacher()
    torch.manual_seed(0)
    patch = 256
    x = torch.rand(1, 3, patch, patch)

    # ---------------------------------------------------------------------------------
    print('=' * 78)
    print('1) DIFFERENTIABLE ENTROPY ESTIMATION (what training pays)')
    print('=' * 78)
    ggm = GGM()
    y = net.g_a(x)
    z = net.h_a(y)
    z_res = z - net.means_hyper
    scales_h = net.scales_hyper

    def time_entropy(fn, reps=20):
        for _ in range(3):
            fn()
        ts = []
        for _ in range(reps):
            t = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t)
        return statistics.median(ts)

    t_z = time_entropy(lambda: ggm(z_res, scales_h))
    # y likelihood at the latent size
    scales_y = torch.rand_like(y).abs() + 0.5
    t_y = time_entropy(lambda: ggm(y, scales_y))
    print(f'  GGM likelihood on z  (1x256x256x256): {t_z*1000:.2f} ms')
    print(f'  GGM likelihood on y  (1x320x16x16)  : {t_y*1000:.3f} ms')
    R['measured']['entropy_estimation_ms'] = dict(z=t_z * 1000, y=t_y * 1000)

    # ---------------------------------------------------------------------------------
    print()
    print('=' * 78)
    print('2) REAL rANS COST AND SHARE  (encode path / decode path)')
    print('=' * 78)
    from src.entropy_models import ubransEncoder, ubransDecoder
    with torch.inference_mode():
        z_res_hat = torch.round(z - net.means_hyper)
        params = net.h_s(z_res_hat + net.means_hyper)
        t0 = time.perf_counter()
        y_q_list, scales_list = net.compress_hpcm(
            y, params, net.y_spatial_prior_adaptor_list_s1, net.y_spatial_prior_s1_s2,
            net.y_spatial_prior_adaptor_list_s2, net.y_spatial_prior_s1_s2,
            net.y_spatial_prior_adaptor_list_s3, net.y_spatial_prior_s3,
            net.adaptive_params_list, net.context_net)
        ctx_s = time.perf_counter() - t0

        enc = ubransEncoder()
        t0 = time.perf_counter()
        for i in range(len(y_q_list)):
            net.compress_symbols(y_q_list[i], net.build_indexes_conditional(scales_list[i]),
                                 net.quantized_cdf_y.cpu().numpy(),
                                 net.cdf_length_y.cpu().numpy(),
                                 net.offset_y.cpu().numpy(), enc)
        y_str = enc.flush()
        y_enc_s = time.perf_counter() - t0

        ez = ubransEncoder()
        t0 = time.perf_counter()
        net.compress_symbols(z_res_hat, net.build_indexes_z(z_res_hat.size()),
                             net.quantized_cdf_z.cpu().numpy(), net.cdf_length_z.cpu().numpy(),
                             net.offset_z.cpu().numpy(), ez)
        z_str = ez.flush()
        z_enc_s = time.perf_counter() - t0

        dec = ubransDecoder()
        dec.set_stream(y_str)
        t0 = time.perf_counter()
        for i in range(len(y_q_list)):
            net.decompress_symbols(net.build_indexes_conditional(scales_list[i]),
                                   net.quantized_cdf_y.cpu().numpy(),
                                   net.cdf_length_y.cpu().numpy(),
                                   net.offset_y.cpu().numpy(), dec)
        y_dec_s = time.perf_counter() - t0

        dz = ubransDecoder()
        dz.set_stream(z_str)
        t0 = time.perf_counter()
        net.decompress_symbols(net.build_indexes_z(z_res_hat.size()),
                               net.quantized_cdf_z.cpu().numpy(), net.cdf_length_z.cpu().numpy(),
                               net.offset_z.cpu().numpy(), dz)
        z_dec_s = time.perf_counter() - t0

    enc_total = ctx_s + y_enc_s + z_enc_s
    dec_total = ctx_s + y_dec_s + z_dec_s      # context network cost is symmetric
    print(f'  context network (encode side, incl. write path): {ctx_s*1000:.1f} ms')
    print(f'  rANS encode: y={y_enc_s*1000:.2f} ms  z={z_enc_s*1000:.2f} ms  '
          f'total={((y_enc_s+z_enc_s))*1000:.2f} ms')
    print(f'  rANS decode: y={y_dec_s*1000:.2f} ms  z={z_dec_s*1000:.2f} ms  '
          f'total={((y_dec_s+z_dec_s))*1000:.2f} ms')
    print(f'  rANS share of ENCODE path: {100*(y_enc_s+z_enc_s)/enc_total:.2f}%')
    print(f'  rANS share of DECODE path: {100*(y_dec_s+z_dec_s)/dec_total:.2f}%')
    R['measured']['rans'] = dict(
        ctx_s=ctx_s, y_enc_s=y_enc_s, z_enc_s=z_enc_s,
        y_dec_s=y_dec_s, z_dec_s=z_dec_s,
        enc_rans_share_pct=100 * (y_enc_s + z_enc_s) / enc_total,
        dec_rans_share_pct=100 * (y_dec_s + z_dec_s) / dec_total,
        n_groups=len(y_q_list))

    # ---------------------------------------------------------------------------------
    print()
    print('=' * 78)
    print('3) PEAK ACTIVATION MEMORY OF A TRAINING STEP')
    print('=' * 78)
    import torch.nn as nn
    lmbda = 0.013

    def train_step(model):
        model.train()
        opt = torch.optim.Adam(model.parameters(), lr=1e-5)
        opt.zero_grad(set_to_none=True)
        out = model(x)
        npix = patch * patch
        bpp = sum((torch.log(l).sum() / (-math.log(2) * npix))
                  for l in out['likelihoods'].values())
        loss = lmbda * 255 ** 2 * F.mse_loss(out['x_hat'], x) + bpp
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    base_rss = PROC.memory_info().rss / (1024 ** 2)
    # NOTE 1: x must be a normal (non-inference) tensor for the training step.
    # NOTE 2: use a FRESH model. base.py:155-165 caches the mask tensors on the model
    # instance; the inference_mode block above filled that cache with inference tensors,
    # which autograd refuses to save ("Inference tensors cannot be saved for backward").
    # That is a real footgun of the upstream code: never run inference_mode and then
    # train the SAME model instance.
    net_train = load_teacher()
    x_train = torch.rand(1, 3, patch, patch)

    def train_step(model):
        model.train()
        opt = torch.optim.Adam(model.parameters(), lr=1e-5)
        opt.zero_grad(set_to_none=True)
        out = model(x_train)
        npix = patch * patch
        bpp = sum((torch.log(l).sum() / (-math.log(2) * npix))
                  for l in out['likelihoods'].values())
        loss = lmbda * 255 ** 2 * F.mse_loss(out['x_hat'], x_train) + bpp
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    with PeakRSS() as p:
        train_step(net_train)
    print(f'  baseline RSS                 : {base_rss:.0f} MB')
    print(f'  peak RSS during teacher step : {p.mb:.0f} MB  (delta {p.mb-base_rss:.0f} MB)')
    R['measured']['peak_rss_teacher_256'] = dict(
        baseline_mb=base_rss, peak_mb=p.mb, delta_mb=p.mb - base_rss)

    t_sd = torch.load(CKPT, map_location='cpu', weights_only=True)
    for name in ['A-4', 'B-3', 'C-4', 'D-2']:
        st, _, _ = build_student_from_teacher(t_sd, *SCHEDULES[name], verbose=False)
        with PeakRSS() as p2:
            train_step(st)
        print(f'  peak RSS during {name:6s} step  : {p2.mb:.0f} MB  '
              f'(delta {p2.mb-base_rss:.0f} MB)')
        R['measured'][f'peak_rss_{name}_256'] = dict(peak_mb=p2.mb, delta_mb=p2.mb - base_rss)
        del st
        gc.collect()
    # ---------------------------------------------------------------------------------
    # analytic activation estimate
    # ---------------------------------------------------------------------------------
    print()
    print('=' * 78)
    print('4) ANALYTIC ACTIVATION FOOTPRINT')
    print('=' * 78)
    M = 320
    print(f'  latent channels M = {M}; the transform is x16 downsample (g_a: conv4x4 + 2x conv2x2)')
    for (W, H) in [(256, 256), (1920, 1080), (3840, 2160)]:
        lw, lh = W // 16, H // 16
        rows = []
        # per context invocation, the live tensors are: params(3M) + y_hat_so_far(3M) ->
        # adaptor out(3M) -> spatial prior internals (3M * mlp_ratio) -> context(3M)
        # -> attention q,k,v (hidden=2M each) + attn matrix
        s1_live = (3 * M) * lh // 4 * lw // 4 * 6          # rough tensor-element count
        rows.append(('s1 context live elems', 3 * M * (lh // 4) * (lw // 4) * 8))
        rows.append(('s2 context live elems', 3 * M * (lh // 2) * (lw // 2) * 8))
        rows.append(('s3 context live elems', 3 * M * lh * lw * 8))
        tot_bytes = sum(v for _, v in rows) * 4
        print(f'  {W}x{H} -> latent {M}x{lh}x{lw}:')
        for n, v in rows:
            print(f'      {n:26s} = {v:>12,} elem = {v*4/1024**2:8.1f} MB (fp32)')
        print(f'      {"rough total (1 stage live)":26s} = {tot_bytes/1024**2:8.1f} MB')
        R['analytic'][f'{W}x{H}'] = dict(
            latent_hw=[lh, lw],
            per_stage_elems={n: v for n, v in rows},
            rough_total_mb_fp32=tot_bytes / 1024 ** 2)

    out = HERE / 'entropy_share_results.json'
    out.write_text(json.dumps(R, indent=2))
    print(f'\nwrote {out}')


if __name__ == '__main__':
    main()
