# -*- coding: utf-8 -*-
"""Peak activation memory of an HPCM training step, measured in an ISOLATED process.

Why a separate process: base.py caches the mask tensors on the model instance
(base.py:155-165 / 194-206 / 257-279), and RSS is a whole-process quantity.  Measuring
several models in one process would report the SUM of their peaks, not each peak.  Each
measurement therefore runs in its own subprocess that reports its own peak RSS.

Run:  python -X utf8 mem_probe.py --model teacher-10 --res 256
      python -X utf8 mem_probe.py --sweep
"""
import argparse
import gc
import json
import math
import os
import subprocess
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
import psutil

PROC = psutil.Process(os.getpid())
PY = sys.executable


class PeakRSS:
    def __init__(self, interval=0.005):
        self.interval = interval
        self.peak = 0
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
        return False

    @property
    def mb(self):
        return self.peak / (1024 ** 2)


def build(model_name):
    from src.models.HPCM_Large import HPCM
    from reduced_ctx import build_student_from_teacher, SCHEDULES
    sd = torch.load(CKPT, map_location='cpu', weights_only=True)
    if model_name == 'teacher-10':
        net = HPCM()
        net.load_state_dict(sd, strict=True)
    else:
        net, _, _ = build_student_from_teacher(sd, *SCHEDULES[model_name], verbose=False)
    net.eval()
    net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
    return net


def run_one(model_name, res, batch=1):
    torch.set_num_threads(8)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.manual_seed(0)
    net = build(model_name)
    x = torch.rand(batch, 3, res, res)
    lmbda = 0.013

    # Build the optimizer FIRST so its state allocation is included in the baseline.
    opt = torch.optim.Adam(net.parameters(), lr=1e-5)
    gc.collect()
    baseline = PROC.memory_info().rss / (1024 ** 2)

    # ONE step, with the peak sampler running from before it starts. The allocator
    # reserves its blocks during this first (and only) step, so the ABSOLUTE peak is the
    # honest footprint; subtracting the baseline gives weights + grads + optimizer state
    # + activations.
    with PeakRSS() as p:
        net.train()
        opt.zero_grad(set_to_none=True)
        out = net(x)
        npix = batch * res * res
        bpp = sum((torch.log(l).sum() / (-math.log(2) * npix))
                  for l in out['likelihoods'].values())
        loss = lmbda * 255 ** 2 * F.mse_loss(out['x_hat'], x) + bpp
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        del out, loss, bpp

    n_param = sum(p.numel() for p in net.parameters())
    w_bytes = n_param * 4
    g_bytes = n_param * 4
    m_bytes = n_param * 8          # Adam exp_avg + exp_avg_sq
    return dict(model=model_name, res=res, batch=batch,
                baseline_rss_mb=baseline, peak_rss_mb=p.mb,
                activation_delta_mb=p.mb - baseline,
                param_count=n_param,
                weights_mb=w_bytes / 1024 ** 2,
                grads_mb=g_bytes / 1024 ** 2,
                adam_state_mb=m_bytes / 1024 ** 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='teacher-10')
    ap.add_argument('--res', type=int, default=256)
    ap.add_argument('--batch', type=int, default=1)
    ap.add_argument('--sweep', action='store_true')
    ap.add_argument('--models', nargs='*',
                    default=['teacher-10', 'A-4', 'B-3', 'C-4', 'D-2'])
    ap.add_argument('--resolutions', nargs='*', type=int, default=[128, 256, 512])
    args = ap.parse_args()

    results = []
    if args.sweep:
        for m in args.models:
            for r in args.resolutions:
                cmd = [PY, '-X', 'utf8', str(Path(__file__).resolve()), '--model', m,
                       '--res', str(r), '--batch', str(args.batch)]
                p = subprocess.run(cmd, capture_output=True, text=True,
                                   cwd=str(HERE), encoding='utf-8', errors='replace')
                line = [l for l in p.stdout.splitlines() if l.startswith('RESULT_JSON ')]
                if not line:
                    print(f'  {m} res={r}: FAILED\n{p.stdout[-1500:]}\n{p.stderr[-1500:]}')
                    continue
                d = json.loads(line[-1][len('RESULT_JSON '):])
                results.append(d)
                print(f'  {m:11s} res={r:4d}  baseline={d["baseline_rss_mb"]:7.0f} MB  '
                      f'peak={d["peak_rss_mb"]:7.0f} MB  '
                      f'activations={d["activation_delta_mb"]:7.0f} MB  '
                      f'w+g+adam={d["weights_mb"]+d["grads_mb"]+d["adam_state_mb"]:.0f} MB')
    else:
        d = run_one(args.model, args.res, args.batch)
        print('RESULT_JSON ' + json.dumps(d))
        return

    out = HERE / 'mem_probe_results.json'
    out.write_text(json.dumps({'measured': results}, indent=2))
    print(f'\nwrote {out}')

    # empirical scaling: activation bytes vs pixels
    print('\nEMPIRICAL SCALING (activation delta vs latent pixels)')
    for m in args.models:
        rs = [r for r in results if r['model'] == m]
        if len(rs) < 2:
            continue
        base = rs[0]
        for r in rs[1:]:
            px = (r['res'] // 16) ** 2
            px0 = (base['res'] // 16) ** 2
            ratio_px = px / px0
            ratio_mem = r['activation_delta_mb'] / base['activation_delta_mb']
            print(f'  {m:11s} {base["res"]}->{r["res"]}: pixels x{ratio_px:.1f}  '
                  f'activation x{ratio_mem:.2f}  '
                  f'(exponent {math.log(ratio_mem)/math.log(ratio_px):.2f})')


if __name__ == '__main__':
    main()
