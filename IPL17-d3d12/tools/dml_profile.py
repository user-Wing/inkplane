"""Measure DirectML (existing, proven path) on g_s and on the context network at 4K.

Why this exists: the hand-written D3D12 transposed-convolution kernel reached only
~170 GFLOP/s, while torch's MKL path reaches ~650 GFLOP/s on this machine, so a naive
D3D12 gather kernel LOSES to the CPU. Before writing more HLSL we should know what the
already-working DirectML path delivers, because g_s is a plain nn.Sequential and can be
exported to ONNX as-is.

The context network is not a plain module (it is a 10-step schedule inside forward_hpcm),
so it can only be timed per submodule; that is reported separately.

Usage: python tools\dml_profile.py
"""
import gc, json, math, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT.parent
OFFICIAL = LAB / 'IPL15-baseline' / 'official'
sys.path[:0] = [str(LAB / 'IPL16-p1' / 'gpu-runtime'), str(OFFICIAL), str(OFFICIAL / 'LIC-HPCM')]

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(8)
torch.set_num_interop_threads(1)


def build():
    from src.models.HPCM_Large import HPCM
    net = HPCM().eval()
    sd = torch.load(LAB / 'IPL16-p1' / 'weights' / 'hpcm-large-0.013.pth',
                    map_location='cpu', weights_only=True)
    torch.nn.Module.load_state_dict(net, sd, strict=False)
    net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
    return net


def dml_session(module, path, sample):
    import onnxruntime as ort
    if 'DmlExecutionProvider' not in ort.get_available_providers():
        raise RuntimeError('DirectML not available')
    if not Path(path).exists():
        tmp = Path(path).with_suffix('.tmp.onnx')
        torch.onnx.export(module, sample, str(tmp), opset_version=17,
                          input_names=['x'], output_names=['y'],
                          dynamic_axes={'x': {2: 'h', 3: 'w'}, 'y': {2: 'oh', 3: 'ow'}})
        tmp.replace(path)
    so = ort.SessionOptions()
    so.enable_mem_pattern = False
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.intra_op_num_threads = 1
    so.add_session_config_entry('session.disable_cpu_ep_fallback', '1')
    sess = ort.InferenceSession(str(path), sess_options=so, providers=['DmlExecutionProvider'])
    sess.disable_fallback()
    if sess.get_providers()[0] != 'DmlExecutionProvider':
        raise RuntimeError('DML not active')
    return sess


def main():
    out = {}
    net = build()
    graphs = ROOT / 'work' / 'onnx'
    graphs.mkdir(parents=True, exist_ok=True)

    # ---------------- g_s as a whole (plain nn.Sequential) -----------------
    latent = torch.randn(1, 320, 144, 240)
    with torch.inference_mode():
        for _ in range(1):
            net.g_s(latent)
        t = time.perf_counter()
        ref = net.g_s(latent)
        cpu_s = time.perf_counter() - t
    print(f'g_s CPU (8 torch threads): {cpu_s:.2f} s   out={tuple(ref.shape)}', flush=True)

    try:
        sess = dml_session(net.g_s, graphs / 'gs.onnx', latent)
        x = latent.numpy()
        for _ in range(1):
            y = sess.run(['y'], {'x': x})[0]
        t = time.perf_counter()
        reps = 2
        for _ in range(reps):
            y = sess.run(['y'], {'x': x})[0]
        dml_s = (time.perf_counter() - t) / reps
        err = float(np.abs(y.astype(np.float32) - ref.numpy()).max())
        print(f'g_s DirectML: {dml_s:.2f} s   speedup {cpu_s/dml_s:.2f}x   maxerr {err:.3e}',
              flush=True)
        out['g_s'] = dict(cpu_s=round(cpu_s, 2), dml_s=round(dml_s, 2),
                           speedup=round(cpu_s / dml_s, 2), maxerr=err)
    except Exception as e:
        print(f'g_s DirectML FAILED: {type(e).__name__}: {e}', flush=True)
        out['g_s'] = dict(error=str(e)[:200])

    # ---------------- the context submodules, one by one -----------------
    # These are the 10-step schedule's building blocks. They are plain modules, so
    # DirectML can take them individually.
    lat = torch.randn(1, 320, 144, 240)
    halves = torch.randn(1, 320, 72, 120)
    quarters = torch.randn(1, 320, 36, 60)
    modules = {
        'y_spatial_prior_s3': (net.y_spatial_prior_s3, lat),
        'y_spatial_prior_s1_s2': (net.y_spatial_prior_s1_s2, quarters),
        'attn_s3': (net.attn_s3, lat),
        'attn_s2': (net.attn_s2, halves),
        'attn_s1': (net.attn_s1, quarters),
    }
    ctx = {}
    for name, (mod, sample) in modules.items():
        try:
            with torch.inference_mode():
                for _ in range(1):
                    mod(sample, torch.ones(1))
                t = time.perf_counter()
                r = mod(sample, torch.ones(1))
                cpu_s = time.perf_counter() - t
            sess = dml_session(mod, graphs / f'{name}.onnx', (sample, torch.ones(1)))
            x = (sample.numpy(), np.ones((1,), dtype=np.float32))
            sess.run(None, {'x': x[0], 'q': x[1]})
            t = time.perf_counter()
            y = sess.run(None, {'x': x[0], 'q': x[1]})
            dml_s = time.perf_counter() - t
            print(f'  {name:<24} CPU {cpu_s*1000:7.1f} ms   DML {dml_s*1000:7.1f} ms   '
                  f'speedup {cpu_s/dml_s:5.2f}x', flush=True)
            ctx[name] = dict(cpu_s=round(cpu_s, 4), dml_s=round(dml_s, 4),
                              speedup=round(cpu_s / dml_s, 2))
        except Exception as e:
            print(f'  {name:<24} FAILED: {type(e).__name__}: {str(e)[:120]}', flush=True)
            ctx[name] = dict(error=str(e)[:160])
    out['context_modules'] = ctx
    (ROOT / 'work' / 'dml-profile.json').write_text(json.dumps(out, indent=2))
    print(f'\n-> work/dml-profile.json')


if __name__ == '__main__':
    main()
