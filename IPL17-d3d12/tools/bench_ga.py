"""Benchmark the HPCM analysis transform (g_a) on CPU vs DirectML at several 4K-derived sizes.

This is the single most important speed question: g_a at full resolution is ~31 s on CPU.
"""
import argparse, json, math, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT.parent
OFFICIAL = LAB / 'IPL15-baseline' / 'official'
GPU_RT = LAB / 'IPL16-p1' / 'gpu-runtime'
sys.path[:0] = [str(GPU_RT), str(OFFICIAL), str(OFFICIAL / 'LIC-HPCM')]

import numpy as np
import torch

QN = {1: '0.025', 2: '0.0483', 3: '0.0035', 4: '0.0018', 5: '0.0067', 6: '0.013'}


def build(q):
    from src.models.HPCM_Large import HPCM
    net = HPCM().eval()
    w = (OFFICIAL / 'weights' if q in (1, 2, 3) else LAB / 'IPL16-p1' / 'weights')
    net.load_state_dict(torch.load(w / f'hpcm-large-{QN[q]}.pth', map_location='cpu', weights_only=True),
                        strict=True)
    net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
    return net


def export_ga(net, q, graphs):
    graphs.mkdir(exist_ok=True)
    g = graphs / f'ga-q{q}.onnx'
    if not g.exists():
        tmp = graphs / f'ga-q{q}.tmp.onnx'
        torch.onnx.export(net.g_a, torch.zeros(1, 3, 256, 256), str(tmp), opset_version=17,
                          input_names=['rgb'], output_names=['latent'],
                          dynamic_axes={'rgb': {2: 'h', 3: 'w'}, 'latent': {2: 'lh', 3: 'lw'}})
        tmp.replace(g)
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--q', type=int, default=6)
    ap.add_argument('--sizes', default='512x512,1024x1024,1920x1088,3840x2176')
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--threads', type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    graphs = ROOT / 'work' / 'onnx'
    net = build(a.q)
    path = export_ga(net, a.q, graphs)
    print('graph', path, path.stat().st_size, 'bytes', flush=True)

    import onnxruntime as ort
    print('providers:', ort.get_available_providers(), flush=True)
    so = ort.SessionOptions()
    so.enable_mem_pattern = False
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.intra_op_num_threads = 1
    so.add_session_config_entry('session.disable_cpu_ep_fallback', '1')
    sess = ort.InferenceSession(str(path), sess_options=so, providers=['DmlExecutionProvider'])
    sess.disable_fallback()
    print('active:', sess.get_providers(), flush=True)

    out = {}
    for spec in a.sizes.split(','):
        w, h = (int(v) for v in spec.split('x'))
        x = np.random.RandomState(0).rand(1, 3, h, w).astype(np.float32)
        lat = (1, 320, h // 16, w // 16)
        rec = []
        for _ in range(a.reps):
            t = time.perf_counter()
            r = sess.run(['latent'], {'rgb': x})[0]
            rec.append(time.perf_counter() - t)
        assert r.shape == lat, (r.shape, lat)
        dml = min(rec)
        del x
        import gc
        gc.collect()
        # CPU reference through torch, matching the graph's numerics.
        xc = torch.zeros(1, 3, h, w)
        tc = []
        with torch.inference_mode():
            for _ in range(max(1, a.reps - 1)):
                t = time.perf_counter()
                yc = net.g_a(xc)
                tc.append(time.perf_counter() - t)
        pdf = float(np.abs(yc.numpy() - r).max())
        del xc, yc
        gc.collect()
        cpu = min(tc)
        out[spec] = dict(dml_s=dml, cpu_s=cpu, speedup=cpu / dml, max_abs_diff=pdf,
                         mpix=w * h / 1e6, dml_mpix_s=w * h / 1e6 / dml)
        print(f'{spec}: DML {dml:.3f}s ({w*h/1e6/dml:.2f} MP/s) CPU {cpu:.3f}s '
              f'speedup={cpu/dml:.2f}x maxdiff={pdf:.2e}', flush=True)
    (ROOT / 'work' / f'ga-bench-q{a.q}.json').write_text(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
