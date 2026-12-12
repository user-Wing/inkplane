"""Isolate what DirectML can and cannot run for the HPCM decode network.

The whole-graph DirectML run crashed (0xC0000005). This walks the pieces of g_s one at a
time to find out exactly which operator DirectML refuses, so we know what a D3D12 port
must implement itself rather than offload.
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


def try_dml(name, module, sample, graphs, extra_args=None):
    import onnxruntime as ort
    path = graphs / f'{name}.onnx'
    if not path.exists():
        tmp = graphs / f'{name}.tmp.onnx'
        kw = dict(opset_version=17, input_names=['x'], output_names=['y'],
                  dynamic_axes={'x': {2: 'h', 3: 'w'}, 'y': {2: 'oh', 3: 'ow'}})
        if extra_args:
            kw.update(extra_args)
        torch.onnx.export(module, sample, str(tmp), **kw)
        tmp.replace(path)
    so = ort.SessionOptions()
    so.enable_mem_pattern = False
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.intra_op_num_threads = 1
    so.add_session_config_entry('session.disable_cpu_ep_fallback', '1')
    sess = ort.InferenceSession(str(path), sess_options=so, providers=['DmlExecutionProvider'])
    sess.disable_fallback()
    x = sample.numpy() if not isinstance(sample, tuple) else sample[0].numpy()
    feed = {'x': x}
    if isinstance(sample, tuple):
        feed['q'] = sample[1].numpy()
    sess.run(None, feed)
    t = time.perf_counter()
    y = sess.run(None, feed)
    return time.perf_counter() - t, y


def main():
    graphs = ROOT / 'work' / 'onnx'
    graphs.mkdir(parents=True, exist_ok=True)
    net = build()
    results = {}

    cases = []
    # individual operator types that appear in g_s
    cases.append(('conv2d_3x3', nn.Conv2d(320, 320, 3, 1, 1), torch.randn(1, 320, 144, 240)))
    cases.append(('convtranspose2d_2x2', nn.ConvTranspose2d(320, 384, 2, 2),
                  torch.randn(1, 320, 144, 240)))
    cases.append(('convtranspose2d_4x4', nn.ConvTranspose2d(96, 3, kernel_size=4, stride=2, padding=1),
                  torch.randn(1, 96, 1152, 1920)))
    cases.append(('conv1x1', nn.Conv2d(320, 320, 1), torch.randn(1, 320, 144, 240)))
    cases.append(('dwconv3x3', nn.Conv2d(320, 320, 3, 1, 1, groups=320),
                  torch.randn(1, 320, 144, 240)))

    for name, mod, sample in cases:
        mod = mod.eval()
        with torch.inference_mode():
            for _ in range(1):
                ref = mod(sample)
            t = time.perf_counter()
            mod(sample)
            cpu_s = time.perf_counter() - t
        try:
            dml_s, y = try_dml(name, mod, sample, graphs)
            got = y[0]
            err = float(np.abs(got.astype(np.float32) - ref.numpy()).max())
            print(f'{name:<22} CPU {cpu_s*1000:8.1f} ms  DML {dml_s*1000:8.1f} ms  '
                  f'speedup {cpu_s/dml_s:5.2f}x  maxerr {err:.2e}', flush=True)
            results[name] = dict(cpu_s=round(cpu_s, 4), dml_s=round(dml_s, 4),
                                  speedup=round(cpu_s / dml_s, 2), maxerr=err)
        except Exception as e:
            print(f'{name:<22} CPU {cpu_s*1000:8.1f} ms  DML FAILED: '
                  f'{type(e).__name__}: {str(e)[:110]}', flush=True)
            results[name] = dict(cpu_s=round(cpu_s, 4), error=f'{type(e).__name__}: {str(e)[:150]}')

    # the PConvRB block (what most of g_s is made of)
    from src.layers.res_blk import PConvRB
    blk = PConvRB(384).eval()
    sample = torch.randn(1, 384, 144, 240)
    with torch.inference_mode():
        for _ in range(1):
            ref = blk(sample)
        t = time.perf_counter()
        blk(sample)
        cpu_s = time.perf_counter() - t
    try:
        dml_s, y = try_dml('pconvrb', blk, sample, graphs)
        err = float(np.abs(y[0].astype(np.float32) - ref.numpy()).max())
        print(f'{"pconvrb":<22} CPU {cpu_s*1000:8.1f} ms  DML {dml_s*1000:8.1f} ms  '
              f'speedup {cpu_s/dml_s:5.2f}x  maxerr {err:.2e}', flush=True)
        results['pconvrb'] = dict(cpu_s=round(cpu_s, 4), dml_s=round(dml_s, 4),
                                  speedup=round(cpu_s / dml_s, 2), maxerr=err)
    except Exception as e:
        print(f'{"pconvrb":<22} DML FAILED: {type(e).__name__}: {str(e)[:140]}', flush=True)
        results['pconvrb'] = dict(cpu_s=round(cpu_s, 4),
                                  error=f'{type(e).__name__}: {str(e)[:150]}')

    (ROOT / 'work' / 'dml-ops.json').write_text(json.dumps(results, indent=2))
    print('\n-> work/dml-ops.json')


if __name__ == '__main__':
    main()
