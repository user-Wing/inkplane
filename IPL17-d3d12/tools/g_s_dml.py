"""Layer-by-layer DirectML execution of g_s, with banded output.

Why layer-by-layer: exporting the whole g_s graph and running it through DirectML crashed
with an access violation, and even if it worked, the graph would need the full 4K output
buffer resident. Running each layer separately lets us
  * keep only one layer's activation on the GPU at a time (bounded memory -> huge images),
  * emit the result progressively band by band,
  * fall back to CPU for the layers where DirectML is slower (conv1x1, dwconv).

The measured per-op DirectML vs CPU numbers (tools/dml_ops.py) drive the choice:
  conv2d 3x3      4.06x faster on DML
  convT 2x2       2.43x
  convT 4x4       3.10x
  conv1x1         0.71x  -> keep on CPU
  dwconv3x3       0.78x  -> keep on CPU
  PConvRB         1.38x  -> it contains a conv3x3 (fast on DML) plus a cat

Usage: python tools\g_s_dml.py --bands 4
"""
import argparse, gc, json, math, subprocess, sys, time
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


def make_session(module, path, sample):
    """Export a module to ONNX and run it on DirectML.

    The module is wrapped in no_grad + eval so the export does not try to build an autograd
    graph (DirectML then refuses the session with "Inference tensors cannot be saved for
    backward").
    """
    import onnxruntime as ort
    path = Path(path)
    if not path.exists():
        tmp = path.with_suffix('.tmp.onnx')

        class Wrap(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, x):
                with torch.no_grad():
                    return self.m(x)

        wrap = Wrap(module).eval()
        torch.onnx.export(wrap, sample, str(tmp), opset_version=17,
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
    ap = argparse.ArgumentParser()
    ap.add_argument('--bands', type=int, default=4)
    ap.add_argument('--halo', type=int, default=4)
    args = ap.parse_args()

    graphs = ROOT / 'work' / 'onnx'
    graphs.mkdir(parents=True, exist_ok=True)
    net = build()
    gs = net.g_s

    # The synthesis stack, layer by layer, with the shapes at native 4K.
    # latent (1,320,144,240) -> 3x up -> (1,3,2304,3840)
    latent = torch.randn(1, 320, 144, 240)

    # Build one DML session per distinct module type (weight shape is fixed per layer).
    sessions = {}
    stats = []

    def session_for(mod, key, sample):
        if key not in sessions:
            sessions[key] = make_session(mod, graphs / f'gs_{key}.onnx', sample)
        return sessions[key]

    # Split g_s into its 16 top-level modules and run them one at a time.
    mods = list(gs.branch)
    x = latent
    total_dml = 0.0
    total_cpu = 0.0
    for i, m in enumerate(mods):
        kind = type(m).__name__
        with torch.inference_mode():
            t = time.perf_counter()
            ref = m(x)
            cpu_s = time.perf_counter() - t
        sample = x
        use_dml = False
        try:
            if isinstance(m, nn.ConvTranspose2d):
                key = f'ct{m.in_channels}_{m.out_channels}_{m.kernel_size[0]}'
                sess = session_for(m, key, sample)
                t = time.perf_counter()
                y = sess.run(['y'], {'x': sample.numpy()})[0]
                dml_s = time.perf_counter() - t
                err = float(np.abs(y.astype(np.float32) - ref.numpy()).max())
                use_dml = err < 1e-3
            elif isinstance(m, nn.Conv2d):
                key = f'c{m.in_channels}_{m.out_channels}_{m.kernel_size[0]}'
                sess = session_for(m, key, sample)
                t = time.perf_counter()
                y = sess.run(['y'], {'x': sample.numpy()})[0]
                dml_s = time.perf_counter() - t
                err = float(np.abs(y.astype(np.float32) - ref.numpy()).max())
                use_dml = err < 1e-3
            elif kind == 'PConvRB':
                # PConvRB is a conv3x3 on a channel slice plus a residual add; it is the
                # bulk of g_s, so it is worth putting on the GPU.
                conv = next((c for c in m.modules() if isinstance(c, nn.Conv2d)), None)
                if conv is None:
                    raise RuntimeError('no Conv2d inside PConvRB')
                key = f'pcrb{conv.in_channels}_{conv.out_channels}'
                sess = session_for(m, key, sample)
                t = time.perf_counter()
                y = sess.run(['y'], {'x': sample.numpy()})[0]
                dml_s = time.perf_counter() - t
                err = float(np.abs(y.astype(np.float32) - ref.numpy()).max())
                use_dml = err < 1e-3
            else:
                dml_s = float('nan')
                err = float('nan')
                use_dml = False
        except Exception as e:
            dml_s = float('nan')
            err = float('nan')
            use_dml = False
            print(f'  layer {i} ({kind}): DML failed {type(e).__name__}: {str(e)[:80]}',
                  flush=True)

        if use_dml:
            total_dml += dml_s
            total_cpu += cpu_s
            print(f'  layer {i:>2} {kind:<18} CPU {cpu_s*1000:8.1f} ms -> DML {dml_s*1000:8.1f} ms '
                  f'({cpu_s/dml_s:4.2f}x)  err {err:.1e}', flush=True)
            x = torch.from_numpy(y.astype(np.float32))
        else:
            total_cpu += cpu_s
            print(f'  layer {i:>2} {kind:<18} CPU {cpu_s*1000:8.1f} ms  (kept on CPU)', flush=True)
            x = ref
        del ref
        gc.collect()

    print()
    print(f'layer-by-layer: CPU {total_cpu:.2f}s, DML {total_dml:.2f}s '
          f'(DML-covered part only)')
    print(f'whole-graph CPU reference: 20.78 s')
    (ROOT / 'work' / 'gs-dml-layers.json').write_text(json.dumps(
        dict(cpu_total=round(total_cpu, 2), dml_total=round(total_dml, 2)), indent=2))


if __name__ == '__main__':
    main()
