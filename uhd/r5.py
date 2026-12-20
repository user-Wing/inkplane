"""R5 restoration for 3840x2160 10-bit 4:2:0 tiles."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np


@lru_cache(maxsize=2)
def _model(cpu):
    import onnxruntime as ort

    model = Path(__file__).with_suffix(".onnx").read_bytes()
    if sha256(model).hexdigest() != "e5206423a8a8bff308875ccd34bac969ddf8c6e3e15e0f6af42f2713af83d71a":
        raise ValueError("Unexpected R5 model")
    opts = ort.SessionOptions()
    opts.enable_mem_pattern = False
    opts.intra_op_num_threads = 4
    providers = ["CPUExecutionProvider"]
    if not cpu and "DmlExecutionProvider" in ort.get_available_providers():
        providers.insert(0, "DmlExecutionProvider")
    return ort.InferenceSession(model, opts, providers=providers)


def restore(raw, q, cpu=False, devices=None):
    net = _model(cpu)
    if devices is not None and "DmlExecutionProvider" in net.get_providers():
        devices.add("directml")
    src = np.frombuffer(raw, "<u2").astype(np.float32)
    y = src[:3840*2160].reshape(1, 1, 2160, 3840)
    uv = src[3840*2160:].reshape(1, 2, 1080, 1920)
    scale = np.full((1, 1, 1, 1), max(2, min(20, q / 8)), np.float32)
    result = np.empty_like(src, dtype="<u2")
    out_y = result[:3840*2160].reshape(2160, 3840)
    out_uv = result[3840*2160:].reshape(2, 1080, 1920)
    bound = max(4, q // 2)
    # Keep the original 8-pixel phase and 24 chroma rows of context.
    for j in range(0, 1080, 216):
        k, end = max(0, j-24), j+216
        pred, = net.run(None, {"y": y[:, :, 2*k:2*(end+24)], "uv": uv[:, :, k:end+24], "s": scale})
        delta = pred[0, :, j-k:end-k].clip(-bound, bound)
        dy = delta[:4].reshape(2, 2, 216, 1920).transpose(2, 0, 3, 1).reshape(432, 3840)
        out_y[2*j:2*end] = np.rint(y[0, 0, 2*j:2*end] + dy).clip(0, 1023)
        out_uv[:, j:end] = np.rint(uv[0, :, j:end] + delta[4:]).clip(0, 1023)
    return result.tobytes()
