"""R5 restoration for 3840x2160 10-bit 4:2:0 tiles."""
import atexit
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import mmap
from pathlib import Path
import subprocess
from threading import Lock, local
from uuid import uuid4

import numpy as np

from . import BUILD, FRAME, _environment


def _weights(fp16=False):
    if fp16:
        path = Path(__file__).with_name("r5-fp16.onnx")
        digest = "4e834fdf24793caa8923781c06b2ae8c50bad4575d348dff9ff1c91460a4ae39"
    else:
        path = Path(__file__).with_suffix(".onnx")
        digest = "e5206423a8a8bff308875ccd34bac969ddf8c6e3e15e0f6af42f2713af83d71a"
    model = path.read_bytes()
    if sha256(model).hexdigest() != digest:
        raise ValueError("Unexpected R5 model")
    return model


@lru_cache(maxsize=2)
def _model(cpu):
    import onnxruntime as ort

    model = _weights()
    opts = ort.SessionOptions()
    opts.enable_mem_pattern = False
    opts.intra_op_num_threads = 4
    providers = ["CPUExecutionProvider"]
    if not cpu and "DmlExecutionProvider" in ort.get_available_providers():
        providers.insert(0, "DmlExecutionProvider")
    return ort.InferenceSession(model, opts, providers=providers)


_native_lock = Lock()
_gpu_lock = Lock()
_buffers = local()
_sessions = {}
_worker = None


def _stop_worker():
    global _worker
    if _worker is not None:
        _worker.stdin.close()
        _worker.wait()
        _worker.stdout.close()
        _worker = None


def _decode(workers, size, tag):
    global _worker
    if _worker is None:
        _worker = subprocess.Popen([BUILD / "ipl-pipe.exe", "dec-r5"], env=_environment(),
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
    # Only the header crosses the pipe. A bad packet exits the isolated
    # worker without publishing a frame. The next request starts clean.
    try:
        _worker.stdin.write(f"{workers} {size} {tag}\n".encode("ascii"))
        if _worker.stdout.read(1) != b"1":
            raise ValueError("Invalid native R5 payload")
    except (OSError, ValueError):
        _stop_worker()
        raise


def _gpu(infer, fp16=False, *, fused=False):
    from importlib.util import find_spec

    dml = ort = model = None
    try:
        dll = ct.WinDLL(str(BUILD / "ipl-r5.dll"))
        if infer:
            package = find_spec("onnxruntime")
            if not package:
                return None
            capi = Path(package.origin).parent / "capi"
            dml = ct.WinDLL(str(capi / "DirectML.dll"))
            ort = ct.WinDLL(str(capi / "onnxruntime.dll"))
            if fused:
                model = Path(__file__).with_name("fused.onnx").read_bytes()
                if sha256(model).hexdigest() != "6c7d86c54d015a141d0b8b4fb96fb010d8f7601bfff8cd7c01a2507d96bf5b66":
                    raise ValueError("Unexpected fusion model")
            else:
                model = _weights(fp16)
    except OSError:
        return None
    ptr = ct.c_void_p
    dll.r5Create.argtypes = (ptr, ptr, ct.c_char_p, ct.c_size_t)
    dll.r5Create.restype = ptr
    dll.r5Run.argtypes = (ptr, ptr, ct.c_int, ptr)
    dll.r5Destroy.argtypes = (ptr,)
    dll.r5Destroy.restype = None
    handle = dll.r5Create(ort and ort._handle, dml and dml._handle, model, len(model) if infer else 0)
    if handle:
        return dll, handle, ort, dml


@atexit.register
def _close():
    _stop_worker()
    for gpu in _sessions.values():
        if gpu:
            gpu[0].r5Destroy(gpu[1])


def restore_gpu(packet, workers, q, devices, fp16=False):
    if not (BUILD / "ipl-r5.dll").is_file():
        return None
    from concurrent.futures import ThreadPoolExecutor

    # Per-caller storage lets the native worker fill the next tile while
    # the previous one is on the GPU. Reuse the mapping across hot calls.
    size = max(len(packet), FRAME + 384 * 4)
    if not hasattr(_buffers, "raw") or len(_buffers.raw) < size:
        tag = "IPL-R5-" + uuid4().hex
        _buffers.raw = mmap.mmap(-1, size, tagname=tag)
        _buffers.tag = tag
    raw = _buffers.raw
    raw[:len(packet)] = packet
    key = (bool(q), fp16)
    with _native_lock:
        if key not in _sessions:
            with ThreadPoolExecutor(1) as pool:
                task = pool.submit(_decode, workers, len(packet), _buffers.tag)
                with _gpu_lock:
                    _sessions[key] = _gpu(*key)
                task.result()
        elif _sessions[key] is not None:
            _decode(workers, len(packet), _buffers.tag)
        else:
            return None
    if np.frombuffer(raw, "<u2", FRAME // 2).max() > 1023:
        raise ValueError("Invalid R5 input")
    with _gpu_lock:
        gpu = _sessions[key]
        if gpu is None:
            return None
        dll, handle, _, _ = gpu
        # r5Run completes the upload before writing the readback.
        addr = ct.addressof(ct.c_char.from_buffer(raw))
        if not dll.r5Run(handle, addr, q, addr):
            dll.r5Destroy(handle)
            _sessions[key] = None
            return None
    if devices is not None:
        devices.add("d3d12")
        if q:
            devices.add("directml")
        if fp16:
            devices.add("fp16")
    return raw[:FRAME]


def restore_fused(raw, devices=None):
    """The fourth-generation dual predictor uses its own weights and fixed Q=128."""
    if len(raw) != FRAME:
        raise ValueError("Expected one UHD YUV420P10 frame")
    with _gpu_lock:
        if "fused" not in _sessions:
            _sessions["fused"] = _gpu(True, fused=True)
        gpu = _sessions["fused"]
        if not gpu:
            return None
        dll, handle, _, _ = gpu
        result = ct.create_string_buffer(FRAME)
        if not dll.r5Run(handle, ct.c_char_p(raw), 128, result):
            raise RuntimeError("DirectML fusion restoration failed")
        if devices is not None:
            devices.update(("d3d12", "directml"))
        return result.raw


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
