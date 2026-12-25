"""Native 3840x2160 10-bit 4:2:0 payloads. The enclosing image supplies the preset."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from . import bias, lift
from .policy import COMMON, COLOR_TUNES, color_policy

BUILD = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[1] / "build"
NUMBERED = ("preset2", "preset3", "preset4", "preset5", "preset6", "preset7")
PRESETS = ("p1-ties", "p2-mix", "p2-pipe", "p2-fast", "p2-vote", "p2-fine", *NUMBERED, "p1-color", "p1-pure")
FRAME = 3840 * 2160 * 3


def _environment():
    return {k: v for k, v in os.environ.items() if not k.upper().startswith(("INK_", "INKPLANE_", "IPC1_"))}


def _run(work, name, *args, options=None, stdin=None):
    env = _environment()
    env.update(options or {})
    return subprocess.check_output([BUILD / ("ipl-" + name + ".exe"), *map(str, args)],
                                   input=stdin, cwd=work, env=env)


def _pipe_options(preset, source=None):
    variant = preset.removesuffix("-template")
    use_template = variant != preset
    if variant in ("p2-smooth", "p2-region", "p2-copy"):
        preset = "preset2"
    opts = dict(COMMON, INKPLANE_SPEED_UV_GRID="2", INKPLANE_SPEED_BUDGET="4",
                INK_X_REFINE="0", INK_X_REVERSE_QUANT="3", INK_X_PART="1",
                INK_P2_PATCH="1", INK_P2_FINISH="1", INK_P2_ENTROPY="1",
                INK_LINE_UV_Q="145", INK_X_MASK=str(int(COMMON["INK_X_MASK"]) & ~0xe000),
                INK_ROUTE="1091", INK_WIDE_BANK="2", INK_PRICE="1", INK_FINISH="9",
                INK_FINE_UV="4", INK_UNDO="1", INK_EOB="1", INK_PERIOD="2",
                INK_PHASE_UV="2", INK_FINE_GUARD="18", INK_SHAPE_Q="1")
    # Opt-in AV2-style intra edge filter on the traditional luma stream (profile 6 /
    # header version 16).  Off unless the caller exports INK_X_EEF=1.
    opts["INK_X_EEF"] = os.environ.get("INK_X_EEF", "0")
    if preset == "p2-pipe":
        opts.update(INK_MODELS="10", INK_TAPE="1", INK_FUSED="1")
    if preset in ("p2-fine", "fine-r5"):
        opts.update(INK_ROUTE="1089", INK_TAPE="1", INK_FUSED="1", INK_X_LAMBDA_Y="36",
                    INK_LINE_DZ="65", INK_LINE_Y="6", INK_LINE_UV_Q="122", INK_X_FILTER_GRAD="0",
                    INK_X_REFINE="1")
        if preset == "fine-r5":
            opts["INK_X_MASK"] = COMMON["INK_X_MASK"]
    if preset in ("p2-fast", "p2-vote", *NUMBERED):
        mode = {"p2-fast": "1", "p2-vote": "2", "preset4": "1", "preset6": "1", "preset7": "1"}
        opts.update(INK_P2_FAST=mode.get(preset, "4"), INK_TAPE="1", INK_FUSED="1",
                    INK_LINE_DZ="66", INK_LINE_Y="-2", INK_LINE_UV_Q="125", INK_X_LAMBDA_Y="45",
                    INK_X_FILTER_GRAD="0", INKPLANE_SPEED_BUDGET="5", INK_P3_PRUNE="1",
                    INK_P3_LINE="1", INK_X_PART="0", INK_X_REVERSE_QUANT="0", INK_P2_ENTROPY="0")
    if preset == "preset3":
        opts.update(INK_TIES="16", INK_X_LAMBDA_Y="36", INK_GPU_SEARCH="2", INK_DEFER_VOTES="1")
    sift = preset == "preset2"
    if preset in ("preset5", "preset6", "preset7"):
        y = np.memmap(source, "<i2", "r", shape=(2160, 3840))
        p = y[3::16, 3::16]
        dx, dy = y[3::16, 4::16] - p, y[4::16, 3::16] - p
        if preset == "preset7":
            sift = not 3 <= np.abs(y[4::16, 4::16] - p - dx - dy).mean() < 10
            opts.update(INK_GPU_SEARCH="6")
        elif p.max() - p.min() >= 512 and np.count_nonzero(np.abs(dx) + np.abs(dy) > 32) * 1000 <= p.size:
            # Broad smooth ramps need transform precision and very few line fits.
            opts.update(INK_P2_FAST="4", INK_X_LAMBDA_Y="30", INK_X_PART="1", INK_DEFER_VOTES="1",
                        INK_LINE_UV_Q="150", INK_LINE_Y="-256", INK_TIES="512", INK_FINISH="3")
        else:
            opts.update(INK_GPU_SEARCH="6", INK_TIES="772")
            if preset == "preset5":
                opts["INK_DEFER_VOTES"] = "1"
    if sift:
        opts.update(INK_P2_FAST="3" if preset == "preset2" else "1", INK_SIFT_16="1",
                    INK_ROUTE="1089", INK_LINE_DZ="65", INK_X_LAMBDA_Y="36", INK_LINE_Y="6",
                    INK_LINE_UV_Q="122", INK_X_REFINE="1", INK_X_PART="1",
                    INK_X_REVERSE_QUANT="3", INKPLANE_SPEED_BUDGET="4")
    if variant == "p2-smooth":
        # Bit 64 of INK_ROUTE can turn line fits back on inside tuneRegion.
        opts.update(INK_LINE_Y="-256", INK_LINE_U="-256", INK_LINE_V="-256",
                    INK_ROUTE="1025", INK_FINISH="3", INK_PERIOD="0", INK_SIFT_16="0")
    if variant in ("p2-region", "p2-copy"):
        mask = COMMON["INK_X_MASK"] if variant == "p2-copy" else opts["INK_X_MASK"]
        # The wide transform bank cannot use per-block Q.
        opts.update(INK_X_MASK=str(int(mask) | (1 << 22)), INK_WIDE_BANK="0",
                    INK_X_REGIONAL="1", INK_X_AQ="5", INK_X_EDGE_RD="192")
        if use_template:
            opts["INKPLANE_SPEED_BUDGET"] = "2"
    return opts


def _pipe(work, q, preset, device, size=None):
    edge_template = preset == "edge-template"
    templates = preset == "fine-template" or edge_template
    if templates:
        preset = "fine-r5"
    opts = _pipe_options(preset, work / "source")
    if preset.removesuffix("-template") in ("p2-smooth", "p2-region", "p2-copy"):
        preset = "preset2"
    if templates:
        # Budget 4 prunes template prediction before the block search.
        opts["INKPLANE_SPEED_BUDGET"] = "2"
        if edge_template:
            opts["INK_X_EDGE_RD"] = "192"
    if device == "auto":
        devices = ("d3d12-linalg", "d3d12", "vulkan", "d3d11", "cpu")
    else:
        devices = (device,)
    w, h = size if size is not None else (3840, 2160)
    if size is not None:
        # Native P2 fast/finish paths are 4K-only; tile encodes use the core P2 path.
        opts["INK_P2_FINISH"] = "0"
    row = f"{w} {h} {q} 4 2 p2 source packet -\n".encode()
    for backend in devices:
        matrix = "1" if backend == "d3d12-linalg" else "0"
        api = "d3d12" if matrix == "1" else backend
        pipe = "0" if size is not None else "2" if device == "auto" or (preset in ("p2-fast", "p2-vote", "p2-fine", "fine-r5", *NUMBERED) and matrix == "1") else "1"
        opts.update(INK_D3D12_LINALG=matrix, INK_X_MATRIX_MRL=matrix, INK_PIPE=pipe)
        try:
            profile = json.loads(_run(work, "pipe", "batch-fine", api, "-", options=opts, stdin=row))
            packet = (work / "packet").read_bytes()
            info = dict(device=backend, cuda=profile.get("cuda"))
            if "jobs" in profile:
                info.update(step_used=sum(j["step_used"] for j in profile["jobs"]),
                            step_fits=sum(j["step_fits"] for j in profile["jobs"]),
                            period=profile.get("period"), ending=profile.get("ending"))
            if preset == "p2-vote":
                info["sign_model"] = packet[4] if packet[:4] == b"IPW2" else 0
            if preset in NUMBERED or preset == "fine-r5":
                info["gradient"] = opts.get("INK_TIES") == "512"
                # IPP2 restores the original screen phase after decoding its residual.
                if size is None and q > 8 and not profile.get("period"):
                    packet = b"IPR5" + q.to_bytes(2, "little") + packet
            return packet, info
        except subprocess.CalledProcessError:
            if backend == devices[-1]:
                raise


def _p1_post(work, q, device, opts, source, engine):
    commands = {"cpu": "enc-fine", "d3d11": "enc-fine-d3d11", "d3d12": "enc-fine-d3d12"}
    if device != "auto" and device not in commands:
        raise ValueError("P1 supports auto, d3d12, d3d11 or cpu")
    order = ("d3d12", "d3d11", "cpu")
    devices = order if device == "auto" else (device,)
    for backend in devices:
        try:
            _run(work, engine, commands[backend], 3840, 2160, q, 1, 1, "p2",
                 source, "base", "-", options=opts)
            break
        except subprocess.CalledProcessError:
            if backend == devices[-1]:
                raise
    _run(work, engine, "recode-coeffs", 1, 25, "base", "cdf", "rec")
    _run(work, engine, "retune-post", 1, 285605888, 80, 14, "cdf", source, "post", "rec")
    return backend


def _ibc(work, q, device):
    # One grid keeps copy predictors alive across the usual P2 tile boundaries.
    opts = dict(COMMON, INK_X_SURFACE="3", INK_FIELD_LIMIT="256", INK_FIELD_MASK="31",
                INK_LINE_UV_Q="145", INK_X_PART="1", INK_X_REVERSE_QUANT="3",
                INK_LINE_Y="6", INK_LINE_DZ="65", INK_X_EDGE_RD="192", INK_X_LAMBDA_Y="36")
    backend = _p1_post(work, q, device, opts, "source", "pipe")
    _run(work, "pipe", "compact-header", "post", "short")
    packet = (work / "short").read_bytes()
    if packet[:4] != b"ICRE":
        raise ValueError("Unexpected P1 field format")
    packet = b"ICRH" + packet[4:]
    (work / "short").write_bytes(packet)
    _run(work, "pipe", "color-mix", "short", "mixed")
    return min(packet, (work / "mixed").read_bytes(), key=len), dict(device=backend, field_mask=31)


def _color(work, q, device, smooth=False):
    opts = dict(COMMON, INK_X_SURFACE="3", INK_FIELD_LIMIT="256", INK_FIELD_MASK="31",
                INK_LINE_UV_Q="145" if q > 10 else "115")
    if smooth:
        opts.update(INK_LINE_Y="-256", INK_LINE_U="-256", INK_LINE_V="-256")
    backend = _p1_post(work, q, device, opts, "source", "pipe")
    _run(work, "pipe", "compact-header", "post", "short")
    packet = (work / "short").read_bytes()
    for mode in (34, 36):
        _run(work, "pipe", "recode-coeffs", 1, mode, "post" if mode == 34 else "short", "alt", "rec")
        _run(work, "pipe", "compact-header", "alt", "short")
        packet = min(packet, (work / "short").read_bytes(), key=len)
        if mode == 34:
            (work / "short").write_bytes(packet)
    if packet[:4] != b"ICRE":
        raise ValueError("Unexpected P1 color format")
    return b"ICRH" + packet[4:], dict(device=backend, field_mask=31)


def _ties(work, q, device, *, pure=False, direct=False, sparse_chroma=False):
    policy = color_policy((work / "source").read_bytes(), 3840, 2160)
    opts = dict(COMMON, INK_X_SURFACE="3", INK_FIELD_LIMIT="256", INK_FIELD_MASK="31",
                INK_X_REVERSE_QUANT="3")
    opts.update(COLOR_TUNES.get(policy, {}))
    if policy == "angle":
        del opts["INK_X_REVERSE_QUANT"]
    opts.update(INK_LINE_UV_Q="170", INK_X_LAMBDA_Y="28", INK_X_LAMBDA_UV="52", INK_X_PART="1",
                INK_TOP_DIR="2", INK_POOL="2", INK_DEEP="5", INK_BLOCK_TOOLS="4615", INK_TIE_GUARD="1")
    if pure:
        opts.update(INK_LINE_UV_Q="95", INK_X_REGIONAL="1", INK_X_AQ="5", INK_POOL="3",
                    INK_X_LAMBDA_UV="44")
    if sparse_chroma:
        opts.update(INK_LINE_UV_Q="180", INK_X_LAMBDA_UV="90")
    if "INK_X_AQ" in opts:
        opts["INK_X_MASK"] = str(int(opts["INK_X_MASK"]) | (1 << 22))
    header = b"" if direct else lift.prepare(work / "source", work / "lift")
    backend = _p1_post(work, q, device, opts, "lift" if header else "source", "ties")
    _run(work, "ties", "recode-coeffs", 1, 39, "post", "phase", "rec")
    _run(work, "ties", "compact-header", "phase", "short")
    packet = (work / "short").read_bytes()
    if packet[:4] != b"ICRE":
        raise ValueError("Unexpected P1 entropy format")
    packet = b"ICRH" + packet[4:]
    (work / "short").write_bytes(packet)
    _run(work, "ties", "color-mix", "short", "mixed")
    inner = b"IMH3" + min(packet, (work / "mixed").read_bytes(), key=len)
    _restore(work, header + inner, 1)
    _run(work, "edge", "decoded", "source", 0, "params")
    coeff = (work / "params").read_bytes()
    return b"IER1" + bytes(28) + coeff[28:] + header + inner, dict(device=backend, policy=policy)


def _restore(work, packet, workers, *, before_r5=False):
    inner, radius, coeff, mask = lift.inspect_packet(packet)
    if inner[:4] != b"IMH3" or inner[4:8] not in (b"ICRH", b"ICRP"):
        raise ValueError("Invalid P1 payload")
    if before_r5:
        # ICRH and ICRP are the finish-3 variants of ICRE and ICRM.
        inner = inner[:7] + bytes([inner[7]-3]) + inner[8:]
    (work / "inner").write_bytes(inner)
    _run(work, "ties", "dec", workers, "inner", "decoded")
    if radius:
        image = lift.read(work / "decoded")
        (work / "decoded").write_bytes(lift.apply(image, lift.bias(image, radius, coeff), mask, 1))


def encode(source, q, preset, device="auto", size=None):
    if size is None:
        if preset not in (*PRESETS, "fine-r5", "fine-template", "edge-template", "p1-direct", "p1-ibc",
                          "p1-chroma", "p1-smooth", "p2-smooth", "p2-region", "p2-copy", "p2-region-template",
                          "p2-copy-template") or not 1 <= q <= 512 or source.stat().st_size != FRAME:
            raise ValueError("Expected a UHD preset, Q in 1..512 and one yuv420p10le frame")
        tile_size = None
    else:
        w, h = map(int, size)
        if (preset not in ("preset2", "p2-smooth", "p2-region", "p2-copy") or not 1 <= q <= 512
                or w <= 0 or h <= 0 or w % 2 or h % 2 or source.stat().st_size != w * h * 3):
            raise ValueError("Expected a P2 preset, Q in 1..512 and one yuv420p10le tile with size=(w,h)")
        tile_size = (w, h)
    data = source.read_bytes()
    if np.frombuffer(data, "<u2").max() > 1023:
        raise ValueError("10-bit sample out of range")
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "source").write_bytes(data)
        if preset in ("p1-color", "p1-smooth"):
            return _color(work, q, device, smooth=preset == "p1-smooth")
        if preset == "p1-ibc":
            return _ibc(work, q, device)
        if preset == "p1-chroma":
            return _ties(work, q, device, pure=True, sparse_chroma=True)
        if preset in ("p1-ties", "p1-pure", "p1-direct"):
            return _ties(work, q, device, pure=preset == "p1-pure", direct=preset == "p1-direct")
        return _pipe(work, q, preset, device, tile_size)


def decode(packet, workers=None, *, cpu=False, devices=None, r5_fp16=False, size=None):
    expected = FRAME
    if size is not None:
        w, h = map(int, size)
        if w <= 0 or h <= 0 or w % 2 or h % 2:
            raise ValueError("Expected decode size=(even_width,even_height)")
        expected = w * h * 3
    if workers is None:
        # Four Y, U and V tiles can advance concurrently in the native worker.
        offset = 6 if packet[:4] == b"IPR5" else 0
        tiled = packet[offset:offset + 5] == b"IPW2\x09"
        workers = 12 if tiled and not cpu and (os.cpu_count() or 1) >= 12 else 4
    if not 1 <= workers <= 32 or not 8 <= len(packet) <= 256 << 20:
        raise ValueError("Invalid packet size or worker count")
    if packet[:4] == b"IDB1":
        end = 8 + int.from_bytes(packet[4:8], "little")
        if packet[end:end+4] not in (b"IRP5", b"IPR5"):
            raise ValueError("Invalid R5 bias payload")
        raw = decode(packet[end:], workers, cpu=cpu, devices=devices, r5_fp16=r5_fp16)
        return bias.apply(np.frombuffer(raw, "<i2"), packet[8:end]).tobytes()
    data = None
    if packet[:4] == b"IPR5":
        from .r5 import restore_gpu
        q, body = int.from_bytes(packet[4:6], "little"), packet[6:]
        offset = 5 if body[:4] in (b"IPE1", b"IPW2") else 0
        pre, body = body[:offset], body[offset:]
        if body[:4] == b"IPF1":
            body = body[5:]
        if not 9 <= q <= 512 or body[:4] not in (b"ICRJ", b"ICRK", b"ICRT"):
            raise ValueError("Invalid R5 payload")
        inner = pre + b"IPF1\0" + body
        if not cpu:
            data = restore_gpu(inner, workers, q, devices, r5_fp16)
            if data is None and r5_fp16:
                data = restore_gpu(inner, workers, q, devices)
    elif not cpu and packet[:4] == b"IPW2" and packet[5:10] == b"IPF1\0":
        # Native IPW2 with finish explicitly off needs only the integer patch.
        from .r5 import restore_gpu
        data = restore_gpu(packet, workers, 0, devices)
    if data is None:
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            if packet[:4] == b"IER1":
                _restore(work, packet[60:], workers)
                (work / "params").write_bytes(packet[4:60])
                _run(work, "edge", "decoded", "params", "output")
            elif packet[:4] in (b"IPR5", b"IRP5"):
                if packet[:4] == b"IRP5":
                    q, body = int.from_bytes(packet[4:6], "little"), packet[6:]
                    if not 9 <= q <= 512:
                        raise ValueError("Invalid P1 restoration step")
                    if body[:4] in (b"ICRH", b"ICRP"):
                        base = decode(body[:3]+bytes([body[3]-3])+body[4:], workers, cpu=True)
                    else:
                        _restore(work, body, workers, before_r5=True)
                        base = (work / "decoded").read_bytes()
                else:
                    base = decode(inner, workers, cpu=True)
                from .r5 import restore
                (work / "restored").write_bytes(restore(base, q, cpu, devices))
                _run(work, "pipe", "finish-r5", "restored", "output")
            else:
                (work / "packet").write_bytes(packet)
                _run(work, "pipe", "dec", workers, "packet", "output")
            data = (work / "output").read_bytes()
    if len(data) != expected or np.frombuffer(data, "<u2").max() > 1023:
        raise ValueError("Invalid reconstructed frame")
    if devices is not None:
        devices.add("cpu")
    return data
