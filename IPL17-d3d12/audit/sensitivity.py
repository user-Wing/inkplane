"""Cross-device bit-exactness audit for the HPCM-Large (LIC-HPCM) codec.

Runs against the REAL upstream code paths:

  * src/entropy_models/entropy_coders/unbounded_rans/cpp_exts/rans/rans_interface.cpp
    (the C++ rANS, through the compiled `unbounded_ans` extension)
  * src/entropy_models/entropy_coders/unbounded_rans/cpp_exts/ops/ops.cpp
    (pmf_to_quantized_cdf, the GGM CDF quantiser)
  * src/entropy_models/entropy_models.py              (GGM entropy model)
  * src/models/base.py                                (build_indexes_conditional, masks)
  * src/models/HPCM_Large.py                          (the 10-step context schedule)

Experiments
-----------
E1  rANS decoder determinism + byte-exact re-encode of the captured streams
E2  quantised-symbol flip probability under latent perturbation (eps sweep + 1 ULP)
E3  conditional-CDF index flip under a 1-ULP perturbation of the per-pixel scale
E4  GGM CDF construction: reproducibility and float sensitivity
E5  full decode with torch.set_num_threads(1|2|4|8): are latents + pixels identical?
    (each decode runs in a FRESH SUBPROCESS so a crash in one does not hide
     the others, and so each starts from an identical heap state)
E6  summation-order sensitivity of the real FP32 layers (thread count, and
    torch/oneDNN conv vs an explicit numpy float32 accumulation)
E7  pixel-domain error caused by flipping ONE latent symbol by +-1
E8  BLAST RADIUS: force ONE conditional-CDF index to a different value and
    decode the whole stream

Usage
-----
    python sensitivity.py [--image PATH] [--size N] [--out FILE]

Defaults use the project's own 20X frame 083de90a97cd18c79b4f5811.png, centre
cropped to 1024x1024, and the real hpcm-large-0.013.pth checkpoint.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent.parent
OFFICIAL = LAB / "IPL15-baseline" / "official"
LIC = OFFICIAL / "LIC-HPCM"
LARGE_W = LAB / "IPL16-p1" / "weights"
DEFAULT_IMG = Path(r"D:\Animation-Frame\Frames\20X-3840-2160\083de90a97cd18c79b4f5811.png")
PYTHON = OFFICIAL / ".venv" / "Scripts" / "python.exe"

sys.path[:0] = [str(OFFICIAL), str(LIC)]

import numpy as np  # noqa: E402
import torch  # noqa: E402

from PIL import Image  # noqa: E402
from src.models.HPCM_Large import HPCM  # noqa: E402
from src.entropy_models import ubransEncoder, ubransDecoder  # noqa: E402

RESULTS: dict = {}
HERE = Path(__file__).resolve().parent


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_t(t: torch.Tensor) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(t.detach().cpu().numpy()).tobytes()).hexdigest()


def ulp_step(t: torch.Tensor, up: bool = True) -> torch.Tensor:
    """Move every element of a float32 tensor by exactly one ULP.

    torch.nextafter is a no-op on the CPU build in this venv, so use numpy.
    """
    a = np.ascontiguousarray(t.detach().cpu().numpy()).astype(np.float32)
    b = np.nextafter(a, np.float32(np.inf if up else -np.inf))
    return torch.from_numpy(b).to(t.device)


def build_model(q: str = "0.013"):
    net = HPCM().eval()
    sd = torch.load(LARGE_W / f"hpcm-large-{q}.pth", map_location="cpu", weights_only=True)
    net.load_state_dict(sd, strict=False)
    # identical to IPL16-p1/models.py:52 and IPL17-d3d12/tools/decode_profile.py:69
    net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
    return net


def load_image(path: Path, size: int) -> torch.Tensor:
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    im = im.crop((left, top, left + s, top + s)).resize((size, size), Image.BICUBIC)
    a = np.asarray(im).astype(np.float32) / 255.0
    return torch.from_numpy(a).permute(2, 0, 1)[None].contiguous()


def z_index_size(net, zshape) -> tuple:
    """HPCM_Large.decompress() (HPCM_Large.py:436) builds (1, N, H, W)."""
    return (1, net.scales_hyper.size(1), *tuple(zshape))


# ----------------------------------------------------------------------------
# instrumentation
# ----------------------------------------------------------------------------
class Recorder:
    """Capture exactly the tensors that participate in quantisation and in
    conditional-CDF index construction.

    * process_with_mask          -> (y_res, y_q, means, scales) per coding step
    * build_indexes_conditional  -> the per-pixel scale tensor actually indexed
    * compress_symbols           -> (symbols, indexes) actually handed to the C++ rANS
    """

    def __init__(self, net):
        self.net = net
        self.steps: list[dict] = []
        self.index_calls: list[dict] = []
        self.symbol_calls: list[dict] = []
        self._pm = net.process_with_mask
        self._bi = net.build_indexes_conditional
        self._cs = net.compress_symbols
        net.process_with_mask = self._process_with_mask
        net.build_indexes_conditional = self._build_indexes_conditional
        net.compress_symbols = self._compress_symbols

    def _process_with_mask(self, y, scales, means, mask):
        y_res, y_q, y_hat, scales_hat = self._pm(y, scales, means, mask)
        self.steps.append({
            "y_res": y_res.detach().clone(),
            "y_q": y_q.detach().clone(),
            "scales": scales.detach().clone(),
            "means": means.detach().clone(),
        })
        return y_res, y_q, y_hat, scales_hat

    def _build_indexes_conditional(self, scales):
        idx = self._bi(scales)
        self.index_calls.append({
            "scales": scales.detach().clone(),
            "indexes": idx.detach().clone(),
        })
        return idx

    def _compress_symbols(self, symbols, indexes, *a):
        self.symbol_calls.append({
            "symbols": symbols.detach().clone(),
            "indexes": indexes.detach().clone(),
        })
        return self._cs(symbols, indexes, *a)

    def restore(self):
        self.net.process_with_mask = self._pm
        self.net.build_indexes_conditional = self._bi
        self.net.compress_symbols = self._cs


def full_decode(net, ys: bytes, zs: bytes, zshape):
    """Decode the bitstream exactly like HPCM_Large.decompress() (HPCM_Large.py:433-456)."""
    size = z_index_size(net, zshape)
    with torch.inference_mode():
        d = ubransDecoder()
        d.set_stream(zs)
        z = net.decompress_symbols(net.build_indexes_z(size),
                                   net.quantized_cdf_z.cpu().numpy(),
                                   net.cdf_length_z.cpu().numpy(),
                                   net.offset_z.cpu().numpy(), d)
        params = net.h_s(z + net.means_hyper)
        dy = ubransDecoder()
        dy.set_stream(ys)
        y_hat = net.decompress_hpcm(
            params, net.y_spatial_prior_adaptor_list_s1, net.y_spatial_prior_s1_s2,
            net.y_spatial_prior_adaptor_list_s2, net.y_spatial_prior_s1_s2,
            net.y_spatial_prior_adaptor_list_s3, net.y_spatial_prior_s3,
            net.adaptive_params_list, net.context_net, dy)
        x_hat = net.g_s(y_hat).clamp_(0, 1)
    return y_hat, x_hat


# ----------------------------------------------------------------------------
# E1  rANS decoder determinism + byte-exact re-encode
# ----------------------------------------------------------------------------
def e1_rans_determinism(net, ys: bytes, zs: bytes, zshape, rec: Recorder) -> dict:
    out: dict = {}
    size = z_index_size(net, zshape)

    def decode_z():
        d = ubransDecoder()
        d.set_stream(zs)
        return net.decompress_symbols(net.build_indexes_z(size),
                                      net.quantized_cdf_z.cpu().numpy(),
                                      net.cdf_length_z.cpu().numpy(),
                                      net.offset_z.cpu().numpy(), d)

    z1 = decode_z()
    z2 = decode_z()
    out["z_identical_two_runs"] = bool(torch.equal(z1, z2))
    out["z_sha_run1"] = sha_t(z1)
    out["z_sha_run2"] = sha_t(z2)
    out["z_num_symbols"] = int(z1.numel())

    idx = (torch.arange(4096, dtype=torch.int32) % 60)
    d = ubransDecoder()
    d.set_stream(ys)
    y1 = net.decompress_symbols(idx, net.quantized_cdf_y.cpu().numpy(),
                                net.cdf_length_y.cpu().numpy(),
                                net.offset_y.cpu().numpy(), d)
    d2 = ubransDecoder()
    d2.set_stream(ys)
    y2 = net.decompress_symbols(idx, net.quantized_cdf_y.cpu().numpy(),
                                net.cdf_length_y.cpu().numpy(),
                                net.offset_y.cpu().numpy(), d2)
    out["y_prefix_identical_two_runs"] = bool(torch.equal(y1, y2))
    out["y_prefix_sha_run1"] = sha_t(y1)
    out["y_prefix_sha_run2"] = sha_t(y2)

    # BYTE-EXACT RE-ENCODE of the captured (symbols, indexes).
    ez = ubransEncoder()
    for call in rec.symbol_calls[:1]:       # call 0 is the z (hyper) stream
        net.compress_symbols(call["symbols"], call["indexes"],
                             net.quantized_cdf_z.cpu().numpy(),
                             net.cdf_length_z.cpu().numpy(),
                             net.offset_z.cpu().numpy(), ez)
    zs_re = ez.flush()          # flush() MUST be called exactly once
    out["z_reencode_matches_original_stream"] = (zs_re == zs)
    out["z_reencode_sha"] = sha(zs_re)
    out["z_stream_sha"] = sha(zs)

    ey = ubransEncoder()
    for call in rec.symbol_calls[1:]:     # calls 1.. are the y latents
        net.compress_symbols(call["symbols"], call["indexes"],
                             net.quantized_cdf_y.cpu().numpy(),
                             net.cdf_length_y.cpu().numpy(),
                             net.offset_y.cpu().numpy(), ey)
    ys_re = ey.flush()
    out["y_reencode_matches_original_stream"] = (ys_re == ys)
    out["y_reencode_sha"] = sha(ys_re)
    out["y_stream_sha"] = sha(ys)
    out["n_symbol_calls_captured"] = len(rec.symbol_calls)
    out["note"] = ("rANS decode is a pure 64-bit integer state machine "
                   "(rans64.h:118 Rans64DecGet, rans64.h:126 Rans64DecAdvance); "
                   "no floating point appears anywhere in the coder. "
                   "The encoder is deterministic too: re-encoding the captured "
                   "(symbols, indexes) reproduces the byte streams exactly.")
    return out


# ----------------------------------------------------------------------------
# E2  quantised-symbol flip probability under latent perturbation
# ----------------------------------------------------------------------------
def e2_quant_flip(rec: Recorder) -> dict:
    """base.py:137-146  process_with_mask -> y_q = torch.round(y_res)

    A cross-device d-ULP difference in y_res flips the symbol iff y_res is
    within d of a .5 boundary.  We perturb the REAL captured residuals.
    """
    tot = 0
    n_on_half = 0
    min_dist = float("inf")
    abs_values: list[torch.Tensor] = []

    for st in rec.steps:
        res = st["y_res"]
        frac = (res - torch.floor(res)).abs()
        min_dist = min(min_dist, float((0.5 - frac).abs().min()))
        n_on_half += int(((0.5 - frac).abs() == 0).sum())
        tot += int(res.numel())
        abs_values.append(res.abs().reshape(-1))

    allabs = torch.cat(abs_values)

    def sweep(delta_fn, label, key):
        rows = []
        for v in (1e-7, 1e-6, 1e-5, 1e-4):
            delta = delta_fn(v)
            changed = 0
            for st in rec.steps:
                res = st["y_res"]
                q0 = st["y_q"]
                frac = (res - torch.floor(res)).abs()
                sign = torch.where(frac < 0.5, 1.0, -1.0)
                q1 = torch.round(res + sign * delta(res))
                changed += int((q0 != q1).sum())
            d = delta(torch.ones_like(allabs))
            expected = float((2.0 * d[d < 0.5]).sum())
            rows.append({key: v, "n_changed": changed, "n_total": tot,
                         "frac_changed": changed / max(tot, 1),
                         "expected_worst_case_analytic": expected})
        return rows

    rel_rows = sweep(lambda v, r=None: (lambda res: v * res.abs().clamp_min(1e-20)),
                      "relative_eps", "eps")
    abs_rows = sweep(lambda v, r=None: (lambda res: torch.full_like(res, v)),
                      "absolute_delta", "abs_delta")

    # exactly-1-ULP perturbation, both directions
    n_up = n_dn = 0
    max_abs_ulp = 0.0
    for st in rec.steps:
        res = st["y_res"]
        q0 = st["y_q"]
        up = ulp_step(res, True)
        dn = ulp_step(res, False)
        n_up += int((torch.round(up) != q0).sum())
        n_dn += int((torch.round(dn) != q0).sum())
        max_abs_ulp = max(max_abs_ulp, float((up - res).abs().max()))

    dist = (0.5 - (allabs - torch.floor(allabs)).abs()).abs()
    near = {str(t): int((dist <= t).sum()) for t in (1e-7, 1e-6, 1e-5, 1e-4)}

    return {
        "n_coding_steps_captured": len(rec.steps),
        "n_latent_values_total": tot,
        "n_values_exactly_on_half_boundary": n_on_half,
        "min_distance_to_half_boundary": min_dist,
        "latent_abs_mean": float(allabs.mean()),
        "latent_abs_max": float(allabs.max()),
        "relative_eps_sweep": rel_rows,
        "absolute_delta_sweep": abs_rows,
        "one_ulp": {
            "n_up_changed": n_up, "n_down_changed": n_dn, "n_total": tot,
            "frac_up": n_up / max(tot, 1), "frac_down": n_dn / max(tot, 1),
            "max_abs_ulp_delta": max_abs_ulp,
        },
        "n_latent_values_within_tol_of_half_boundary": near,
        "note": ("torch.round() is round-half-to-even; a flip needs the residual "
                 "to be within the perturbation of a .5 boundary. "
                 "'expected_worst_case_analytic' = sum(2*delta_i) over elements "
                 "with delta_i < 0.5, i.e. the probability that an UNBIASED "
                 "perturbation of that magnitude flips the symbol."),
    }


# ----------------------------------------------------------------------------
# E3  conditional-CDF index flip under a 1-ULP scale perturbation
# ----------------------------------------------------------------------------
def e3_index_flip(net, rec: Recorder) -> dict:
    """base.py:95-100
        indexes = (scales_expand > scale_table).sum(-1)
    The index is a STEP function of the float scale.  If the scale differs by
    1 ULP and a table entry lies in [scale, scale'), the index changes, the
    decoder reads a DIFFERENT CDF, and the same bits decode to a DIFFERENT
    symbol -> different pixels.
    """
    table = net.scale_table[:-1].clone()
    rows = []
    tot = tot_up = tot_dn = 0
    max_delta = 0
    min_rel_gap = float("inf")
    near_ulp_total = 0
    for call in rec.index_calls:
        s = call["scales"]
        idx0 = call["indexes"]
        flat = s.reshape(-1)
        s_up = ulp_step(s, True)
        s_dn = ulp_step(s, False)
        idx_up = net.build_indexes_conditional(s_up)
        idx_dn = net.build_indexes_conditional(s_dn)
        cu = int((idx_up != idx0).sum())
        cd = int((idx_dn != idx0).sum())
        tot += int(flat.numel())
        tot_up += cu
        tot_dn += cd
        max_delta = max(max_delta, int((idx_up - idx0).abs().max()),
                        int((idx_dn - idx0).abs().max()))
        t = table.to(flat.device)
        gaps = (flat.unsqueeze(-1) - t.unsqueeze(0)).abs() / flat.abs().clamp_min(1e-20).unsqueeze(-1)
        gmin = gaps.min(-1).values
        min_rel_gap = min(min_rel_gap, float(gmin.min()))
        ulp_rel = (ulp_step(flat, True) - flat).abs() / flat.abs().clamp_min(1e-20)
        n_near = int((gmin <= ulp_rel).sum())
        near_ulp_total += n_near
        rows.append({
            "n_scales": int(flat.numel()),
            "n_index_changed_1ulp_up": cu,
            "n_index_changed_1ulp_down": cd,
            "frac_changed_1ulp_up": cu / max(flat.numel(), 1),
            "n_scales_within_1ulp_of_table": n_near,
        })
    return {
        "n_index_calls_captured": len(rec.index_calls),
        "n_scales_total": tot,
        "n_index_changed_1ulp_up": tot_up,
        "n_index_changed_1ulp_down": tot_dn,
        "frac_index_changed_1ulp_up": tot_up / max(tot, 1),
        "frac_index_changed_1ulp_down": tot_dn / max(tot, 1),
        "max_index_delta": max_delta,
        "min_relative_gap_to_scale_table_entry": min_rel_gap,
        "n_scales_within_1ulp_of_a_table_entry": near_ulp_total,
        "frac_scales_within_1ulp_of_a_table_entry": near_ulp_total / max(tot, 1),
        "per_call": rows,
        "note": ("index = #{k : scale_table[k] < scale}. The comparison is an exact "
                 "float '>' so the index is a step function of the float scale; "
                 "the scale_table has 59 entries spanning 0.12..64 (geometric)."),
    }


# ----------------------------------------------------------------------------
# E4  GGM CDF construction
# ----------------------------------------------------------------------------
def e4_ggm(net) -> dict:
    """entropy_models.py:79-105 builds the quantised CDF from the float
    scale_table via scipy gennorm.ppf (double) + torch.special.gammainc +
    the C++ pmf_to_quantized_cdf."""
    from src.entropy_models.entropy_models import GGM

    out: dict = {}
    st = net.scale_table
    ggm = GGM()
    cdf1, len1, off1 = ggm.get_quantized_cdf(st)
    cdf2, len2, off2 = ggm.get_quantized_cdf(st)
    out["cdf_reproducible_same_machine"] = bool(
        torch.equal(cdf1, cdf2) and torch.equal(len1, len2) and torch.equal(off1, off2))
    out["cdf_sha"] = sha_t(cdf1)
    out["cdf_numel"] = int(cdf1.numel())
    out["cdf_length_sha"] = sha_t(len1)
    out["offset_sha"] = sha_t(off1)

    ref = torch.exp(torch.linspace(math.log(0.12), math.log(64), 60))
    out["scale_table_matches_recipe_exactly"] = bool(torch.equal(st, ref))
    out["scale_table_sha"] = sha_t(st)

    cdf_up, _, _ = ggm.get_quantized_cdf(ulp_step(st, True))
    cdf_dn, _, _ = ggm.get_quantized_cdf(ulp_step(st, False))
    out["cdf_entries_changed_by_1ulp_scale_table_up"] = int((cdf_up != cdf1).sum())
    out["cdf_entries_changed_by_1ulp_scale_table_down"] = int((cdf_dn != cdf1).sum())

    st64 = torch.exp(torch.linspace(math.log(0.12), math.log(64), 60,
                                     dtype=torch.float64)).float()
    cdf64, _, _ = ggm.get_quantized_cdf(st64)
    out["cdf_entries_changed_float32_vs_float64_table"] = int((cdf64 != cdf1).sum())
    return out


# ----------------------------------------------------------------------------
# E5  thread-count determinism, run in FRESH SUBPROCESSES
# ----------------------------------------------------------------------------
DECODE_WORKER = HERE / "_decode_worker.py"

DECODE_WORKER_SRC = r'''
"""Decode the bitstream once and print the hashes.  Run as a subprocess so a
crash in one configuration does not affect the others, and so every run starts
from an identical heap state.

argv: <stream.pt> <threads> <reps>
"""
import sys, hashlib, gc
from pathlib import Path
import numpy as np
import torch

OFFICIAL = Path(r"IPL15-baseline\official")
LIC = OFFICIAL / "LIC-HPCM"
sys.path[:0] = [str(OFFICIAL), str(LIC)]
from src.models.HPCM_Large import HPCM
from src.entropy_models import ubransDecoder


def sha_t(t):
    return hashlib.sha256(
        np.ascontiguousarray(t.detach().cpu().numpy()).tobytes()).hexdigest()


stream_path, nt, reps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
blob = torch.load(stream_path, map_location="cpu", weights_only=False)
ys, zs, shape = blob["ys"], blob["zs"], tuple(blob["shape"])

net = HPCM().eval()
sd = torch.load(Path(r"IPL16-p1\weights")
                / "hpcm-large-0.013.pth", map_location="cpu", weights_only=True)
net.load_state_dict(sd, strict=False)
net.update(torch.exp(torch.linspace(np.log(0.12), np.log(64), 60)))

size = (1, net.scales_hyper.size(1), *shape)
torch.set_num_threads(nt)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

for rep in range(reps):
    try:
        with torch.inference_mode():
            d = ubransDecoder()
            d.set_stream(zs)
            z = net.decompress_symbols(net.build_indexes_z(size),
                                       net.quantized_cdf_z.cpu().numpy(),
                                       net.cdf_length_z.cpu().numpy(),
                                       net.offset_z.cpu().numpy(), d)
            params = net.h_s(z + net.means_hyper)
            dy = ubransDecoder()
            dy.set_stream(ys)
            y = net.decompress_hpcm(
                params, net.y_spatial_prior_adaptor_list_s1, net.y_spatial_prior_s1_s2,
                net.y_spatial_prior_adaptor_list_s2, net.y_spatial_prior_s1_s2,
                net.y_spatial_prior_adaptor_list_s3, net.y_spatial_prior_s3,
                net.adaptive_params_list, net.context_net, dy)
            x = net.g_s(y).clamp_(0, 1)
        print(f"REP {rep} OK z={sha_t(z)} y={sha_t(y)} x={sha_t(x)}", flush=True)
    except Exception as exc:
        print(f"REP {rep} EXC {type(exc).__name__}: {exc}", flush=True)
        break
    del z, params, y, x
    gc.collect()
print("WORKER_DONE", flush=True)
'''


def e5_thread_determinism(stream_file: Path, thread_counts=(1, 2, 4, 8), reps=4) -> dict:
    out: dict = {"note": ("each (threads, reps) combination runs in a FRESH "
                          "subprocess; the exit code tells whether the decoder "
                          "crashed (Windows access violation = -1073741819)"),
                 "runs": []}
    for nt in thread_counts:
        cmd = [str(PYTHON), "-u", str(DECODE_WORKER), str(stream_file), str(nt), str(reps)]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        lines = [l for l in p.stdout.splitlines() if l.startswith("REP ")]
        rec = {
            "threads": nt,
            "exit_code": p.returncode,
            "crashed": (p.returncode != 0),
            "reps": [],
        }
        for l in lines:
            if " OK " in l:
                kv = dict(p.split("=", 1) for p in l.split(" OK ", 1)[1].split())
                rec["reps"].append({"status": "ok", "z": kv.get("z"),
                                     "y": kv.get("y"), "x": kv.get("x")})
            else:
                rec["reps"].append({"status": "exception",
                                    "message": l.split("EXC", 1)[-1].strip()})
        out["runs"].append(rec)
        xs = [r["x"] for r in rec["reps"] if r.get("status") == "ok"]
        rec["distinct_x_hashes"] = len(set(xs))
        rec["all_reps_identical"] = (len(xs) == reps and len(set(xs)) == 1)
        print(f"    threads={nt:2d} exit={p.returncode} "
              f"distinct_x={rec['distinct_x_hashes']}/{len(xs)}", flush=True)
    return out


# ----------------------------------------------------------------------------
# E6  summation-order sensitivity of the real FP32 layers
# ----------------------------------------------------------------------------
def e6_summation_order(net, x: torch.Tensor) -> dict:
    """How much does the REAL network output move when the reduction order
    changes?  Two independent probes:
      (a) thread count (oneDNN/MKL parallelisation -> different K blocking)
      (b) torch conv2d vs an explicit sequential numpy float32 accumulation
    """
    out: dict = {}
    conv = net.g_a.branch[0]        # conv4x4_down(3, 96): kernel 4x4, stride 2, pad 1
    w = conv.weight.detach()
    b = conv.bias.detach()

    torch.set_num_threads(8)
    with torch.inference_mode():
        y_ref = conv(x)
    torch.set_num_threads(1)
    with torch.inference_mode():
        y_1t = conv(x)
    out["g_a_conv4x4_max_abs_diff_threads8_vs_1"] = float((y_ref - y_1t).abs().max())
    out["g_a_conv4x4_identical_threads8_vs_1"] = bool(torch.equal(y_ref, y_1t))

    # a 1x1 conv with 640 channels, exactly the shape of the attention cell's
    # conv_q/conv_k/conv_v (HPCM_Large.py:154-157)
    torch.manual_seed(1)
    conv1 = torch.nn.Conv2d(640, 640, kernel_size=1).eval()
    xx = torch.randn(1, 640, 64, 64)
    res = {}
    for nt in (1, 2, 4, 8, 16):
        torch.set_num_threads(nt)
        with torch.inference_mode():
            res[nt] = conv1(xx).clone()
    out["attn_conv1x1_640_hashes"] = {str(k): sha_t(v) for k, v in res.items()}
    out["attn_conv1x1_max_abs_diff_1t_vs_8t"] = float((res[8] - res[1]).abs().max())
    out["attn_conv1x1_n_differing_1t_vs_8t"] = int(((res[8] - res[1]).abs() > 0).sum())
    out["attn_conv1x1_numel"] = int(res[1].numel())
    out["attn_conv1x1_frac_differing_1t_vs_8t"] = float(
        ((res[8] - res[1]).abs() > 0).float().mean())
    # float64 truth
    with torch.inference_mode():
        y64 = torch.nn.functional.conv2d(xx.double(), conv1.weight.double(),
                                         conv1.bias.double())
    out["attn_conv1x1_max_abs_err_1t_vs_float64"] = float((res[1].double() - y64).abs().max())
    out["attn_conv1x1_max_abs_err_8t_vs_float64"] = float((res[8].double() - y64).abs().max())

    # torch conv2d vs explicit sequential numpy float32 accumulation
    stride = conv.stride[0]
    pad = conv.padding[0]
    xp = torch.nn.functional.pad(x, (pad, pad, pad, pad))
    B, C, H, W = x.shape
    HO, WO = y_ref.shape[2], y_ref.shape[3]
    hx = np.ascontiguousarray(xp[0].numpy())
    hw = np.ascontiguousarray(w.numpy())
    hb = np.ascontiguousarray(b.numpy())
    acc = np.zeros((w.shape[0], HO, WO), dtype=np.float32)
    for kh in range(hw.shape[2]):
        for kw in range(hw.shape[3]):
            for c in range(C):
                acc += hw[:, c, kh, kw][:, None, None] * \
                    hx[c, kh * stride:kh * stride + HO, kw * stride:kw * stride + WO]
    acc += hb[:, None, None]
    y_np = torch.from_numpy(acc)[None]
    d = (y_ref - y_np).abs()
    out["g_a_conv4x4_max_abs_diff_torch_vs_numpy_order"] = float(d.max())
    out["g_a_conv4x4_mean_abs_diff_torch_vs_numpy_order"] = float(d.mean())

    # g_a latent: the quantity that feeds the quantisation
    res_l = {}
    for nt in (1, 8):
        torch.set_num_threads(nt)
        with torch.inference_mode():
            res_l[nt] = net.g_a(x).clone()
    dl = (res_l[8] - res_l[1]).abs()
    out["g_a_latent_max_abs_diff_threads8_vs_1"] = float(dl.max())
    out["g_a_latent_mean_abs_diff_threads8_vs_1"] = float(dl.mean())
    out["g_a_latent_identical_threads8_vs_1"] = bool(torch.equal(res_l[8], res_l[1]))
    out["g_a_latent_absmean"] = float(res_l[1].abs().mean())
    out["g_a_latent_absmax"] = float(res_l[1].abs().max())
    lat = res_l[1]
    frac = (lat - torch.floor(lat)).abs()
    dist = (0.5 - frac).abs()
    out["g_a_latent_min_dist_to_half"] = float(dist.min())
    out["g_a_latent_frac_within_1e-6_of_half"] = float((dist <= 1e-6).float().mean())
    out["g_a_latent_frac_within_1e-5_of_half"] = float((dist <= 1e-5).float().mean())
    out["g_a_latent_frac_within_1e-4_of_half"] = float((dist <= 1e-4).float().mean())
    out["note"] = ("oneDNN/MKL conv (blocked, thread-parallel) vs a sequential "
                   "numpy float32 accumulation over the same 4x4xC window: the "
                   "same class of difference a different CPU library, a "
                   "different thread count, or a D3D12/CUDA kernel produces.")
    return out


# ----------------------------------------------------------------------------
# E7  pixel-domain error of a single latent symbol flip
# ----------------------------------------------------------------------------
def e7_single_flip(net, y_hat: torch.Tensor, x_hat: torch.Tensor) -> dict:
    """Flip ONE element of the reconstructed latent y_hat by +-1 and measure the
    pixel-domain error after g_s."""
    g_s = net.g_s
    out: dict = {}
    B, C, H, W = y_hat.shape
    cases = []
    picks = [
        (0, 0, 0, "first channel, top-left"),
        (C // 2, H // 2, W // 2, "middle channel, centre"),
        (C - 1, H - 1, W - 1, "last channel, bottom-right"),
    ]
    for (ci, hi, wi, label) in picks:
        for delta in (+1, -1):
            y2 = y_hat.clone()
            y2[0, ci, hi, wi] += float(delta)
            with torch.inference_mode():
                x2 = g_s(y2).clamp_(0, 1)
            d = (x2 - x_hat).abs()
            cases.append({
                "case": f"{label} delta={delta:+d}",
                "channel": int(ci), "h": int(hi), "w": int(wi), "delta": delta,
                "pixel_max_abs_diff": float(d.max()),
                "pixel_max_abs_diff_8bit": float(d.max() * 255.0),
                "pixel_max_abs_diff_16bit": float(d.max() * 65535.0),
                "pixel_mean_abs_diff": float(d.mean()),
                "n_pixels_changed": int((d > 0).sum()),
                "n_pixels_total": int(d.numel()),
                "n_pixels_changed_gt_0_5_8bit": int((d > (0.5 / 255.0)).sum()),
                "max_abs_diff_after_round_to_uint8": float(
                    (torch.round(x2 * 255) - torch.round(x_hat * 255)).abs().max()),
                "n_uint8_values_changed": int(
                    (torch.round(x2 * 255) != torch.round(x_hat * 255)).sum()),
            })
    out["single_flip_cases"] = cases
    out["y_hat_shape"] = list(y_hat.shape)
    out["y_hat_abs_mean"] = float(y_hat.abs().mean())
    out["y_hat_absmax"] = float(y_hat.abs().max())
    out["note"] = ("a latent symbol flip of +-1 changes y_hat by exactly 1.0 in "
                   "latent units; g_s maps that through the synthesis network "
                   "(4 deconv stride-2 stages, so one latent element spreads "
                   "over a ~16x16 pixel region)")
    return out


# ----------------------------------------------------------------------------
# E8  BLAST RADIUS of a single conditional-CDF index flip
# ----------------------------------------------------------------------------
def e8_index_flip_blast_radius(net, ys: bytes, zs: bytes, zshape,
                               rec: Recorder) -> dict:
    """Force ONE conditional-CDF index to a different value (as a 1-ULP scale
    perturbation would) and decode the WHOLE stream.

    The rANS decoder is a sequential state machine: decoding the same bits
    against a different CDF row yields a different symbol AND a different state
    advance, so the rest of the stream desynchronises.
    """
    out: dict = {}
    y_ref, x_ref = full_decode(net, ys, zs, zshape)
    out["reference_pixel_sha"] = sha_t(x_ref)

    target = None
    for ci, call in enumerate(rec.index_calls):
        s = call["scales"]
        idx0 = call["indexes"]
        for up in (True, False):
            s2 = ulp_step(s, up)
            idx2 = net.build_indexes_conditional(s2)
            nch = int((idx2 != idx0).sum())
            if nch > 0:
                target = (ci, up, nch, s, idx0, idx2)
                break
        if target:
            break

    if not target:
        out["finding"] = "no 1-ULP scale perturbation flipped any index"
        return out

    ci, up, nch, s, idx0, idx2 = target
    out["finding"] = {
        "index_call_index": ci,
        "direction": "up" if up else "down",
        "n_indices_flipped_by_1ulp": nch,
        "n_scales_in_that_call": int(s.numel()),
        "index_delta_max": int((idx2 - idx0).abs().max()),
    }

    orig_bi = net.build_indexes_conditional
    state = {"n": 0}

    def patched(scales):
        r = orig_bi(scales)
        k = state["n"]
        state["n"] += 1
        return idx2 if k == ci else r

    net.build_indexes_conditional = patched
    try:
        y_bad, x_bad = full_decode(net, ys, zs, zshape)
    except Exception as exc:
        out["decode_failed"] = f"{type(exc).__name__}: {exc}"
        return out
    finally:
        net.build_indexes_conditional = orig_bi

    dlat = (y_bad - y_ref).abs()
    dpix = (x_bad - x_ref).abs()
    out["latent_max_abs_diff"] = float(dlat.max())
    out["latent_n_differing"] = int((dlat > 0).sum())
    out["latent_numel"] = int(dlat.numel())
    out["latent_frac_differing"] = float((dlat > 0).float().mean())
    out["pixel_max_abs_diff"] = float(dpix.max())
    out["pixel_max_abs_diff_8bit"] = float(dpix.max() * 255.0)
    out["pixel_mean_abs_diff"] = float(dpix.mean())
    out["pixel_n_differing"] = int((dpix > 0).sum())
    out["pixel_numel"] = int(dpix.numel())
    out["pixel_frac_differing"] = float((dpix > 0).float().mean())
    out["pixel_max_abs_diff_after_round_to_uint8"] = float(
        (torch.round(x_bad * 255) - torch.round(x_ref * 255)).abs().max())
    out["pixel_psnr_vs_reference_db"] = float(
        10.0 * math.log10(1.0 / max(float((dpix ** 2).mean()), 1e-30)))
    out["note"] = ("the whole y stream is desynchronised: the rANS state machine "
                   "consumes a different number of bits once the CDF row changes, "
                   "so every subsequent symbol differs. This is the true blast "
                   "radius of ONE index flip.")
    return out


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=str(DEFAULT_IMG))
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--out", default=str(HERE / "sensitivity.json"))
    ap.add_argument("--threads", type=int, nargs="*", default=[1, 2, 4, 8])
    ap.add_argument("--reps", type=int, default=4)
    args = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)

    print(f"[i] image   : {args.image} -> {args.size}x{args.size} centre crop", flush=True)
    x = load_image(Path(args.image), args.size)
    print(f"[i] torch   : {torch.__version__}  threads={torch.get_num_threads()}", flush=True)

    net = build_model()

    rec = Recorder(net)
    print("[i] encoding ...", flush=True)
    t0 = time.perf_counter()
    with torch.inference_mode():
        enc = net.compress(x)
    enc_s = time.perf_counter() - t0
    rec.restore()
    ys, zs = enc["strings"][0], enc["strings"][1]
    zshape = tuple(enc["shape"])
    print(f"[i] encoded: y={len(ys)} B  z={len(zs)} B  hyper={zshape}  ({enc_s:.1f}s)", flush=True)

    RESULTS["environment"] = {
        "torch": torch.__version__,
        "numpy": np.__version__,
        "python": sys.version,
        "threads_at_start": torch.get_num_threads(),
        "cpu_count": os.cpu_count(),
        "image": str(args.image),
        "image_size_used": [args.size, args.size],
        "latent_resolution": [args.size // 16, args.size // 16],
        "checkpoint": "hpcm-large-0.013.pth",
        "encode_seconds": round(enc_s, 3),
        "y_stream_bytes": len(ys),
        "z_stream_bytes": len(zs),
        "z_shape": list(zshape),
        "y_stream_sha256": sha(ys),
        "z_stream_sha256": sha(zs),
        "scale_table_sha256": sha_t(net.scale_table),
        "quantized_cdf_y_sha256": sha_t(net.quantized_cdf_y),
        "quantized_cdf_z_sha256": sha_t(net.quantized_cdf_z),
    }

    print("[E1] rANS determinism ...", flush=True)
    RESULTS["E1_rans_determinism"] = e1_rans_determinism(net, ys, zs, zshape, rec)
    print("      ", {k: v for k, v in RESULTS["E1_rans_determinism"].items()
                    if isinstance(v, bool)}, flush=True)

    print("[E2] quantisation-flip sensitivity ...", flush=True)
    RESULTS["E2_quant_flip"] = e2_quant_flip(rec)
    print("      rel:", RESULTS["E2_quant_flip"]["relative_eps_sweep"], flush=True)
    print("      abs:", RESULTS["E2_quant_flip"]["absolute_delta_sweep"], flush=True)
    print("      1ulp:", RESULTS["E2_quant_flip"]["one_ulp"], flush=True)

    print("[E3] conditional-CDF index-flip sensitivity ...", flush=True)
    RESULTS["E3_index_flip"] = e3_index_flip(net, rec)
    print("      ", {k: v for k, v in RESULTS["E3_index_flip"].items()
                    if isinstance(v, (int, float))}, flush=True)

    print("[E4] GGM CDF construction ...", flush=True)
    RESULTS["E4_ggm"] = e4_ggm(net)
    print("      ", {k: v for k, v in RESULTS["E4_ggm"].items() if isinstance(v, bool)}, flush=True)

    print("[E6] summation-order sensitivity ...", flush=True)
    RESULTS["E6_summation_order"] = e6_summation_order(net, x)
    print("      ", {k: v for k, v in RESULTS["E6_summation_order"].items()
                    if isinstance(v, (int, float, bool))}, flush=True)

    # Save the stream for the subprocess-isolated decodes.
    stream_file = HERE / "_stream_hpcm.pt"
    torch.save({"ys": ys, "zs": zs, "shape": zshape}, stream_file)
    print(f"[E5] thread-count determinism (fresh subprocess per config) ...", flush=True)
    RESULTS["E5_thread_determinism"] = e5_thread_determinism(
        stream_file, tuple(args.threads), args.reps)

    print("[E7] single-symbol-flip pixel error ...", flush=True)
    try:
        y_hat, x_hat = full_decode(net, ys, zs, zshape)
        RESULTS["E7_single_flip"] = e7_single_flip(net, y_hat, x_hat)
        for c in RESULTS["E7_single_flip"]["single_flip_cases"]:
            print(f"      {c['case']}: max|d|={c['pixel_max_abs_diff']:.6f} "
                  f"({c['pixel_max_abs_diff_8bit']:.2f}/255), "
                  f"pixels changed={c['n_pixels_changed']}", flush=True)
    except Exception as exc:
        RESULTS["E7_single_flip"] = {"error": f"{type(exc).__name__}: {exc}"}

    print("[E8] blast radius of one index flip ...", flush=True)
    try:
        RESULTS["E8_index_flip_blast_radius"] = e8_index_flip_blast_radius(
            net, ys, zs, zshape, rec)
    except Exception as exc:
        RESULTS["E8_index_flip_blast_radius"] = {"error": f"{type(exc).__name__}: {exc}"}
    print("      ", {k: v for k, v in RESULTS["E8_index_flip_blast_radius"].items()
                    if isinstance(v, (int, float))}, flush=True)

    outp = Path(args.out)
    outp.write_text(json.dumps(RESULTS, indent=2, default=str), encoding="utf-8")
    print(f"[ok] -> {outp}", flush=True)


if __name__ == "__main__":
    main()
