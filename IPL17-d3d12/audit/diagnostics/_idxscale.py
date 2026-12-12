"""How many conditional-CDF indexes flip as a function of the perturbation
magnitude -- specifically at the magnitude MEASURED between thread counts
(E6: max 1.53e-5 absolute, mean 7.7e-8)?

This decides whether the per-frame count of catastrophic index flips is
"~25" (the 1-ULP measurement) or something much larger.
"""
import sys, math, hashlib
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent.parent
OFFICIAL = LAB / "IPL15-baseline" / "official"
LIC = OFFICIAL / "LIC-HPCM"
LARGE_W = LAB / "IPL16-p1" / "weights"
sys.path[:0] = [str(OFFICIAL), str(LIC)]

import numpy as np
import torch
from PIL import Image
from src.models.HPCM_Large import HPCM

torch.manual_seed(0)
np.random.seed(0)


def load_image(path, size):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((size, size), Image.BICUBIC)
    a = np.asarray(im).astype(np.float32) / 255.0
    return torch.from_numpy(a).permute(2, 0, 1)[None].contiguous()


net = HPCM().eval()
sd = torch.load(LARGE_W / "hpcm-large-0.013.pth", map_location="cpu", weights_only=True)
net.load_state_dict(sd, strict=False)
net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))

x = load_image(Path(r"D:\Animation-Frame\Frames\20X-3840-2160\083de90a97cd18c79b4f5811.png"), 1024)

# capture the per-pixel scales actually indexed by the encoder
scales_captured = []
orig_bi = net.build_indexes_conditional
net.build_indexes_conditional = lambda s: (lambda r: (scales_captured.append(s.detach().clone()), r)[1])(orig_bi(s))
with torch.inference_mode():
    enc = net.compress(x)
net.build_indexes_conditional = orig_bi

allsc = torch.cat([s.reshape(-1) for s in scales_captured])
print("captured", len(scales_captured), "scale tensors,", allsc.numel(), "scales", flush=True)

# typical scale magnitude -> ULP size
absv = allsc.abs()
print("scale abs mean", float(absv.mean()), " median", float(absv.median()), flush=True)


def ulp_of(v):
    a = np.abs(np.asarray(v, dtype=np.float32))
    return np.spacing(a.astype(np.float32)).astype(np.float32)


print("\n=== index flips vs perturbation magnitude ===", flush=True)
idx0 = net.build_indexes_conditional(allsc.view(1, 1, -1, 1).reshape(1, 1, 1, -1)) \
    if False else None

# build_indexes_conditional expects (..., 1) shaped scales; use the captured
# per-call shapes instead.
rows = []
for si, s in enumerate(scales_captured):
    shape = s.shape
    idx0 = orig_bi(s)
    flat = s.reshape(-1)
    n = flat.numel()
    # scale magnitudes in this call
    mag = flat.abs()
    ulp_mean = float(np.mean(ulp_of(mag.numpy())))
    row = {"call": si, "n": n, "ulp_mean": ulp_mean, "mag_mean": float(mag.mean())}
    for label, gen in [
        ("1ulp_up", lambda m, u: u),
        ("1ulp_dn", lambda m, u: -u),
        ("abs_1e-8", lambda m, u: np.full_like(u, 1e-8)),
        ("abs_1e-7", lambda m, u: np.full_like(u, 1e-7)),
        ("abs_1e-6", lambda m, u: np.full_like(u, 1e-6)),
        ("abs_1e-5", lambda m, u: np.full_like(u, 1e-5)),
        ("abs_1.53e-5", lambda m, u: np.full_like(u, 1.53e-5)),
        ("abs_1e-4", lambda m, u: np.full_like(u, 1e-4)),
    ]:
        u = ulp_of(mag.numpy())
        d = gen(mag.numpy(), u)
        pert = flat + torch.from_numpy(d.astype(np.float32))
        idx2 = orig_bi(pert.view(shape))
        row[label] = int((idx2 != idx0).sum())
    rows.append(row)
    print("  " + " ".join(f"{k}={v}" for k, v in row.items()), flush=True)

print("\n=== TOTALS over all 11 calls (per 1024x1024 frame) ===", flush=True)
keys = [k for k in rows[0] if k not in ("call", "n", "ulp_mean", "mag_mean")]
tot = {k: sum(r[k] for r in rows) for k in keys}
n_total = sum(r["n"] for r in rows)
for k in keys:
    print(f"  {k:12s}: {tot[k]:8d} flips / {n_total} scales "
          f"({tot[k]/n_total:.3e})", flush=True)

print("\n=== how many ULP is the observed thread-count error? ===", flush=True)
with torch.inference_mode():
    torch.set_num_threads(1)
    lat1 = net.g_a(x).clone()
    torch.set_num_threads(8)
    lat8 = net.g_a(x).clone()
d = (lat8 - lat1).abs()
rel = (d / lat1.abs().clamp_min(1e-20))
print(f"  latent max abs diff  = {float(d.max()):.6e}", flush=True)
print(f"  latent mean abs diff = {float(d.mean()):.6e}", flush=True)
u = ulp_of(lat1.abs().numpy())
print(f"  mean ULP at that magnitude = {float(np.mean(u)):.6e}", flush=True)
print(f"  max abs diff in ULP = {float(np.max(d.numpy()/u)):.2f}", flush=True)
print(f"  mean abs diff in ULP = {float(np.mean(d.numpy()/u)):.3f}", flush=True)
