"""THE MECHANISM, cleanly.

Observation so far:
  * rANS decode            : deterministic (integer state machine)
  * conditional-CDF index  : encoder and decoder agree EXACTLY (0 mismatches)
  * attn_s3 (8x8 attention): the ONLY module whose output changed between two
                              decodes in the same process at 1 thread
  * torch.matmul with the SAME operands gives the SAME answer for a FIXED
    thread count, but a DIFFERENT answer when the thread count changes

So the question is: why did attn_s3 change between two runs at the SAME thread
count, and is the "different answer per thread count" the real driver?

We test:
  A) matmul(q,k) with identical operands at threads 1/2/4/8/16
  B) the FULL attention cell (conv + matmul + softmax) at threads 1/2/4/8/16
  C) attn_s3 inside a real decode, repeated 5x at 1 thread, with the SHAPES
     and the exact layout the codec uses (non-contiguous q from .permute)
  D) does calling the attention cell TWICE with the same inputs inside one
     decode give two different answers?  (that would be pure nondeterminism)
"""
import sys, hashlib, math, gc
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent.parent
OFFICIAL = LAB / "IPL15-baseline" / "official"
LIC = OFFICIAL / "LIC-HPCM"
LARGE_W = LAB / "IPL16-p1" / "weights"
sys.path[:0] = [str(OFFICIAL), str(LIC)]

import numpy as np
import torch
import torch.nn.functional as F

torch.manual_seed(0)


def sha_t(t):
    return hashlib.sha256(np.ascontiguousarray(t.detach().cpu().numpy()).tobytes()).hexdigest()


print("=== A) matmul with identical operands, varying thread count ===")
q = torch.randn(64, 32, 20, 64).permute(0, 1, 3, 2)   # non-contiguous, as in the codec
k = torch.randn(64, 32, 20, 64)
v = torch.randn(64, 32, 20, 64).permute(0, 1, 3, 2)
for nt in (1, 2, 3, 4, 8, 16):
    torch.set_num_threads(nt)
    s = torch.matmul(q, k)
    w = torch.softmax(s / math.sqrt(20), dim=-1)
    o = torch.matmul(w, v)
    print(f"  threads={nt:2d}: matmul sha={sha_t(s)[:16]}  attnout sha={sha_t(o)[:16]}")

print("\n=== A2) same, but call each thread count twice in a row ===")
for nt in (1, 8):
    torch.set_num_threads(nt)
    shas = [sha_t(torch.matmul(q, k))[:16] for _ in range(4)]
    print(f"  threads={nt:2d}: {shas}  stable={len(set(shas))==1}")

print("\n=== A3) is the difference a pure reduction-order difference? ===")
torch.set_num_threads(1)
s1 = torch.matmul(q, k)
torch.set_num_threads(8)
s8 = torch.matmul(q, k)
d = (s1 - s8).abs()
print(f"  maxabs={float(d.max()):.6g}  meanabs={float(d.mean()):.6g}  "
      f"ndiff={int((d>0).sum())}/{d.numel()}")
print(f"  relative to |s| max={float(s1.abs().max()):.6g}: "
      f"max rel={float((d/s1.abs().clamp_min(1e-12)).max()):.6g}")

print("\n=== B) the full CrossAttentionCell, varying thread count ===")
sys.path.insert(0, str(LIC))
from src.models.HPCM_Large import CrossAttentionCell
torch.set_num_threads(1)
cell = CrossAttentionCell(640, 640, window_size=8, kernel_size=1).eval()
x_t = torch.randn(1, 640, 64, 64)
h_prev = torch.randn(1, 640, 64, 64)
with torch.inference_mode():
    for nt in (1, 2, 4, 8, 16):
        torch.set_num_threads(nt)
        o = cell(x_t, h_prev)
        print(f"  threads={nt:2d}: sha={sha_t(o)[:16]} absmax={float(o.abs().max()):.8g}")

print("\n=== B2) the same cell, 4 repeats at 1 thread (same process) ===")
torch.set_num_threads(1)
with torch.inference_mode():
    shas = [sha_t(cell(x_t, h_prev))[:16] for _ in range(4)]
print("  ", shas, " stable =", len(set(shas)) == 1)

print("\n=== B3) the same cell, 4 repeats at 8 threads ===")
torch.set_num_threads(8)
with torch.inference_mode():
    shas = [sha_t(cell(x_t, h_prev))[:16] for _ in range(4)]
print("  ", shas, " stable =", len(set(shas)) == 1)
