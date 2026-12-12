"""Pin the exact operation whose result depends on the thread count.

diag9 showed:
  * torch.matmul(q,k) with identical operands  -> IDENTICAL for 1..16 threads
  * CrossAttentionCell (conv_q/conv_k/conv_v/conv_out + matmul + softmax)
      -> DIFFERENT at 1 thread vs >=2 threads, but STABLE within a thread count

So the difference is in the CONVOLUTIONS (conv2d 1x1), which oneDNN/MKL
parallelises over output channels -> the reduction over input channels is
split differently -> different summation order.

We confirm by computing the conv in float64 and by computing it with a
sequential numpy float32 accumulation, and compare.
"""
import sys, hashlib, math
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent.parent
OFFICIAL = LAB / "IPL15-baseline" / "official"
LIC = OFFICIAL / "LIC-HPCM"
sys.path[:0] = [str(OFFICIAL), str(LIC)]

import numpy as np
import torch
import torch.nn.functional as F

torch.manual_seed(0)


def sha_t(t):
    return hashlib.sha256(np.ascontiguousarray(t.detach().cpu().numpy()).tobytes()).hexdigest()


print("=== conv2d 1x1 (640->640) on a 64x64 map: thread-count sensitivity ===")
for shape in [(1, 640, 64, 64), (1, 960, 16, 16), (1, 320, 32, 32)]:
    C = shape[1]
    x = torch.randn(*shape)
    conv = torch.nn.Conv2d(C, 640, kernel_size=1).eval()
    print(f"\n  input {shape}:")
    res = {}
    for nt in (1, 2, 4, 8, 16):
        torch.set_num_threads(nt)
        with torch.inference_mode():
            y = conv(x)
        res[nt] = y
        print(f"    threads={nt:2d}: sha={sha_t(y)[:16]} absmax={float(y.abs().max()):.8g}")
    base = res[1]
    for nt in (2, 4, 8, 16):
        d = (res[nt] - base).abs()
        print(f"    1t vs {nt:2d}t: maxabs={float(d.max()):.6g} ndiff={int((d>0).sum())}/{d.numel()}")
    # float64 reference
    with torch.inference_mode():
        y64 = F.conv2d(x.double(), conv.weight.double(), conv.bias.double())
    for nt in (1, 8):
        d = (res[nt].double() - y64).abs()
        print(f"    {nt}t vs float64: maxabs={float(d.max()):.6g} "
              f"ndiff={int((d>0).sum())}/{d.numel()}")

print("\n=== is a 1x1 conv just a GEMM? compare conv2d vs matmul ===")
torch.set_num_threads(1)
C = 640
x = torch.randn(1, C, 64, 64)
conv = torch.nn.Conv2d(C, 640, kernel_size=1).eval()
w = conv.weight.detach().view(640, C)
with torch.inference_mode():
    y1 = conv(x)
    y2 = F.linear(x[0].permute(1, 2, 0), w, conv.bias).permute(2, 0, 1)[None]
d = (y1 - y2).abs()
print(f"  conv2d vs F.linear: maxabs={float(d.max()):.6g} ndiff={int((d>0).sum())}/{d.numel()}")
print(f"  conv2d sha={sha_t(y1)[:16]}  linear sha={sha_t(y2)[:16]}")

print("\n=== does the SUM ORDER explain it? explicit float32 sequential accumulation ===")
torch.set_num_threads(1)
xh = x[0].permute(1, 2, 0).contiguous().numpy()      # (H, W, C)
wh = w.numpy()                                          # (O, C)
seq = np.zeros((64, 64, 640), dtype=np.float32)
for c in range(C):
    seq += xh[:, :, c][:, :, None] * wh[None, None, :, c]
seq += conv.bias.detach().numpy()[None, None, :]
seq_t = torch.from_numpy(seq).permute(2, 0, 1)[None]
with torch.inference_mode():
    y1t = conv(x)
d = (y1t - seq_t).abs()
print(f"  torch(1t) vs sequential numpy float32: maxabs={float(d.max()):.6g} "
      f"ndiff={int((d>0).sum())}/{d.numel()}")
print(f"  torch(1t) sha={sha_t(y1t)[:16]}  numpy seq sha={sha_t(seq_t)[:16]}")

print("\n=== torch.mm on the same data, 1 thread vs 8 threads ===")
for nt in (1, 8):
    torch.set_num_threads(nt)
    with torch.inference_mode():
        ym = F.linear(x[0].permute(1, 2, 0), w, conv.bias).permute(2, 0, 1)[None]
    print(f"  threads={nt:2d}: sha={sha_t(ym)[:16]}")
