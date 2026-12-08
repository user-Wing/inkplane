"""Why does the 1-thread result vary RUN TO RUN inside one process, while the
>=2-thread result does not?

Hypothesis: oneDNN selects a blocked kernel for the 1-thread case whose
reduction blocking depends on the alignment of the input/output buffers, and
the allocator hands out different addresses as the process state changes.

Test: run the SAME conv2d at 1 thread with the input tensor placed at
different byte offsets inside a larger allocation.
"""
import sys, hashlib
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent.parent
OFFICIAL = LAB / "IPL15-baseline" / "official"
sys.path[:0] = [str(OFFICIAL)]

import numpy as np
import torch

torch.manual_seed(0)


def sha_t(t):
    return hashlib.sha256(np.ascontiguousarray(t.detach().cpu().numpy()).tobytes()).hexdigest()


C, O = 640, 640
shape = (1, C, 64, 64)
conv = torch.nn.Conv2d(C, O, kernel_size=1).eval()
base = torch.randn(*shape)

for nt in (1, 2, 8):
    torch.set_num_threads(nt)
    print(f"\n=== threads={nt}: same conv, input at different byte offsets ===")
    res = []
    for off in (0, 4, 8, 16, 32, 64, 128, 256, 512):
        buf = torch.empty(base.numel() + 1024, dtype=torch.float32)
        buf[off:off + base.numel()] = base.reshape(-1)
        x = buf[off:off + base.numel()].view(*shape)
        with torch.inference_mode():
            y = conv(x)
        res.append((off, x.data_ptr() % 64, sha_t(y)[:16]))
    for off, al, h in res:
        print(f"   offset={off:4d} ptr%64={al:3d} sha={h}")
    print(f"   distinct={len({r[2] for r in res})} -> "
          f"{'ALIGNMENT SENSITIVE' if len({r[2] for r in res})>1 else 'alignment independent'}")

print("\n=== and the OUTPUT alignment ===")
for nt in (1, 8):
    torch.set_num_threads(nt)
    res = []
    for trial in range(6):
        # change the allocator state between calls
        junk = [torch.empty(1024 * (trial + 1) * 37, dtype=torch.float32) for _ in range(3)]
        for j in junk:
            j.fill_(0.5)
        with torch.inference_mode():
            y = conv(base)
        res.append(sha_t(y)[:16])
        del junk
    print(f"   threads={nt}: {res} distinct={len(set(res))}")

print("\n=== same data pointer, varying thread count ===")
torch.set_num_threads(1)
buf = torch.empty(base.numel() + 1024, dtype=torch.float32)
buf[0:base.numel()] = base.reshape(-1)
x = buf[0:base.numel()].view(*shape)
ptr = x.data_ptr()
print("   x.data_ptr() =", ptr, " %64 =", ptr % 64, " %4096 =", ptr % 4096)
for nt in (1, 2, 4, 8, 16):
    torch.set_num_threads(nt)
    with torch.inference_mode():
        y = conv(x)
    print(f"   threads={nt:2d}: sha={sha_t(y)[:16]} out ptr%64={y.data_ptr()%64}")

print("\n=== FLOAT64 reference: which thread count is closer to the truth? ===")
torch.set_num_threads(1)
with torch.inference_mode():
    y64 = torch.nn.functional.conv2d(x.double(), conv.weight.double(), conv.bias.double())
for nt in (1, 2, 8):
    torch.set_num_threads(nt)
    with torch.inference_mode():
        y = conv(x)
    d = (y.double() - y64).abs()
    print(f"   threads={nt}: maxabs err vs float64 = {float(d.max()):.6g}")
