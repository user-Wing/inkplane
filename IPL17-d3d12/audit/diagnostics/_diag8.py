"""Why does attn_s3 (the 8x8-window CrossAttentionCell) give different results
between decodes in the same process?

CrossAttentionCell.forward (HPCM_Large.py:161-182) does:
    q = self.conv_q(x_t)                                  # conv2d 1x1
    k = self.conv_k(h_prev)
    v = self.conv_v(h_prev)
    q = q.view(B, heads, head_dim, H*W).permute(0,1,3,2)   # NON-CONTIGUOUS
    k = k.view(B, heads, head_dim, H*W)
    attn_scores  = torch.matmul(q, k) / sqrt(head_dim)      # batched GEMM
    attn_weights = F.softmax(attn_scores, dim=-1)
    attn_output  = torch.matmul(attn_weights, v)

The batched GEMM sees a NON-CONTIGUOUS q.  oneDNN/MKL dispatches on the
address alignment of the operands, and a different alignment selects a
different SIMD kernel -> different summation order -> different rounding.

Test: build the exact attention operands, then run the same matmul on copies
placed at different byte offsets, and compare.
"""
import sys, hashlib, gc
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent.parent
OFFICIAL = LAB / "IPL15-baseline" / "official"
LIC = OFFICIAL / "LIC-HPCM"
LARGE_W = LAB / "IPL16-p1" / "weights"
sys.path[:0] = [str(OFFICIAL), str(LIC)]

import numpy as np
import torch

torch.manual_seed(0)


def sha_t(t):
    return hashlib.sha256(np.ascontiguousarray(t.detach().cpu().numpy()).tobytes()).hexdigest()


# exact shapes used by attn_s3 at a 1024x1024 input:
#   y latent = 64x64, window 8 -> (b w1 w2) = 1*8*8 = 64 windows?  No:
#   for s3 the mask list works on H,W = 64x64 (y resolution), window_size=8
#   -> w1 = w2 = 8  -> 64 windows, each 8x8 = 64 pixels
#   hidden_dim = 640, num_heads = 32, head_dim = 20
for WINDOWS in (64, 1024):
    for NT in (1, 4, 8):
        torch.set_num_threads(NT)
        B, H, D, HW = WINDOWS, 32, 20, 64
        base = torch.randn(B * H * D * HW, dtype=torch.float32)
        k = torch.randn(B, H, D, HW)            # SAME k for every offset
        print(f"\n--- windows={WINDOWS} threads={NT} ---")
        res = []
        for off in (0, 4, 8, 16, 32, 64, 128):
            buf = torch.empty(base.numel() + 256, dtype=torch.float32)
            buf[off:off + base.numel()] = base
            t = buf[off:off + base.numel()].view(B, H, D, HW)
            tp = t.permute(0, 1, 3, 2)          # same non-contiguous layout
            s = torch.matmul(tp, k)
            res.append((off, s.data_ptr() % 64, sha_t(s)[:16],
                        float(s.abs().max())))
        for off, al, h, mx in res:
            print(f"   offset={off:4d} ptr%64={al:3d} sha={h} absmax={mx:.8g}")
        uniq = {r[2] for r in res}
        print(f"   distinct results across offsets: {len(uniq)}"
              f"  -> {'ALIGNMENT SENSITIVE' if len(uniq) > 1 else 'alignment independent'}")

print("\n=== same test with a CONTIGUOUS q ===")
for NT in (1, 8):
    torch.set_num_threads(NT)
    B, H, D, HW = 64, 32, 20, 64
    base = torch.randn(B * H * HW * D, dtype=torch.float32)
    k = torch.randn(B, H, D, HW)
    res = []
    for off in (0, 4, 8, 16, 32, 64, 128):
        buf = torch.empty(base.numel() + 256, dtype=torch.float32)
        buf[off:off + base.numel()] = base
        t = buf[off:off + base.numel()].view(B, H, HW, D).permute(0, 1, 3, 2).contiguous()
        s = torch.matmul(t, k)
        res.append(sha_t(s)[:16])
    print(f"  threads={NT}: distinct={len(set(res))} -> "
          f"{'ALIGNMENT SENSITIVE' if len(set(res))>1 else 'alignment independent'}")

print("\n=== does the SAME tensor matmul give the same answer twice? ===")
torch.set_num_threads(1)
q = torch.randn(64, 32, 64, 20).permute(0, 1, 3, 2)
k = torch.randn(64, 32, 20, 64)
v = torch.randn(64, 32, 64, 20).permute(0, 1, 3, 2)
print("  matmul(q,k) x5 :", [sha_t(torch.matmul(q, k))[:12] for _ in range(5)])
print("  softmax+matmul x5:", [sha_t(torch.matmul(torch.softmax(torch.matmul(q, k), -1), v))[:12]
                              for _ in range(5)])

print("\n=== does torch.matmul(q,k) differ from a manual float32 einsum? ===")
qh = q.reshape(-1, 20)
kh = k.reshape(-1, 64)
manual = torch.zeros(qh.shape[0], kh.shape[0], dtype=torch.float32)
qh_np = qh.numpy()
kh_np = kh.numpy()
man_np = np.zeros((qh_np.shape[0], kh_np.shape[0]), dtype=np.float32)
for i in range(qh_np.shape[0]):
    man_np[i] = qh_np[i] @ kh_np.T
print("  torch matmul sha:", sha_t(torch.matmul(q, k))[:16])
print("  manual numpy sha:", sha_t(torch.from_numpy(man_np))[:16])
d = (torch.matmul(q, k).reshape(qh.shape[0], kh.shape[0]) - torch.from_numpy(man_np)).abs()
print(f"  maxabs diff = {float(d.max()):.6g}  ndiff = {int((d>0).sum())}/{d.numel()}")
