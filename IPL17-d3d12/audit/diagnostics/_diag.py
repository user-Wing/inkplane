"""Locate WHERE and HOW MUCH the decode diverges between two runs of the SAME
process at the SAME thread count.

E5 of sensitivity.py observed, at 1024x1024:
    1t_a != 1t_b != 1t_c   (three different results at 1 thread)
    4t_a == 4t_b == 4t_c == 8t_a == 8t_b == 8t_c   (one stable result)
This script measures the MAGNITUDE of the differences and names the layer
responsible.
"""
import sys, math, hashlib, gc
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
from src.entropy_models import ubransDecoder

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sensitivity import build_model, load_image, z_index_size, sha_t  # noqa

torch.manual_seed(0)
np.random.seed(0)

net = build_model()
x = load_image(Path(r"D:\Animation-Frame\Frames\20X-3840-2160\083de90a97cd18c79b4f5811.png"), 1024)

with torch.inference_mode():
    enc = net.compress(x)
ys, zs = enc["strings"][0], enc["strings"][1]
zshape = tuple(enc["shape"])
size = z_index_size(net, zshape)


def decode(nt):
    torch.set_num_threads(nt)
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
    return z, params, y_hat, x_hat


def cmp(a, b):
    d = (a - b).abs()
    return dict(maxabs=float(d.max()), meanabs=float(d.mean()),
                ndiff=int((d > 0).sum()), numel=int(d.numel()))


print("=== repeat decodes at 1 thread, 6 runs ===")
runs = []
for i in range(6):
    z, p, y, xx = decode(1)
    runs.append((z, p, y, xx))
    print(f"  run {i}: z={sha_t(z)[:10]} p={sha_t(p)[:10]} y={sha_t(y)[:10]} x={sha_t(xx)[:10]}")

names = ["z", "params", "y_hat", "x_hat"]
for k, nm in enumerate(names):
    print(f"\n  --- {nm} ---")
    for i in range(1, 6):
        c = cmp(runs[0][k], runs[i][k])
        print(f"    run0 vs run{i}: {c}")

print("\n=== repeat decodes at 8 threads, 3 runs ===")
runs8 = []
for i in range(3):
    z, p, y, xx = decode(8)
    runs8.append((z, p, y, xx))
    print(f"  run {i}: z={sha_t(z)[:10]} p={sha_t(p)[:10]} y={sha_t(y)[:10]} x={sha_t(xx)[:10]}")
for k, nm in enumerate(names):
    c = cmp(runs8[0][k], runs8[1][k])
    print(f"    8t run0 vs run1 {nm}: {c}")

print("\n=== 1 thread vs 8 threads ===")
for k, nm in enumerate(names):
    c = cmp(runs[0][k], runs8[0][k])
    print(f"    1t vs 8t {nm}: {c}")

print("\n=== does h_s alone reproduce the instability? ===")
torch.set_num_threads(1)
p0 = runs[0][1]
with torch.inference_mode():
    for i in range(4):
        print("   h_s run", i, sha_t(net.h_s(p0))[:16])
    y0 = runs[0][2]
    for i in range(4):
        print("   g_s run", i, sha_t(net.g_s(y0))[:16])
    ctx = torch.randn(1, 960, 16, 16)
    cn = torch.randn(1, 960, 16, 16)
    for i in range(4):
        print("   attn_s1 run", i, sha_t(net.attn_s1(ctx, cn))[:16])
    for i in range(4):
        print("   prior_s1 run", i, sha_t(net.y_spatial_prior_s1(ctx, net.adaptive_params_list[0]))[:16])
