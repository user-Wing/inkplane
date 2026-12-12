"""DECISIVE (memory-light): is attn_s3 nondeterministic for IDENTICAL inputs?

We capture only the HASHES of attn_s3's inputs and output across several
decodes (no tensor copies -> no OOM).  Then, separately, we replay ONE captured
input pair through attn_s3 to see whether identical inputs give identical
outputs.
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

torch.manual_seed(0)
np.random.seed(0)


def sha_t(t):
    if not torch.is_tensor(t):
        t = torch.as_tensor(t)
    return hashlib.sha256(np.ascontiguousarray(t.detach().cpu().numpy()).tobytes()).hexdigest()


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

with torch.inference_mode():
    enc = net.compress(x)
ys, zs = enc["strings"][0], enc["strings"][1]
shape = tuple(enc["shape"])
size = (1, net.scales_hyper.size(1), *shape)
del x, enc
gc.collect()


def decode(nt):
    torch.set_num_threads(nt)
    caps = []

    def hook(mod, inp, out):
        caps.append((sha_t(inp[0]), sha_t(inp[1]), sha_t(out)))

    h = net.attn_s3.register_forward_hook(hook)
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
        xx = net.g_s(y).clamp_(0, 1)
    h.remove()
    return caps, sha_t(xx)


print("=== attn_s3 input/output hashes across 4 decodes at 1 thread ===", flush=True)
allcaps = []
for i in range(4):
    caps, xsha = decode(1)
    allcaps.append(caps)
    print(f"  run {i}: x_hat={xsha[:16]}  calls={len(caps)}", flush=True)
    gc.collect()

n = min(len(c) for c in allcaps)
for k in range(n):
    xs = [allcaps[i][k][0] for i in range(4)]
    hs = [allcaps[i][k][1] for i in range(4)]
    os_ = [allcaps[i][k][2] for i in range(4)]
    same_in = len(set(xs)) == 1 and len(set(hs)) == 1
    same_out = len(set(os_)) == 1
    print(f"  call {k}: inputs_same={same_in}  outputs_same={same_out}  "
          f"out_shas={[s[:10] for s in os_]}", flush=True)

print("\n=== replay: feed the SAME tensors to attn_s3 repeatedly ===", flush=True)
# Rebuild one real (x_t, h_prev) pair by running the decode once with capture
# of ONLY the last call's inputs.
saved = {}


def hook2(mod, inp, out):
    saved["xt"] = inp[0].detach().clone()
    saved["hp"] = inp[1].detach().clone()


h = net.attn_s3.register_forward_hook(hook2)
decode(1)
h.remove()
xt, hp = saved["xt"], saved["hp"]
print("  xt", tuple(xt.shape), "hp", tuple(hp.shape), flush=True)
for nt in (1, 2, 8):
    torch.set_num_threads(nt)
    with torch.inference_mode():
        reps = [sha_t(net.attn_s3(xt, hp))[:16] for _ in range(4)]
    print(f"  threads={nt}: {reps}  stable={len(set(reps))==1}", flush=True)
    gc.collect()

print("\n=== sub-operations of the cell on the captured inputs ===", flush=True)
from einops import rearrange
ws = net.attn_s3.window_size
with torch.inference_mode():
    xi = rearrange(xt, 'b c (w1 p1) (w2 p2)  -> (b w1 w2) c p1 p2', p1=ws, p2=ws)
    hi = rearrange(hp, 'b c (w1 p1) (w2 p2)  -> (b w1 w2) c p1 p2', p1=ws, p2=ws)
    for nt in (1, 8):
        torch.set_num_threads(nt)
        cq = [sha_t(net.attn_s3.conv_q(xi))[:12] for _ in range(2)]
        ck = [sha_t(net.attn_s3.conv_k(hi))[:12] for _ in range(2)]
        cv = [sha_t(net.attn_s3.conv_v(hi))[:12] for _ in range(2)]
        print(f"  threads={nt}: conv_q={cq} conv_k={ck} conv_v={cv}", flush=True)
    q = net.attn_s3.conv_q(xi)
    k = net.attn_s3.conv_k(hi)
    v = net.attn_s3.conv_v(hi)
    B, C, H, W = q.size()
    q2 = q.view(B, net.attn_s3.num_heads, net.attn_s3.head_dim, H * W).permute(0, 1, 3, 2)
    k2 = k.view(B, net.attn_s3.num_heads, net.attn_s3.head_dim, H * W)
    v2 = v.view(B, net.attn_s3.num_heads, net.attn_s3.head_dim, H * W).permute(0, 1, 3, 2)
    for nt in (1, 8):
        torch.set_num_threads(nt)
        sc = [sha_t(torch.matmul(q2, k2))[:12] for _ in range(2)]
        print(f"  threads={nt}: matmul(q,k)={sc}", flush=True)
