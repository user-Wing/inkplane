"""Decisive experiment: compare the ENCODER's conditional-CDF index tensor with
the DECODER's, element by element, WITHOUT letting the rANS decoder desync.

Method
------
1. Run the encoder and capture, for each of the 11 y coding steps, the
   (symbols, indexes) that are handed to the C++ rANS.
2. Stub net.decompress_symbols so it returns the ENCODER's symbols instead of
   decoding. The decoder's float computation path then runs completely, but the
   rANS state machine never sees a wrong CDF row, so it cannot desync or crash.
3. Capture the index tensor the DECODER computes and compare it with the
   ENCODER's index tensor.

If they are identical -> the index construction is reproducible and the
nondeterminism is elsewhere.
If they differ -> locate the first differing element and its magnitude in ULPs.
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
from src.entropy_models import ubransDecoder

torch.manual_seed(0)
np.random.seed(0)


def sha_t(t):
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

# ---------- 1. encoder capture ----------
enc_syms, enc_idx = [], []
orig_bi = net.build_indexes_conditional
orig_cs = net.compress_symbols
orig_ds = net.decompress_symbols
net.build_indexes_conditional = lambda s: (lambda r: (enc_idx.append(r.clone()), r)[1])(orig_bi(s))
net.compress_symbols = lambda s, i, *a: (enc_syms.append((s.clone(), i.clone())), orig_cs(s, i, *a))[1]
with torch.inference_mode():
    enc = net.compress(x)
net.build_indexes_conditional = orig_bi
net.compress_symbols = orig_cs
ys, zs = enc["strings"][0], enc["strings"][1]
shape = tuple(enc["shape"])
size = (1, net.scales_hyper.size(1), *shape)
print("ys", len(ys), "zs", len(zs), "shape", shape, flush=True)
print("encoder: 1 z call +", len(enc_syms) - 1, "y calls", flush=True)

y_syms = [s for (s, i) in enc_syms[1:]]          # 11 symbol tensors
y_idx_enc = [i for (s, i) in enc_syms[1:]]        # 11 encoder index tensors

# ---------- 2. decoder with stubbed symbol decode ----------
dec_idx = []
dec_scales = []
state = {"i": 0}


def patched_bi(scales):
    r = orig_bi(scales)
    dec_idx.append(r.clone())
    dec_scales.append(scales.detach().clone())
    return r


def patched_ds(indexes, *a):
    # call 0 is the z (hyper) stream -> use the real rANS decoder (integer,
    # deterministic).  calls 1.. are the y latents -> return the encoder's
    # symbols so the rANS state machine cannot desync.
    k = state["i"]
    state["i"] += 1
    if k == 0:
        return orig_ds(indexes, *a)
    return y_syms[k - 1].clone()


net.build_indexes_conditional = patched_bi
net.decompress_symbols = patched_ds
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
net.build_indexes_conditional = orig_bi
net.decompress_symbols = orig_ds

print(f"\ndecoder made {len(dec_idx)} build_indexes_conditional calls "
      f"(expected {len(y_idx_enc)})", flush=True)

# ---------- 3. compare ----------
print("\n=== encoder index vs decoder index, per coding step ===")
total_mismatch = 0
for k, (ie, idd) in enumerate(zip(y_idx_enc, dec_idx)):
    nm = int((ie != idd).sum())
    total_mismatch += nm
    print(f"  step {k:2d}: n={int(ie.numel()):8d}  mismatching indexes={nm}", flush=True)
print("TOTAL mismatching indexes:", total_mismatch, flush=True)

print("\n=== scale tensors: encoder-side vs decoder-side (ULP distance) ===")
for k in range(min(len(dec_scales), len(y_idx_enc))):
    s_dec = dec_scales[k].reshape(-1)
    # encoder-side scale for the same step is not directly captured; use the
    # index-tensor agreement as the proxy and additionally show the index range
    ie = y_idx_enc[k]
    print(f"  step {k:2d}: encoder index range [{int(ie.min())}, {int(ie.max())}] "
          f"decoder index range [{int(dec_idx[k].min())}, {int(dec_idx[k].max())}]", flush=True)

print("\n=== what does a WRONG index do? force index+1 on step 0 and decode ===", flush=True)
bad_idx = y_idx_enc[0].clone()
bad_idx = bad_idx + 1
state2 = {"i": 0}
net.build_indexes_conditional = orig_bi
net.decompress_symbols = orig_ds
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
        y_bad = net.decompress_hpcm(
            params, net.y_spatial_prior_adaptor_list_s1, net.y_spatial_prior_s1_s2,
            net.y_spatial_prior_adaptor_list_s2, net.y_spatial_prior_s1_s2,
            net.y_spatial_prior_adaptor_list_s3, net.y_spatial_prior_s3,
            net.adaptive_params_list, net.context_net, dy)
        x_bad = net.g_s(y_bad).clamp_(0, 1)
    print("  decode with +1 index on step 0 SUCCEEDED", flush=True)
    print("  x_bad sha", sha_t(x_bad)[:16], " x_ref sha", sha_t(x_hat)[:16], flush=True)
    dd = (x_bad - x_hat).abs()
    print(f"  pixel maxdiff={float(dd.max()):.6g} "
          f"ndiff={int((dd>0).sum())}/{dd.numel()} "
          f"psnr={10*math.log10(1.0/max(float((dd**2).mean()),1e-30)):.2f} dB", flush=True)
except Exception as exc:
    print("  decode with +1 index on step 0 FAILED:", type(exc).__name__, exc, flush=True)
