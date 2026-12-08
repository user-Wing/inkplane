"""Decisive diagnostic: WHY do repeated decodes of the same bitstream differ?

Hypothesis: the encoder and the decoder compute the conditional-CDF INDEX
differently (base.py:95-100, a step function of a float scale).  A different
index means a different CDF row, which means a different symbol AND a different
rANS state advance, so the whole remainder of the stream desynchronises and the
decoder eventually reads PAST the end of the heap buffer (access violation).

Steps:
  1. capture the encoder's (symbols, indexes) for the y stream
  2. decode the y stream with the ENCODER's indexes -> must reproduce exactly
  3. decode with the DECODER's own indexes -> count the symbols that differ
  4. count how many bytes the decoder consumed vs. the stream length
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
from src.entropy_models import ubransEncoder, ubransDecoder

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

# ---------------- capture the encoder's (symbols, indexes) ----------------
enc_syms = []
enc_idx = []
orig_bi = net.build_indexes_conditional
orig_cs = net.compress_symbols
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
print("encoder captured", len(enc_syms), "compress_symbols calls "
      f"({1} z + {len(enc_syms)-1} y)", flush=True)

# total number of y symbols the encoder wrote
total_y_syms = sum(int(s.numel()) for s, i in enc_syms[1:])
print("total y symbols encoded:", total_y_syms, flush=True)

# ---------------- decode with the ENCODER's own indexes ----------------
def decode_with(index_list, nt, label):
    """Replay the decode using the given per-call index tensors."""
    torch.set_num_threads(nt)
    state = {"i": 0}
    real_bi = net.build_indexes_conditional

    def patched(scales):
        r = real_bi(scales)
        k = state["i"]
        state["i"] += 1
        if index_list is not None and k < len(index_list) and index_list[k] is not None:
            return index_list[k]
        return r

    net.build_indexes_conditional = patched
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
            xx = net.g_s(y).clamp_(0, 1)
    finally:
        net.build_indexes_conditional = real_bi
    print(f"  [{label}] x_hat sha={sha_t(xx)[:16]} y sha={sha_t(y)[:16]}", flush=True)
    return z, params, y, xx


print("\n=== decode with the ENCODER's indexes (should be exact) ===", flush=True)
enc_idx_list = [i for (s, i) in enc_syms[1:]]
decode_with(enc_idx_list, 1, "enc-indexes 1t")

print("\n=== decode with the DECODER's own indexes ===", flush=True)
for nt in (1, 4, 8):
    for rep in range(2):
        decode_with(None, nt, f"own-indexes {nt}t run{rep}")

# ---------------- compare encoder index vs decoder index ----------------
print("\n=== compare encoder index vs decoder index per call ===", flush=True)
dec_idx = []
real_bi = net.build_indexes_conditional
net.build_indexes_conditional = lambda s: (lambda r: (dec_idx.append(r.clone()), r)[1])(real_bi(s))
torch.set_num_threads(1)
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
net.build_indexes_conditional = real_bi

for k, ((s_e, i_e), i_d) in enumerate(zip(enc_syms[1:], dec_idx)):
    n = int((i_e != i_d).sum())
    print(f"  call {k}: n={int(i_e.numel()):8d}  index mismatches={n}", flush=True)
