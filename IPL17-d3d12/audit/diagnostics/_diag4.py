"""Is the rANS decode of the FULL y stream deterministic, and does the decoder
read past the end of the stream buffer?

E1 only decoded 4096 symbols (a prefix).  The full y stream has 1,310,720
symbols.  The decoder reads the stream with a raw uint32_t* pointer
(rans_interface.cpp:172-178  set_stream) and Rans64DecAdvance reads one word
whenever the state renormalises (rans64.h:135-138).  If the decoder ever
requests a word beyond the end of std::string's heap buffer it reads HEAP
GARBAGE, which differs from run to run -> different symbols -> different
pixels, and eventually an access violation.
"""
import sys, math, hashlib, gc, ctypes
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

# capture encoder symbols + indexes
enc_syms, enc_idx = [], []
orig_bi = net.build_indexes_conditional
orig_cs = net.compress_symbols
net.build_indexes_conditional = lambda s: (lambda r: (enc_idx.append(r.clone()), r)[1])(orig_bi(s))
net.compress_symbols = lambda s, i, *a: (enc_syms.append((s.clone(), i.clone())), orig_cs(s, i, *a))[1]
with torch.inference_mode():
    enc = net.compress(x)
net.build_indexes_conditional = orig_bi
net.compress_symbols = orig_cs
ys, zs = enc["strings"][0], enc["strings"][1]
print("ys bytes", len(ys), "-> words", len(ys) // 4, " remainder", len(ys) % 4, flush=True)

# flatten the encoder's y symbols and indexes into one long stream, in order
all_syms = torch.cat([s.reshape(-1) for (s, i) in enc_syms[1:]])
all_idx = torch.cat([i.reshape(-1) for (s, i) in enc_syms[1:]])
print("total y symbols", all_syms.numel(), flush=True)

# decode the WHOLE y stream with the encoder's indexes
def decode_full(idx_tensor, stream, label):
    d = ubransDecoder()
    d.set_stream(stream)
    out = d.decode_stream(idx_tensor.reshape(-1).int().cpu().numpy(),
                          net.quantized_cdf_y.cpu().numpy(),
                          net.cdf_length_y.cpu().numpy(),
                          net.offset_y.cpu().numpy())
    return out


print("\n=== full-stream decode with the ENCODER's indexes, 4 runs ===", flush=True)
ref = None
for i in range(4):
    try:
        out = decode_full(all_idx, ys, f"run{i}")
        h = hashlib.sha256(out.tobytes()).hexdigest()[:16]
        eq = "" if ref is None else f" same_as_run0={np.array_equal(out, ref)}"
        if ref is None:
            ref = out.copy()
        print(f"  run {i}: sha={h} first8={out[:8].tolist()}{eq}", flush=True)
    except Exception as e:
        print(f"  run {i}: FAILED {type(e).__name__} {e}", flush=True)
        break
    gc.collect()

print("\n=== compare against the encoder's symbols ===", flush=True)
try:
    out = decode_full(all_idx, ys, "cmp")
    enc_flat = all_syms.int().numpy()
    dec_flat = out.astype(np.int32)
    print("  n =", enc_flat.size, " ndiff =", int((enc_flat != dec_flat).sum()), flush=True)
    print("  first 12 encoder:", enc_flat[:12].tolist(), flush=True)
    print("  first 12 decoder:", dec_flat[:12].tolist(), flush=True)
except Exception as e:
    print("  FAILED", type(e).__name__, e, flush=True)

print("\n=== decode with the DECODER's own indexes (index computed from floats) ===", flush=True)
# Reconstruct the decoder's index tensors by replaying the decode with the
# stubbed symbol decoder, then use them for a raw full-stream decode.
y_syms = [s for (s, i) in enc_syms[1:]]
state = {"i": 0}
dec_idx_list = []
orig_ds = net.decompress_symbols


def patched_ds(indexes, *a):
    k = state["i"]
    state["i"] += 1
    if k == 0:
        return orig_ds(indexes, *a)
    return y_syms[k - 1].clone()


def patched_bi(scales):
    r = orig_bi(scales)
    dec_idx_list.append(r.clone())
    return r


net.decompress_symbols = patched_ds
net.build_indexes_conditional = patched_bi
with torch.inference_mode():
    d = ubransDecoder()
    d.set_stream(zs)
    size = (1, net.scales_hyper.size(1), *enc["shape"])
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
net.decompress_symbols = orig_ds
net.build_indexes_conditional = orig_bi
all_dec_idx = torch.cat([t.reshape(-1) for t in dec_idx_list])
print("  decoder index count", all_dec_idx.numel(), flush=True)
for i in range(4):
    try:
        out = decode_full(all_dec_idx, ys, f"dec-run{i}")
        h = hashlib.sha256(out.tobytes()).hexdigest()[:16]
        print(f"  run {i}: sha={h} first8={out[:8].tolist()}", flush=True)
    except Exception as e:
        print(f"  run {i}: FAILED {type(e).__name__} {e}", flush=True)
        break
    gc.collect()

print("\n=== how many words does the decoder consume? ===", flush=True)
# Re-implement the rANS64 decode in python to count the reads.  Pure integer,
# so it is exact.  We only need the COUNT, so we can stop early once the state
# has consumed everything.
L = 1 << 31
prec = 16


def count_consumed(stream_bytes, cdfs, cdf_sizes, offsets, indexes, cap=None):
    buf = np.frombuffer(stream_bytes, dtype="<u4")
    x = int(buf[0]) | (int(buf[1]) << 32)
    p = 2
    reads = 2
    for i in range(indexes.shape[0]):
        ci = int(indexes[i])
        cdf_begin = cdfs[ci]
        cdf_end = cdf_begin + cdf_sizes[ci]
        cum = x & ((1 << prec) - 1)
        s = -1
        for j in range(cdf_end - cdf_begin):
            if cdf_begin + j > cum:
                s = j - 1
                break
        start = int(cdfs[ci + s])
        freq = int(cdfs[ci + s + 1]) - start
        x = freq * (x >> prec) + (x & ((1 << prec) - 1)) - start
        if x < L:
            if p >= buf.shape[0]:
                return reads, p, True   # OVER-READ
            x = (x << 32) | int(buf[p])
            p += 1
            reads += 1
        if cap and i >= cap:
            break
    return reads, p, False


cdfs = net.quantized_cdf_y.cpu().numpy()
cdf_sizes = net.cdf_length_y.cpu().numpy()
offsets = net.offset_y.cpu().numpy()
# use the ENCODER's indexes (known correct) for the count
reads, p, over = count_consumed(ys, cdfs, cdf_sizes, offsets,
                                 all_idx.int().cpu().numpy())
print(f"  encoder-index decode: words read={reads}  final pointer={p}  "
      f"stream words={len(ys)//4}  OVER-READ={over}", flush=True)
