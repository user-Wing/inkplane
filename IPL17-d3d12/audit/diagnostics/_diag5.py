"""Does the rANS decoder read PAST the end of the stream buffer?

rans_interface.cpp:172-178  set_stream() keeps a raw uint32_t* into the
std::string's heap buffer, and rans64.h:135-138 reads one more word whenever
the state renormalises.  If the decoder needs more words than the stream
contains, it reads heap garbage -> nondeterministic symbols, and eventually an
access violation.

This models the state machine exactly in Python (pure integer arithmetic, so
it is bit-exact with the C++) and counts the words consumed.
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
print("ys bytes", len(ys), "= words", len(ys) // 4, "+", len(ys) % 4, "bytes remainder", flush=True)

all_syms = torch.cat([s.reshape(-1) for (s, i) in enc_syms[1:]])
all_idx = torch.cat([i.reshape(-1) for (s, i) in enc_syms[1:]])
print("y symbols:", all_syms.numel(), flush=True)

cdfs = net.quantized_cdf_y.cpu().numpy().astype(np.int64)
cdf_sizes = net.cdf_length_y.cpu().numpy().astype(np.int64)
offsets = net.offset_y.cpu().numpy().astype(np.int64)

L = 1 << 31
PREC = 16
MASK = (1 << PREC) - 1


def model(stream_bytes, indexes, label):
    buf = np.frombuffer(stream_bytes, dtype="<u4")
    x = int(buf[0]) | (int(buf[1]) << 32)
    p = 2
    over = None
    out = np.zeros(indexes.shape[0], dtype=np.int64)
    for i in range(indexes.shape[0]):
        ci = int(indexes[i])
        row = cdfs[ci]
        size = int(cdf_sizes[ci])
        cum = x & MASK
        s = -1
        for j in range(size):
            if int(row[j]) > cum:
                s = j - 1
                break
        if s < 0:
            s = size - 1
        start = int(row[s])
        freq = int(row[s + 1]) - start
        x = freq * (x >> PREC) + (x & MASK) - start
        if x < L:
            if p >= buf.shape[0]:
                over = i
                break
            x = (x << 32) | int(buf[p])
            p += 1
        if row[s + 1] == 1 << PREC and s == size - 2:
            pass
        out[i] = s
    print(f"  [{label}] words available={buf.shape[0]}  pointer reached={p}  "
          f"symbols decoded={i+1}/{indexes.shape[0]}  OVER_READ_AT={over}", flush=True)
    if over is None:
        enc_flat = all_syms.int().numpy()
        # compare model symbols with the encoder's
        ndiff = int((out[:enc_flat.size] != enc_flat).sum())
        print(f"       model vs encoder symbols: ndiff={ndiff}", flush=True)
    return over


print("\n=== model the y-stream decode word consumption ===", flush=True)
model(ys, all_idx.int().cpu().numpy(), "y stream, encoder indexes")

# also the z stream
zsize = (1, net.scales_hyper.size(1), *enc["shape"])
zidx = net.build_indexes_z(zsize).reshape(-1)
zcdfs = net.quantized_cdf_z.cpu().numpy().astype(np.int64)
print("\n=== z stream ===", flush=True)
print("  zs bytes", len(zs), "= words", len(zs) // 4, flush=True)
print("  z symbols", zidx.numel(), flush=True)

print("\n=== margin: how many words of slack does the y stream have? ===", flush=True)
# Encode the same symbols with 1 extra sentinel and see how the length changes.
print("  (the encoder writes exactly the bytes the decoder should read;")
print("   any shortfall means the decoder reads past the buffer)", flush=True)
