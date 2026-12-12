"""Prove the crash mechanism: the rANS decoder reads PAST the end of the
stream buffer when the conditional-CDF index is even slightly wrong.

The C++ decoder (rans_interface.cpp:172-178) keeps a raw uint32_t* into the
std::string's heap buffer and reads one more 32-bit word on every
renormalisation (rans64.h:135-138).  The encoder writes exactly the bytes the
decoder consumes -- no padding, no sentinel.

We model the state machine in Python (pure integer arithmetic -> bit-exact
with the C++) and count how far past the buffer the pointer goes:
  (a) with the ENCODER's indexes  -> the pointer should land exactly on the end
  (b) with ONE index flipped      -> the pointer should run past the end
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

# capture the encoder's (symbols, indexes)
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
shape = tuple(enc["shape"])
size = (1, net.scales_hyper.size(1), *shape)

all_idx = torch.cat([i.reshape(-1) for (s, i) in enc_syms[1:]]).int().cpu().numpy()
cdfs = net.quantized_cdf_y.cpu().numpy().astype(np.int64)
csz = net.cdf_length_y.cpu().numpy().astype(np.int64)
L = 1 << 31
PREC = 16
MASK = (1 << PREC) - 1


def model(stream_bytes, indexes, flip_at=None, flip_delta=1, label=""):
    """Model the rANS64 decode; return how many words past the end we read."""
    buf = np.frombuffer(stream_bytes, dtype="<u4")
    x = int(buf[0]) | (int(buf[1]) << 32)
    p = 2
    nwords = buf.shape[0]
    over_at = None
    for i in range(indexes.shape[0]):
        ci = int(indexes[i])
        if flip_at is not None and i == flip_at:
            ci = max(0, min(csz.shape[0] - 1, ci + flip_delta))
        row = cdfs[ci]
        sz = int(csz[ci])
        cum = x & MASK
        s = -1
        lo = 0
        hi = sz
        while lo < hi:                    # binary search for the CDF row
            mid = (lo + hi) // 2
            if int(row[mid]) > cum:
                hi = mid
            else:
                lo = mid + 1
        s = lo - 1
        if s < 0:
            s = 0
        if s + 1 >= row.shape[0]:
            return dict(label=label, over_read_words=None, over_at=i,
                        fatal="cdf row overrun", nwords=nwords)
        start = int(row[s])
        freq = int(row[s + 1]) - start
        if freq <= 0:
            return dict(label=label, over_read_words=None, over_at=i,
                        fatal="zero frequency", nwords=nwords)
        x = freq * (x >> PREC) + (x & MASK) - start
        if x < L:
            if p >= nwords:
                over_at = i
                # the C++ would read **pptr here -> out of bounds
                return dict(label=label, over_read_words=p - nwords + 1,
                            over_at=i, fatal="READ PAST END OF BUFFER",
                            nwords=nwords, symbols=i)
            x = (x << 32) | int(buf[p])
            p += 1
    return dict(label=label, over_read_words=0, over_at=None, fatal=None,
                nwords=nwords, symbols=indexes.shape[0], final_pointer=p)


print("y stream:", len(ys), "bytes =", len(ys) // 4, "words", flush=True)
r = model(ys, all_idx, label="encoder indexes")
print("  (a) encoder indexes :", r, flush=True)

print("\nflipping ONE index by +1 at various positions:", flush=True)
for at in (0, 1000, 100000, 700000, 1310719):
    r = model(ys, all_idx, flip_at=at, flip_delta=1, label=f"flip@{at}")
    print(f"  flip@{at:8d}: over_read_words={r.get('over_read_words')} "
          f"fatal={r.get('fatal')} at_symbol={r.get('over_at')}", flush=True)

print("\nflipping ONE index by -1:", flush=True)
for at in (0, 100000, 700000):
    r = model(ys, all_idx, flip_at=at, flip_delta=-1, label=f"flip@{at}")
    print(f"  flip@{at:8d}: over_read_words={r.get('over_read_words')} "
          f"fatal={r.get('fatal')} at_symbol={r.get('over_at')}", flush=True)
