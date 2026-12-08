"""Why does the SECOND decode of the same bitstream access-violate inside
decompress_symbols (HPCM_Large.py:566)?

Hypothesis A: the rANS decoder reads PAST the end of the stream buffer.
  rans_interface.cpp:172-178  set_stream() keeps a raw uint32_t* into the
  std::string's heap buffer; rans64.h:135-138 reads one more 32-bit word when
  the state renormalises.  The encoder writes only the bytes the decoder
  consumes, so the LAST renormalisation may need one word more than the stream
  holds -> heap over-read -> garbage symbol -> the next symbol's CDF lookup
  reads out of range -> access violation.

Hypothesis B: the symbol decoded at some point falls outside the CDF row that
  the decoder thinks it is using, so `cdfs.at(cdf_idx, s+1)` reads past the
  row.

We test A directly by padding the stream with sentinel words and seeing
whether the crash disappears and the output becomes stable.  If padding fixes
it, the decoder was reading uninitialised heap memory.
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
print("ys bytes", len(ys), "zs bytes", len(zs), flush=True)


def decode(ysb, zsb, nt=1):
    torch.set_num_threads(nt)
    with torch.inference_mode():
        d = ubransDecoder()
        d.set_stream(zsb)
        z = net.decompress_symbols(net.build_indexes_z(size),
                                   net.quantized_cdf_z.cpu().numpy(),
                                   net.cdf_length_z.cpu().numpy(),
                                   net.offset_z.cpu().numpy(), d)
        p = net.h_s(z + net.means_hyper)
        dy = ubransDecoder()
        dy.set_stream(ysb)
        y = net.decompress_hpcm(
            p, net.y_spatial_prior_adaptor_list_s1, net.y_spatial_prior_s1_s2,
            net.y_spatial_prior_adaptor_list_s2, net.y_spatial_prior_s1_s2,
            net.y_spatial_prior_adaptor_list_s3, net.y_spatial_prior_s3,
            net.adaptive_params_list, net.context_net, dy)
        xx = net.g_s(y).clamp_(0, 1)
    return sha_t(y)[:16], sha_t(xx)[:16]


print("\n=== UNPADDED stream: 4 sequential decodes ===", flush=True)
for i in range(4):
    try:
        print(f"  run {i}: {decode(ys, zs)}", flush=True)
    except Exception as e:
        print(f"  run {i}: EXCEPTION {type(e).__name__} {e}", flush=True)
        break
    gc.collect()

print("\n=== PADDED stream (+256 zero bytes): 4 sequential decodes ===", flush=True)
ys_pad = ys + b"\x00" * 256
zs_pad = zs + b"\x00" * 256
for i in range(4):
    try:
        print(f"  run {i}: {decode(ys_pad, zs_pad)}", flush=True)
    except Exception as e:
        print(f"  run {i}: EXCEPTION {type(e).__name__} {e}", flush=True)
        break
    gc.collect()

print("\n=== PADDED stream (+4096 bytes of 0x00): 4 sequential decodes ===", flush=True)
ys_pad2 = ys + b"\x00" * 4096
zs_pad2 = zs + b"\x00" * 4096
for i in range(4):
    try:
        print(f"  run {i}: {decode(ys_pad2, zs_pad2)}", flush=True)
    except Exception as e:
        print(f"  run {i}: EXCEPTION {type(e).__name__} {e}", flush=True)
        break
    gc.collect()

print("\n=== PADDED stream (+65536 bytes): 4 sequential decodes ===", flush=True)
ys_pad3 = ys + b"\x00" * 65536
zs_pad3 = zs + b"\x00" * 65536
for i in range(4):
    try:
        print(f"  run {i}: {decode(ys_pad3, zs_pad3)}", flush=True)
    except Exception as e:
        print(f"  run {i}: EXCEPTION {type(e).__name__} {e}", flush=True)
        break
    gc.collect()
print("DONE", flush=True)
