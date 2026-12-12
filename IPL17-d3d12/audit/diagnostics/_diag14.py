"""Test the stream-padding hypothesis directly, in SEPARATE PROCESSES so the
heap state is identical for every trial.

Each trial: decode the same bitstream N times in one process, with the stream
padded by P bytes.  Report whether it crashes and whether the results are
identical.

Run as:  python _diag14.py <pad_bytes> <reps>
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

PAD = int(sys.argv[1]) if len(sys.argv) > 1 else 0
REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
NT = int(sys.argv[3]) if len(sys.argv) > 3 else 1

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
if PAD:
    ys = ys + b"\x00" * PAD
    zs = zs + b"\x00" * PAD
print(f"pad={PAD} reps={REPS} threads={NT}  ys={len(ys)} zs={len(zs)}", flush=True)

for rep in range(REPS):
    torch.set_num_threads(NT)
    try:
        with torch.inference_mode():
            d = ubransDecoder()
            d.set_stream(zs)
            z = net.decompress_symbols(net.build_indexes_z(size),
                                       net.quantized_cdf_z.cpu().numpy(),
                                       net.cdf_length_z.cpu().numpy(),
                                       net.offset_z.cpu().numpy(), d)
            p = net.h_s(z + net.means_hyper)
            dy = ubransDecoder()
            dy.set_stream(ys)
            y = net.decompress_hpcm(
                p, net.y_spatial_prior_adaptor_list_s1, net.y_spatial_prior_s1_s2,
                net.y_spatial_prior_adaptor_list_s2, net.y_spatial_prior_s1_s2,
                net.y_spatial_prior_adaptor_list_s3, net.y_spatial_prior_s3,
                net.adaptive_params_list, net.context_net, dy)
            xx = net.g_s(y).clamp_(0, 1)
        print(f"  rep {rep}: y={sha_t(y)[:16]} x={sha_t(xx)[:16]}", flush=True)
    except Exception as e:
        print(f"  rep {rep}: EXCEPTION {type(e).__name__}: {e}", flush=True)
        break
    del z, p, y, xx
    gc.collect()
print("DONE", flush=True)
