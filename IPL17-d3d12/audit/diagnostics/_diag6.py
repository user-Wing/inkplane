"""Find the FIRST module whose output differs between two decodes of the same
bitstream at the same thread count.

Uses forward hooks on every submodule, so we get a hash per layer.
"""
import sys, math, hashlib, gc, json, os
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
torch.save({"ys": ys, "zs": zs, "shape": shape}, Path(__file__).with_name("_stream.pt"))


def decode(nt):
    torch.set_num_threads(nt)
    log = []
    handles = []
    counter = {"n": 0}

    def mk_hook(name):
        def hook(mod, inp, out):
            if torch.is_tensor(out):
                log.append((name, out.detach().clone()))
            elif isinstance(out, (tuple, list)) and out and torch.is_tensor(out[0]):
                for i, o in enumerate(out):
                    if torch.is_tensor(o):
                        log.append((f"{name}[{i}]", o.detach().clone()))
        return hook

    for name, mod in net.named_modules():
        handles.append(mod.register_forward_hook(mk_hook(name)))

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
        x_hat = net.g_s(y).clamp_(0, 1)
    for h in handles:
        h.remove()
    return log, z, params, y, x_hat


nt = int(sys.argv[1]) if len(sys.argv) > 1 else 1
nrun = int(sys.argv[2]) if len(sys.argv) > 2 else 3
runs = []
for i in range(nrun):
    log, z, p, y, xx = decode(nt)
    runs.append(log)
    print(f"run {i}: x sha={sha_t(xx)[:16]}  y sha={sha_t(y)[:16]}  "
          f"z sha={sha_t(z)[:16]}  p sha={sha_t(p)[:16]}", flush=True)
    gc.collect()

n = min(len(r) for r in runs)
print(f"\nhook entries per run: {len(runs[0])}")
found = False
for i in range(n):
    names = [r[i][0] for r in runs]
    tensors = [r[i][1] for r in runs]
    shas = [sha_t(t) for t in tensors]
    if len(set(shas)) > 1:
        print(f"\n*** FIRST DIVERGENCE at hook #{i}: {names[0]} ***")
        print("    shapes:", [tuple(t.shape) for t in tensors])
        print("    shas  :", [s[:16] for s in shas])
        for j in range(1, len(tensors)):
            d = (tensors[0].float() - tensors[j].float()).abs()
            print(f"    run0 vs run{j}: maxabs={float(d.max()):.6g} "
                  f"meanabs={float(d.mean()):.6g} ndiff={int((d>0).sum())}/{d.numel()}")
            nz = (d > 0).nonzero()
            if len(nz):
                k = nz[0]
                idx = tuple(int(v) for v in k)
                a0 = float(tensors[0][idx])
                aj = float(tensors[j][idx])
                print(f"      first differing element {idx}: {a0!r} vs {aj!r}")
        found = True
        break
if not found:
    print("\nno divergence in any hooked module output")
