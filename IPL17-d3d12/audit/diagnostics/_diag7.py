"""Targeted: where does the DECODE diverge between two runs at 1 thread?

The rANS decode is proven deterministic (E1, _diag4) and the conditional-CDF
index tensors are proven identical between encoder and decoder (_diag3).  So
the divergence must be in the float network path.

We hook only the three attention cells and the h_s / g_s modules (few tensors),
and we recompute them TWICE inside ONE decode to see whether the same input
produces two different outputs (which would mean an order-dependent reduction).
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
torch.save({"ys": ys, "zs": zs, "shape": shape}, Path(__file__).with_name("_stream.pt"))


def decode(nt, repeats=2):
    """Decode, and for the attention cells ALSO recompute them in-process so we
    can compare 'same input -> same output' inside a single decode."""
    torch.set_num_threads(nt)
    log = []
    handles = []

    def mk(name, store):
        def hook(mod, inp, out):
            store.append((name, out.detach().clone()))
        return hook

    attn_stores = {}
    for nm in ("attn_s1", "attn_s2", "attn_s3"):
        attn_stores[nm] = []
        handles.append(getattr(net, nm).register_forward_hook(
            mk(nm, attn_stores[nm])))
    hs_store = []
    handles.append(net.h_s.register_forward_hook(mk("h_s", hs_store)))
    gs_store = []
    handles.append(net.g_s.register_forward_hook(mk("g_s", gs_store)))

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
    return log, attn_stores, hs_store, gs_store, z, params, y, x_hat


nt = int(sys.argv[1]) if len(sys.argv) > 1 else 1
nrun = int(sys.argv[2]) if len(sys.argv) > 2 else 3
print(f"threads={nt}", flush=True)
runs = []
for i in range(nrun):
    log, attn_stores, hs, gs, z, p, y, xx = decode(nt)
    runs.append(dict(attn={k: [t.clone() for _, t in v] for k, v in attn_stores.items()},
                     hs=[t.clone() for _, t in hs],
                     gs=[t.clone() for _, t in gs],
                     z=z.clone(), p=p.clone(), y=y.clone(), x=xx.clone()))
    print(f"  run {i}: x={sha_t(xx)[:14]} y={sha_t(y)[:14]} p={sha_t(p)[:14]} "
          f"z={sha_t(z)[:14]} attn1_0={sha_t(attn_stores['attn_s1'][0][1])[:14]}", flush=True)
    gc.collect()

print("\n=== per-layer comparison between runs ===", flush=True)
for i in range(nrun):
    for j in range(i + 1, nrun):
        a, b = runs[i], runs[j]
        line = [f"  run{i} vs run{j}:"]
        line.append(f"z={'SAME' if torch.equal(a['z'], b['z']) else 'DIFF'}")
        line.append(f"p={'SAME' if torch.equal(a['p'], b['p']) else 'DIFF'}")
        for nm in ("attn_s1", "attn_s2", "attn_s3"):
            sa = [sha_t(t) for t in a["attn"][nm]]
            sb = [sha_t(t) for t in b["attn"][nm]]
            nd = sum(1 for x1, x2 in zip(sa, sb) if x1 != x2)
            line.append(f"{nm}:{nd}/{len(sa)}diff")
        line.append(f"y={'SAME' if torch.equal(a['y'], b['y']) else 'DIFF'}")
        line.append(f"x={'SAME' if torch.equal(a['x'], b['x']) else 'DIFF'}")
        print("  " + "  ".join(line), flush=True)
        if not torch.equal(a["p"], b["p"]):
            d = (a["p"] - b["p"]).abs()
            print(f"      params: maxabs={float(d.max()):.6g} ndiff={int((d>0).sum())}/{d.numel()}", flush=True)
