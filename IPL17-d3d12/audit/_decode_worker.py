"""Decode the bitstream once and print the hashes.  Run as a subprocess so a
crash in one configuration does not affect the others, and so every run starts
from an identical heap state.

argv: <stream.pt> <threads> <reps>
"""
import sys
import hashlib
import gc
from pathlib import Path

import numpy as np
import torch

OFFICIAL = Path(r"IPL15-baseline\official")
LIC = OFFICIAL / "LIC-HPCM"
sys.path[:0] = [str(OFFICIAL), str(LIC)]
from src.models.HPCM_Large import HPCM  # noqa: E402
from src.entropy_models import ubransDecoder  # noqa: E402


def sha_t(t):
    return hashlib.sha256(
        np.ascontiguousarray(t.detach().cpu().numpy()).tobytes()).hexdigest()


stream_path, nt, reps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
blob = torch.load(stream_path, map_location="cpu", weights_only=False)
ys, zs, shape = blob["ys"], blob["zs"], tuple(blob["shape"])

net = HPCM().eval()
sd = torch.load(Path(r"IPL16-p1\weights")
                / "hpcm-large-0.013.pth", map_location="cpu", weights_only=True)
net.load_state_dict(sd, strict=False)
net.update(torch.exp(torch.linspace(np.log(0.12), np.log(64), 60)))

size = (1, net.scales_hyper.size(1), *shape)
torch.set_num_threads(nt)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

for rep in range(reps):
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
            x = net.g_s(y).clamp_(0, 1)
        print(f"REP {rep} OK z={sha_t(z)} y={sha_t(y)} x={sha_t(x)}", flush=True)
    except Exception as exc:
        print(f"REP {rep} EXC {type(exc).__name__}: {exc}", flush=True)
        break
    del z, params, y, x
    gc.collect()
print("WORKER_DONE", flush=True)
