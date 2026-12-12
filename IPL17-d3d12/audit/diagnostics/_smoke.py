import sys, math, time
from pathlib import Path

OFFICIAL = Path(r'IPL15-baseline\official')
LARGE_W = Path(r'IPL16-p1\weights')
sys.path[:0] = [str(OFFICIAL), str(OFFICIAL / 'LIC-HPCM')]

import torch
from src.models.HPCM_Large import HPCM

net = HPCM().eval()
sd = torch.load(LARGE_W / 'hpcm-large-0.013.pth', map_location='cpu', weights_only=True)
r = net.load_state_dict(sd, strict=False)
print('load result', r)
net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
print('cdf_y', net.quantized_cdf_y.shape, 'cdf_length_y', net.cdf_length_y.shape)
print('scale_table[:4]', net.scale_table[:4].tolist())
print('offsets', net.offset_y[:4].tolist())

torch.manual_seed(0)
x = torch.rand(1, 3, 1024, 1024)
t = time.perf_counter()
with torch.inference_mode():
    enc = net.compress(x)
print('encode s', round(time.perf_counter() - t, 2), 'ys', len(enc['strings'][0]), 'zs', len(enc['strings'][1]), 'shape', enc['shape'])
t = time.perf_counter()
with torch.inference_mode():
    dec = net.decompress(enc['strings'], enc['shape'])
print('decode s', round(time.perf_counter() - t, 2), 'x_hat', dec['x_hat'].shape)
