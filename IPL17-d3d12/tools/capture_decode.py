"""Capture what the decoder itself computes, by wrapping the upstream decode schedule.

Hand-mirroring upstream's decompress_hpcm is error prone (the mask algebra is subtle).
Instead we MONKEY-PATCH the two upstream methods so they record what they compute:

  * `net.decompress_symbols`  -> records the symbols it produced,
  * `net.combine_for_writing_*` -> records the scales the decoder derived.

The upstream code is unmodified on disk; we only wrap the bound methods at runtime.

This gives us the second device's OWN scales, which is what a real second machine derives
from its own floating point state, and what determines whether the stream desynchronises.
"""
import contextlib
import gc
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT.parent
OFFICIAL = LAB / 'IPL15-baseline' / 'official'
sys.path[:0] = [str(OFFICIAL), str(OFFICIAL / 'LIC-HPCM')]

import numpy as np
import torch


@contextlib.contextmanager
def capture_decode(net):
    """Record the symbols and the per-step scales produced during a decode.

    Yields a dict with:
      'symbols'    list of 1-D int32 arrays, one per coding step (in coding order)
      'scales'     list of the scale tensors the decoder derived (same order)
      'z_symbols'  the decoded hyper-latent symbols
    """
    rec = {'symbols': [], 'scales': [], 'z_symbols': None}

    orig_decompress = net.decompress_symbols
    orig_compress = net.compress_symbols
    orig_s1 = net.combine_for_writing_s1
    orig_s2 = net.combine_for_writing_s2
    orig_s3 = net.combine_for_writing_s3

    def patched_decompress(*args):
        # decompress_symbols is a staticmethod upstream: (indexes, cdf, len, off).
        out = orig_decompress(*args)
        rec['symbols'].append(np.asarray(out.detach().cpu()).reshape(-1))
        return out

    def patched_compress(*args):
        # compress_symbols is a staticmethod upstream: (symbols, indexes, cdf, len, off).
        rec['symbols'].append(np.asarray(args[0].detach().cpu()
                                         if hasattr(args[0], 'detach') else args[0]
                                         ).reshape(-1))
        return orig_compress(*args)

    def wrap_s1(fn):
        def inner(x, *a, **k):
            rec['scales'].append(x.detach().clone())
            return fn(x, *a, **k)
        return inner

    def wrap_s2(fn):
        def inner(x, *a, **k):
            rec['scales'].append(x.detach().clone())
            return fn(x, *a, **k)
        return inner

    def wrap_s3(fn):
        def inner(x, *a, **k):
            rec['scales'].append(x.detach().clone())
            return fn(x, *a, **k)
        return inner

    net.decompress_symbols = patched_decompress
    net.compress_symbols = patched_compress
    net.combine_for_writing_s1 = wrap_s1(orig_s1)
    net.combine_for_writing_s2 = wrap_s2(orig_s2)
    net.combine_for_writing_s3 = wrap_s3(orig_s3)
    try:
        yield rec
    finally:
        net.decompress_symbols = orig_decompress
        net.compress_symbols = orig_compress
        net.combine_for_writing_s1 = orig_s1
        net.combine_for_writing_s2 = orig_s2
        net.combine_for_writing_s3 = orig_s3


def main():
    """Self-test: capture the encoder's and the decoder's scales and compare."""
    torch.set_num_threads(8)
    from src.models.HPCM_Large import HPCM
    net = HPCM().eval()
    sd = torch.load(LAB / 'IPL16-p1' / 'weights' / 'hpcm-large-0.013.pth',
                    map_location='cpu', weights_only=True)
    torch.nn.Module.load_state_dict(net, sd, strict=False)
    net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))

    import torch.nn.functional as F
    H = W = 512
    g = torch.Generator().manual_seed(5)
    x = torch.rand(1, 3, H, W, generator=g)
    dy, dx = -H % 256, -W % 256
    padded = F.pad(x, (dx // 2, dx - dx % 256, dy // 2, dy - dy % 256))
    del x
    gc.collect()

    from src.entropy_models import ubransEncoder, ubransDecoder
    with torch.inference_mode():
        y = net.g_a(padded)
        z = net.h_a(y)
        z_res = torch.round(z - net.means_hyper)
        params = net.h_s(z_res + net.means_hyper)
        with capture_decode(net) as enc_rec:
            yq, scales = net.compress_hpcm(
                y, params, net.y_spatial_prior_adaptor_list_s1, net.y_spatial_prior_s1_s2,
                net.y_spatial_prior_adaptor_list_s2, net.y_spatial_prior_s1_s2,
                net.y_spatial_prior_adaptor_list_s3, net.y_spatial_prior_s3,
                net.adaptive_params_list, net.context_net)
        ez = ubransEncoder()
        net.compress_symbols(z_res, net.build_indexes_z(z_res.size()),
                             net.quantized_cdf_z.cpu().numpy(),
                             net.cdf_length_z.cpu().numpy(),
                             net.offset_z.cpu().numpy(), ez)
        zs = ez.flush()
        ey = ubransEncoder()
        for i in range(len(yq)):
            net.compress_symbols(yq[i], net.build_indexes_conditional(scales[i]),
                                 net.quantized_cdf_y.cpu().numpy(),
                                 net.cdf_length_y.cpu().numpy(),
                                 net.offset_y.cpu().numpy(), ey)
        ys = ey.flush()
    print(f'encode: {len(yq)} steps, y={len(ys)} B z={len(zs)} B')
    print(f'captured during encode: {len(enc_rec["scales"])} scales, '
          f'{len(enc_rec["symbols"])} symbol groups')
    del y, params
    gc.collect()

    # decode with the capture on
    with torch.inference_mode():
        dz = ubransDecoder()
        dz.set_stream(zs)
        zh = net.decompress_symbols(net.build_indexes_z(tuple(z_res.size())),
                                    net.quantized_cdf_z.cpu().numpy(),
                                    net.cdf_length_z.cpu().numpy(),
                                    net.offset_z.cpu().numpy(), dz)
        zh = zh + net.means_hyper
        p2 = net.h_s(zh)
        del zh
        gc.collect()
        with capture_decode(net) as dec_rec:
            dy2 = ubransDecoder()
            dy2.set_stream(ys)
            yh = net.decompress_hpcm(p2, net.y_spatial_prior_adaptor_list_s1,
                                     net.y_spatial_prior_s1_s2,
                                     net.y_spatial_prior_adaptor_list_s2,
                                     net.y_spatial_prior_s1_s2,
                                     net.y_spatial_prior_adaptor_list_s3,
                                     net.y_spatial_prior_s3, net.adaptive_params_list,
                                     net.context_net, dy2)
    print(f'captured during decode: {len(dec_rec["scales"])} scales, '
          f'{len(dec_rec["symbols"])} symbol groups')

    # the decoder's scales must match the encoder's (same machine, same threads)
    nsame = 0
    ndiff = 0
    for a, b in zip(enc_rec['scales'], dec_rec['scales']):
        if a.shape != b.shape:
            continue
        if torch.equal(a, b):
            nsame += 1
        else:
            ndiff += 1
    print(f'scales identical: {nsame}, differing: {ndiff}')
    nsym_same = sum(1 for a, b in zip(enc_rec['symbols'], dec_rec['symbols'])
                    if a.shape == b.shape and np.array_equal(a, b))
    print(f'symbol groups identical: {nsym_same} / {len(enc_rec["symbols"])}')


if __name__ == '__main__':
    main()
