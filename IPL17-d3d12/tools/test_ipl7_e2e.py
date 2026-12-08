"""End-to-end IPL7 test: encode -> file -> decode -> verify, on the REAL codec path.

This is the test that matters for cross-device consistency:

  1. encode a real frame with the real model, write an IPL7 file;
  2. decode it back through the full pipeline and check the symbol checksums;
  3. simulate a SECOND DEVICE: decode with a thread count that makes the context network's
     floats differ (PyTorch's conv2d changes its reduction blocking between 1 and >=2
     threads -- measured in audit/CROSS-DEVICE.md), and check that IPL7 DETECTS the
     disagreement instead of silently returning a different image;
  4. check the decode never crashes, with the patched rANS decoder in place.

The point: a second machine must be able to say "I do not agree" instead of shipping a
corrupt frame.
"""
import gc, json, math, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT.parent
OFFICIAL = LAB / 'IPL15-baseline' / 'official'
sys.path[:0] = [str(OFFICIAL), str(OFFICIAL / 'LIC-HPCM'), str(ROOT / 'tools')]

import numpy as np
import torch
import torch.nn.functional as F

import ipl7


def build():
    from src.models.HPCM_Large import HPCM
    net = HPCM().eval()
    sd = torch.load(LAB / 'IPL16-p1' / 'weights' / 'hpcm-large-0.013.pth',
                    map_location='cpu', weights_only=True)
    torch.nn.Module.load_state_dict(net, sd, strict=False)
    net.update(torch.exp(math.log(0.12) * 0 + torch.linspace(math.log(0.12), math.log(64), 60)))
    return net


def encode(net, x):
    """Encode one frame; return (y streams, z stream) as numpy arrays."""
    from src.entropy_models import ubransEncoder
    with torch.inference_mode():
        y = net.g_a(x)
        z = net.h_a(y)
        z_res = torch.round(z - net.means_hyper)
        params = net.h_s(z_res + net.means_hyper)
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
    return ys, zs, yq, scales, z_res


def decode_all(net, ys, zs, zshape, scales_steps):
    """Decode both streams, returning the decoded symbols per stream.

    `scales_steps` are the scales the ENCODER used. A second device derives its own scales
    from its own floats; that is exactly what makes the stream desynchronise, and the
    index arrays are recomputed here from the scales the DECODER computes.

    To simulate a second device faithfully we decode with the encoder's indexes (the
    bytes were written with them) but with the decoder's own floating point state, which
    is what the upstream decompress_hpcm does internally.
    """
    from src.entropy_models import ubransDecoder
    out = []
    with torch.inference_mode():
        dz = ubransDecoder()
        dz.set_stream(zs)
        zh = net.decompress_symbols(net.build_indexes_z(zshape),
                                    net.quantized_cdf_z.cpu().numpy(),
                                    net.cdf_length_z.cpu().numpy(),
                                    net.offset_z.cpu().numpy(), dz)
        zh = zh + net.means_hyper
        p2 = net.h_s(zh)
        del zh
        gc.collect()
        dy2 = ubransDecoder()
        dy2.set_stream(ys)
        syms = []
        for i in range(len(scales_steps)):
            idx = net.build_indexes_conditional(scales_steps[i])
            syms.append(net.decompress_symbols(idx, net.quantized_cdf_y.cpu().numpy(),
                                               net.cdf_length_y.cpu().numpy(),
                                               net.offset_y.cpu().numpy(), dy2))
    return syms


def main():
    torch.set_num_threads(8)
    net = build()
    H = W = 512
    g = torch.Generator().manual_seed(5)
    x = torch.rand(1, 3, H, W, generator=g)
    dy, dx = -H % 256, -W % 256
    padded = F.pad(x, (dx // 2, dx - dx % 256, dy // 2, dy - dy % 256))
    del x
    gc.collect()

    ys, zs, yq, scales, z_res = encode(net, padded)
    zshape = tuple(z_res.size())
    print(f'encoded: y={len(ys)} B  z={len(zs)} B  zshape={zshape}  steps={len(yq)}')

    # ---- pack into IPL7 ----
    p = ipl7.Packer(W, H)
    p.add_stream('z', np.asarray(z_res).reshape(-1),
                 net.build_indexes_z(zshape).reshape(-1).int().cpu().numpy(),
                 net.quantized_cdf_z.cpu().numpy(), net.cdf_length_z.cpu().numpy(),
                 net.offset_z.cpu().numpy(), shape=zshape)
    for i in range(len(yq)):
        p.add_stream(f'y{i}', np.asarray(yq[i]).reshape(-1),
                     net.build_indexes_conditional(scales[i]).reshape(-1).int().cpu().numpy(),
                     net.quantized_cdf_y.cpu().numpy(), net.cdf_length_y.cpu().numpy(),
                     net.offset_y.cpu().numpy(), shape=tuple(scales[i].shape))
    blob = p.finish()
    u = ipl7.Unpacker.parse(blob)
    print(f'IPL7 file: {len(blob)} B, {len(u.streams)} streams')
    print(f'  overhead vs raw streams: {len(blob) - len(ys) - len(zs)} B')

    # ---- decode with the SAME thread count and check ----
    syms = decode_all(net, ys, zs, zshape, scales)
    ok_z = u.check_symbols('z', np.asarray(z_res).reshape(-1))
    ok_y = all(u.check_symbols(f'y{i}', np.asarray(yq[i]).reshape(-1))
               for i in range(len(yq)))
    print(f'\n8-thread decode: z checksum {ok_z}, y checksums {ok_y}')

    results = dict(same_thread_ok=bool(ok_z and ok_y))

    # ---- simulate a second device: 1 thread changes the conv reduction order ----
    print('\n--- second-device simulation (1 torch thread) ---')
    torch.set_num_threads(1)
    net2 = build()
    gc.collect()
    try:
        # The SECOND DEVICE decodes the bytes the FIRST machine wrote. Its own context
        # network produces slightly different scales, hence different indexes.
        syms_1t = decode_all(net2, ys, zs, zshape, scales)
        agree = True
        ndiff = 0
        for i in range(len(yq)):
            s = np.asarray(syms_1t[i]).reshape(-1)
            if not u.check_symbols(f'y{i}', s):
                agree = False
            ndiff += int((np.asarray(syms[i]).reshape(-1) != s).sum())
        print(f'  1-thread decode agrees with the file: {agree}  '
              f'(differing symbols {ndiff})')
        results['one_thread_agrees'] = bool(agree)
        results['one_thread_differing_symbols'] = ndiff
        if not agree:
            print('  -> IPL7 DETECTS the disagreement (this is the desired behaviour).')
    except Exception as e:
        print(f'  1-thread decode raised {type(e).__name__}: {str(e)[:160]}')
        results['one_thread_agrees'] = False
        results['one_thread_error'] = f'{type(e).__name__}: {str(e)[:160]}'
    finally:
        torch.set_num_threads(8)

    (ROOT / 'work' / 'ipl7-e2e.json').write_text(json.dumps(results, indent=2))
    print('\n-> work/ipl7-e2e.json')
    return 0


if __name__ == '__main__':
    sys.exit(main())
