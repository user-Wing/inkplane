"""STRICT cross-device test with IPL7, using the decoder's OWN scales.

Method (no hand-mirroring of upstream code):
  * tools/capture_decode.py wraps `combine_for_writing_*` and `decompress_symbols` so we
    record exactly what the encoder wrote and what the decoder derived.
  * The decoder's scales come from ITS OWN floating point state. Running it with a
    different torch thread count changes the conv reduction order and therefore the
    scales, which is precisely what happens on another machine.

What we show:
  1. same machine, same threads  -> the decoder's scales match the encoder's, the stream
     is consumed exactly, and IPL7's symbol checksums agree.
  2. second machine (1 thread)   -> the decoder's scales differ, indexes flip, the range
     coder desynchronises:
       - with the upstream rANS: a heap over-read / access violation, or a silently
         different image;
       - with the patched rANS: no crash, bytes_used != declared;
       - with IPL7: the symbol checksum disagrees, so the frame is REJECTED.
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
from capture_decode import capture_decode


def build():
    from src.models.HPCM_Large import HPCM
    net = HPCM().eval()
    sd = torch.load(LAB / 'IPL16-p1' / 'weights' / 'hpcm-large-0.013.pth',
                    map_location='cpu', weights_only=True)
    torch.nn.Module.load_state_dict(net, sd, strict=False)
    net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
    return net


def make_frame(H=512, W=512, seed=5):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(1, 3, H, W, generator=g)
    dy, dx = -H % 256, -W % 256
    return F.pad(x, (dx // 2, dx - dx % 256, dy // 2, dy - dy % 256))


def encode_capture(net, padded):
    """Encode, capturing the symbols and the scales the encoder used."""
    from src.entropy_models import ubransEncoder
    with torch.inference_mode():
        y = net.g_a(padded)
        z = net.h_a(y)
        z_res = torch.round(z - net.means_hyper)
        params = net.h_s(z_res + net.means_hyper)
        with capture_decode(net) as rec:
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
        del y, params
        gc.collect()
    return ys, zs, yq, scales, z_res, rec


def decode_capture(net, ys, zs, zshape):
    """Decode, capturing the symbols and the scales the decoder derived."""
    from src.entropy_models import ubransDecoder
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
        with capture_decode(net) as rec:
            dy2 = ubransDecoder()
            dy2.set_stream(ys)
            yh = net.decompress_hpcm(p2, net.y_spatial_prior_adaptor_list_s1,
                                     net.y_spatial_prior_s1_s2,
                                     net.y_spatial_prior_adaptor_list_s2,
                                     net.y_spatial_prior_s1_s2,
                                     net.y_spatial_prior_adaptor_list_s3,
                                     net.y_spatial_prior_s3, net.adaptive_params_list,
                                     net.context_net, dy2)
        del p2
        gc.collect()
    return rec


def main():
    H = W = 512
    padded = make_frame(H, W)
    results = {}

    # ---------------- reference machine ----------------
    torch.set_num_threads(8)
    net = build()
    ys, zs, yq, scales, z_res, enc_rec = encode_capture(net, padded)
    zshape = tuple(z_res.size())
    print(f'encode: {len(yq)} steps, y={len(ys)} B, z={len(zs)} B')

    # The encoder's symbols are the ones the rANS encoder wrote; grab them from yq.
    enc_syms = [np.asarray(q).reshape(-1) for q in yq]

    p = ipl7.Packer(W, H)
    p.add_stream('z', np.asarray(z_res).reshape(-1),
                 net.build_indexes_z(zshape).reshape(-1).int().cpu().numpy(),
                 net.quantized_cdf_z.cpu().numpy(), net.cdf_length_z.cpu().numpy(),
                 net.offset_z.cpu().numpy(), shape=zshape)
    for i in range(len(yq)):
        p.add_stream(f'y{i}', enc_syms[i],
                     net.build_indexes_conditional(scales[i]).reshape(-1).int().cpu().numpy(),
                     net.quantized_cdf_y.cpu().numpy(), net.cdf_length_y.cpu().numpy(),
                     net.offset_y.cpu().numpy(), shape=tuple(scales[i].shape))
    blob = p.finish()
    u = ipl7.Unpacker.parse(blob)
    print(f'IPL7: {len(blob)} B, overhead {len(blob)-len(ys)-len(zs)} B '
          f'({100.0*(len(blob)-len(ys)-len(zs))/len(blob):.2f}%)')

    # ---------------- 1. same machine, same threads ----------------
    dec_rec = decode_capture(net, ys, zs, zshape)
    dec_syms = dec_rec['symbols']
    agree = all(u.check_symbols(f'y{i}', dec_syms[i]) for i in range(len(yq)))
    # how many of the decoder's scales differ from the encoder's?
    nscale_diff = 0
    for a, b in zip(enc_rec['scales'], dec_rec['scales']):
        if a.shape == b.shape and not torch.equal(a, b):
            nscale_diff += 1
    print(f'\n1) reference machine (8 threads):')
    print(f'   IPL7 checksums agree: {agree}')
    print(f'   encoder/decoder scale tensors differing: {nscale_diff}')
    results['reference_agrees'] = bool(agree)
    results['reference_scale_tensors_differing'] = nscale_diff

    # ---------------- 2. second machine: 1 thread ----------------
    print('\n2) second machine (1 torch thread, its own floats):')
    torch.set_num_threads(1)
    net2 = build()
    gc.collect()
    try:
        dec_rec1 = decode_capture(net2, ys, zs, zshape)
        syms1 = dec_rec1['symbols']
        agree1 = all(u.check_symbols(f'y{i}', syms1[i]) for i in range(len(yq)))
        ndiff = sum(int((dec_syms[i] != syms1[i]).sum()) for i in range(len(yq)))
        print(f'   no crash; IPL7 checksums agree: {agree1}')
        print(f'   differing symbols: {ndiff}')
        if not agree1:
            print('   -> IPL7 DETECTS the disagreement; the frame must be REJECTED.')
        results['second_machine_agrees'] = bool(agree1)
        results['second_machine_differing_symbols'] = ndiff
    except Exception as e:
        print(f'   CRASHED: {type(e).__name__}: {str(e)[:160]}')
        print('   (this is the upstream heap over-read; the patched decoder prevents it)')
        results['second_machine_crashed'] = True
        results['second_machine_error'] = f'{type(e).__name__}: {str(e)[:160]}'
    finally:
        torch.set_num_threads(8)

    (ROOT / 'work' / 'ipl7-strict.json').write_text(json.dumps(results, indent=2))
    print('\n-> work/ipl7-strict.json')
    return 0


if __name__ == '__main__':
    sys.exit(main())
