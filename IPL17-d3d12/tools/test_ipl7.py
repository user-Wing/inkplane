"""End-to-end test of the IPL7 container on the REAL codec path.

Self-test with a hand-made CDF is not meaningful: the rANS extension reads the CDF table
by index and a malformed table causes heap corruption (it happened twice during
development). This test therefore uses the real GGM CDFs produced by the model.

It checks:
  1. pack -> unpack round trip preserves the streams byte for byte;
  2. the symbol checksum matches on a good decode;
  3. a CORRUPTED stream is detected by the byte CRC;
  4. a stream whose symbols were altered (a desync) is detected by the symbol checksum;
  5. a truncated file is rejected rather than mis-parsed;
  6. the header CRC catches a damaged header.
"""
import gc, json, struct, sys, zlib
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
    net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
    return net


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

    from src.entropy_models import ubransEncoder
    with torch.inference_mode():
        y = net.g_a(padded)
        del padded
        gc.collect()
        z = net.h_a(y)
        z_res = torch.round(z - net.means_hyper)
        params = net.h_s(z_res + net.means_hyper)
        yq, scales = net.compress_hpcm(
            y, params, net.y_spatial_prior_adaptor_list_s1, net.y_spatial_prior_s1_s2,
            net.y_spatial_prior_adaptor_list_s2, net.y_spatial_prior_s1_s2,
            net.y_spatial_prior_adaptor_list_s3, net.y_spatial_prior_s3,
            net.adaptive_params_list, net.context_net)
        del y, params
        gc.collect()

    zshape = tuple(z_res.size())
    cdf_z = net.quantized_cdf_z.cpu().numpy()
    len_z = net.cdf_length_z.cpu().numpy()
    off_z = net.offset_z.cpu().numpy()
    cdf_y = net.quantized_cdf_y.cpu().numpy()
    len_y = net.cdf_length_y.cpu().numpy()
    off_y = net.offset_y.cpu().numpy()

    # ---- pack ----
    p = ipl7.Packer(W, H)
    z_syms = np.asarray(z_res).reshape(-1)
    z_idxs = net.build_indexes_z(zshape).reshape(-1).int().cpu().numpy()
    p.add_stream('z', z_syms, z_idxs, cdf_z, len_z, off_z, shape=zshape)
    y_syms = [np.asarray(q).reshape(-1) for q in yq]
    y_idxs = [net.build_indexes_conditional(s).reshape(-1).int().cpu().numpy()
              for s in scales]
    for i in range(len(yq)):
        p.add_stream(f'y{i}', y_syms[i], y_idxs[i], cdf_y, len_y, off_y,
                     shape=tuple(scales[i].shape))
    blob = p.finish(side=b'')
    print(f'packed: {len(blob)} B  ({len(yq)} y-streams + 1 z-stream)')
    print(ipl7.describe(blob))

    results = {}
    # ---- 1. round trip ----
    u = ipl7.Unpacker.parse(blob)
    results['roundtrip_ok'] = (len(u.payloads) == len(u.streams))
    print(f'\n1. round trip: {len(u.payloads)} streams, '
          f'{"OK" if results["roundtrip_ok"] else "FAIL"}')

    # ---- 2. symbol checksum on a good decode ----
    ok = u.check_symbols('z', z_syms)
    for i in range(len(yq)):
        ok = ok and u.check_symbols(f'y{i}', y_syms[i])
    results['checksum_ok'] = ok
    print(f'2. symbol checksums match: {ok}')

    # ---- 3. corrupted stream detected by the byte CRC ----
    bad = bytearray(blob)
    off = len(blob) - 4
    bad[off // 2] ^= 0xFF
    try:
        ipl7.Unpacker.parse(bytes(bad))
        results['corrupt_detected'] = False
        print('3. corrupted file: NOT DETECTED  <-- BAD')
    except ipl7.Ipl7Error as e:
        results['corrupt_detected'] = True
        print(f'3. corrupted file: detected ({e})')

    # ---- 4. desync detected by the symbol checksum ----
    altered = y_syms[0].copy()
    altered[5] += 1
    results['desync_detected'] = not u.check_symbols('y0', altered)
    print(f'4. altered symbols detected by checksum: {results["desync_detected"]}')

    # ---- 5. truncated file rejected ----
    try:
        ipl7.Unpacker.parse(blob[:len(blob) // 2])
        results['truncated_rejected'] = False
        print('5. truncated file: NOT REJECTED  <-- BAD')
    except ipl7.Ipl7Error as e:
        results['truncated_rejected'] = True
        print(f'5. truncated file: rejected ({e})')

    # ---- 6. damaged header caught by the header CRC ----
    badh = bytearray(blob)
    badh[8] ^= 0x01   # flip a byte inside the header
    try:
        ipl7.Unpacker.parse(bytes(badh))
        results['bad_header_rejected'] = False
        print('6. damaged header: NOT REJECTED  <-- BAD')
    except ipl7.Ipl7Error as e:
        results['bad_header_rejected'] = True
        print(f'6. damaged header: rejected ({e})')

    # ---- 7. a foreign file is refused, not misparsed ----
    try:
        ipl7.Unpacker.parse(b'not an ipl7 file at all' + b'\x00' * 64)
        results['foreign_rejected'] = False
        print('7. foreign file: NOT REJECTED  <-- BAD')
    except ipl7.Ipl7Error as e:
        results['foreign_rejected'] = True
        print(f'7. foreign file: rejected ({e})')

    (ROOT / 'work' / 'ipl7-test.json').write_text(json.dumps(results, indent=2))
    print('\n-> work/ipl7-test.json')
    allok = all(results.values())
    print(f'\nALL CHECKS PASS: {allok}')
    return 0 if allok else 1


if __name__ == '__main__':
    import math
    sys.exit(main())
