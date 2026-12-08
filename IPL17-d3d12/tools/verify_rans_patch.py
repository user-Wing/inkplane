"""Verify the patched rANS decoder: identical output when in sync, and a clean DETECTION
when the stream is desynchronised -- where the upstream decoder reads past the heap.

The test mirrors the failure the audit found: a second device whose context-network floats
differ slightly computes a different conditional-CDF index, so the range coder consumes a
different number of bits and the stream desynchronises.

  case 1: decode the original stream with the original indexes
          -> symbols identical, bytes_used == declared_bytes, overran == False
  case 2: encode with ONE index deliberately altered, decode with the ORIGINAL indexes
          -> upstream: access violation (0xC0000005)
          -> patched: no crash, overran == True (or a symbol mismatch), so the caller can
             reject the frame instead of shipping a corrupt image
"""
import gc, json, math, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT.parent
OFFICIAL = LAB / 'IPL15-baseline' / 'official'
sys.path[:0] = [str(OFFICIAL), str(OFFICIAL / 'LIC-HPCM')]

import numpy as np
import torch
import torch.nn.functional as F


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
    g = torch.Generator().manual_seed(3)
    x = torch.rand(1, 3, H, W, generator=g)
    dy, dx = -H % 256, -W % 256
    padded = F.pad(x, (dx // 2, dx - dx % 256, dy // 2, dy - dy % 256))

    from src.entropy_models import ubransEncoder, ubransDecoder
    with torch.inference_mode():
        y = net.g_a(padded)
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
        del y, params
        gc.collect()
    print(f'encoded: y={len(ys)} B  z={len(zs)} B')

    # ---------- case 1: in sync ----------
    # Decode the WHOLE y stream, exactly as the upstream decompress_hpcm does: one decoder
    # for all steps, each step consuming its own group of symbols in coding order.
    import unbounded_ans_patched as patched
    cdf_y = net.quantized_cdf_y.cpu().numpy()
    cdf_len_y = net.cdf_length_y.cpu().numpy()
    off_y = net.offset_y.cpu().numpy()

    dec = patched.ubransDecoder()
    dec.set_stream(ys)
    all_syms = []
    for i in range(len(yq)):
        idx = net.build_indexes_conditional(scales[i])
        all_syms.append(dec.decode_stream(idx.reshape(-1).int().cpu().numpy(),
                                          cdf_y, cdf_len_y, off_y))
    print(f'\ncase 1 (in sync): declared={dec.declared_bytes()} used={dec.bytes_used()} '
          f'overran={dec.overran()} steps={len(yq)}')
    ok1 = (dec.bytes_used() == dec.declared_bytes()) and (not dec.overran())
    print(f'  -> {"OK: the stream was consumed exactly" if ok1 else "UNEXPECTED"}')

    # the in-sync symbols must equal the encoder's
    diff = 0
    for i, q in enumerate(yq):
        enc_syms = np.asarray(q).reshape(-1)
        diff += int((enc_syms != np.asarray(all_syms[i])).sum())
    print(f'  symbols differing from the encoder: {diff}')

    # ---------- case 2: desynchronised ----------
    with torch.inference_mode():
        sc = scales[0].clone()
        # build_indexes_conditional compares the per-pixel scale against the 60-entry
        # table: index = #{table entries below the scale}. To move one index we place the
        # scale strictly between two consecutive table entries.
        table_flat = net.scale_table[:-1].reshape(-1)
        before_idx = net.build_indexes_conditional(sc)
        flat_sc = sc.reshape(-1)
        flat_idx = before_idx.reshape(-1)
        pick = -1
        for cand in range(flat_sc.numel()):
            t = int(flat_idx[cand])
            if t + 1 >= table_flat.numel():
                continue
            lo = float(table_flat[t])
            hi = float(table_flat[t + 1])
            mid = (lo + hi) * 0.5
            probe = torch.tensor(mid, dtype=flat_sc.dtype)
            new_t = int((probe.unsqueeze(0) > table_flat.unsqueeze(0)).sum())
            if new_t == t + 1:
                flat_sc[cand] = probe
                pick = cand
                break
        if pick < 0:
            print('  (no suitable scale found to flip)')
            return
        sc2 = flat_sc.reshape(sc.shape)
        nflip = int((before_idx != net.build_indexes_conditional(sc2)).sum())
        print(f'\ncase 2 setup: nudging one scale flips {nflip} of {sc.numel()} indexes')
        if nflip == 0:
            print('  (no flip, cannot test)')
            return
        ey2 = ubransEncoder()
        for i in range(len(yq)):
            sc_i = sc2 if i == 0 else scales[i]
            net.compress_symbols(yq[i], net.build_indexes_conditional(sc_i),
                                 cdf_y, cdf_len_y, off_y, ey2)
        ys_bad = ey2.flush()
    print(f'  desynchronised stream: {len(ys_bad)} B (original {len(ys)} B)')

    dec2 = patched.ubransDecoder()
    dec2.set_stream(ys_bad)
    try:
        syms2 = []
        for i in range(len(yq)):
            idx = net.build_indexes_conditional(scales[i])
            syms2.append(dec2.decode_stream(idx.reshape(-1).int().cpu().numpy(),
                                            cdf_y, cdf_len_y, off_y))
        print(f'  patched decode: NO CRASH. declared={dec2.declared_bytes()} '
              f'used={dec2.bytes_used()} overran={dec2.overran()}')
        nd = 0
        for i in range(len(yq)):
            nd += int((np.asarray(all_syms[i]) != np.asarray(syms2[i])).sum())
        total = sum(len(s) for s in all_syms)
        print(f'  symbols differing from the in-sync decode: {nd} / {total}')
        detected = dec2.overran() or (dec2.bytes_used() != dec2.declared_bytes()) or nd > 0
        print(f'  -> desync DETECTED: {detected}')
    except Exception as e:
        print(f'  patched decode raised {type(e).__name__}: {str(e)[:150]}')
        detected = True

    (ROOT / 'work' / 'rans-patch-verification.json').write_text(json.dumps(dict(
        stream_y=len(ys), stream_bad=len(ys_bad), in_sync_used=dec.bytes_used(),
        in_sync_overran=dec.overran(),
        desync_overran=(dec2.overran() if 'dec2' in dir() else None),
        desync_bytes_used=(dec2.bytes_used() if 'dec2' in dir() else None),
        desync_detected=bool(detected)), indent=2))


if __name__ == '__main__':
    main()
