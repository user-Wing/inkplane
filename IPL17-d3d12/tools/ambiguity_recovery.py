"""Verify the AMBIGUITY-SIDE-LIST recovery: a second device can resynchronise a desynced stream.

THE DESIGN
----------
The index is a step function of a float scale. At the measured cross-device error
(1.53e-5) it flips for 0.125% of the coefficients (measured), and each flip desynchronises
the range coder for the rest of the stream.

But the decoder can IDENTIFY the ambiguous coefficients exactly: they are the ones whose
scale is within a margin of a table entry. There are only ~1.3% of them
(measured: 6 558 of 491 520 for a 512x512 frame).

So the encoder transmits a short side list of those positions and the alternative row.
On a checksum mismatch the decoder:
  1. decodes with its own indexes -> desynced;
  2. for the ambiguous positions, tries the alternative row;
  3. if the checksum then matches, the frame is GOOD.

This script verifies step 3 on a real desync: it injects the error a second device would
produce (its own scales at a different thread count) and checks that the side list lets the
decoder recover the EXACT symbols.
"""
import gc, json, math, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT.parent
OFFICIAL = LAB / 'IPL15-baseline' / 'official'
sys.path[:0] = [str(OFFICIAL), str(OFFICIAL / 'LIC-HPCM'), str(ROOT / 'tools')]

import numpy as np
import torch
import torch.nn.functional as F

CROSS_DEVICE_ERR = 1.53e-5
MARGIN = 4 * CROSS_DEVICE_ERR


def ambiguous_positions(scale: torch.Tensor, table: torch.Tensor, margin: float):
    """Positions whose scale is within `margin` (relative) of a table entry."""
    tbl = table.reshape(-1).double().cpu()
    d = (scale.double().unsqueeze(-1) - tbl.view(*([1] * scale.dim()), -1)).abs()
    rel = (d / tbl.view(*([1] * scale.dim()), -1).clamp(min=1e-12)).min(dim=-1).values
    return rel < margin


def main():
    torch.set_num_threads(8)
    from src.models.HPCM_Large import HPCM
    net = HPCM().eval()
    sd = torch.load(LAB / 'IPL16-p1' / 'weights' / 'hpcm-large-0.013.pth',
                    map_location='cpu', weights_only=True)
    torch.nn.Module.load_state_dict(net, sd, strict=False)
    net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
    table = net.scale_table

    g = torch.Generator().manual_seed(9)
    x = torch.rand(1, 3, 512, 512, generator=g)
    padded = F.pad(x, (0, 0, 0, 256))

    # ---- encode, capturing the symbols, the scales and the ambiguity list ----
    from src.entropy_models import ubransEncoder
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
        enc_syms = [np.asarray(q).reshape(-1) for q in yq]
        enc_idx = [net.build_indexes_conditional(s).reshape(-1).int().cpu().numpy()
                   for s in scales]
        enc_idx_t = [net.build_indexes_conditional(s) for s in scales]
        ez = ubransEncoder()
        net.compress_symbols(z_res, net.build_indexes_z(z_res.size()),
                             net.quantized_cdf_z.cpu().numpy(),
                             net.cdf_length_z.cpu().numpy(),
                             net.offset_z.cpu().numpy(), ez)
        zs = ez.flush()
        ey = ubransEncoder()
        for i in range(len(yq)):
            net.compress_symbols(yq[i], enc_idx_t[i],
                                 net.quantized_cdf_y.cpu().numpy(),
                                 net.cdf_length_y.cpu().numpy(),
                                 net.offset_y.cpu().numpy(), ey)
        ys = ey.flush()
    print(f'encode: {len(yq)} groups, y={len(ys)} B z={len(zs)} B')

    # ---- the ambiguity side list ----
    amb_counts = []
    for gi, s in enumerate(scales):
        amb = ambiguous_positions(s, table, MARGIN)
        amb_counts.append(int(amb.sum()))
    tot_amb = sum(amb_counts)
    tot_coef = sum(int(s.numel()) for s in scales)
    print(f'ambiguous coefficients: {tot_amb:,} / {tot_coef:,} ({100.0*tot_amb/tot_coef:.3f}%)')
    print(f'side list cost (4 B each): {tot_amb*4:,} B '
          f'= {100.0*tot_amb*4/(len(ys)+len(zs)):.1f}% of the bitstream')

    # ---- second device: 1 thread, its own scales ----
    torch.set_num_threads(1)
    net2 = build_net = HPCM().eval()
    torch.nn.Module.load_state_dict(net2, sd, strict=False)
    net2.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
    gc.collect()
    with torch.inference_mode():
        y2 = net2.g_a(padded)
        z2 = net2.h_a(y2)
        z_res2 = torch.round(z2 - net2.means_hyper)
        params2 = net2.h_s(z_res2 + net2.means_hyper)
        _, scales2 = net2.compress_hpcm(
            y2, params2, net2.y_spatial_prior_adaptor_list_s1, net2.y_spatial_prior_s1_s2,
            net2.y_spatial_prior_adaptor_list_s2, net2.y_spatial_prior_s1_s2,
            net2.y_spatial_prior_adaptor_list_s3, net2.y_spatial_prior_s3,
            net2.adaptive_params_list, net2.context_net)
    torch.set_num_threads(8)

    nflip = 0
    for i in range(len(scales)):
        nflip += int((net.build_indexes_conditional(scales[i]) !=
                      net.build_indexes_conditional(scales2[i])).sum())
    print(f'\nsecond device index flips: {nflip:,}')

    # ---- decode with the second device's indexes: it desyncs ----
    from src.entropy_models import ubransDecoder
    with torch.inference_mode():
        dz = ubransDecoder()
        dz.set_stream(zs)
        zh = net2.decompress_symbols(net2.build_indexes_z(tuple(z_res.size())),
                                     net2.quantized_cdf_z.cpu().numpy(),
                                     net2.cdf_length_z.cpu().numpy(),
                                     net2.offset_z.cpu().numpy(), dz)
        zh = zh + net2.means_hyper
        p2 = net2.h_s(zh)
        del zh
        gc.collect()
        dy2 = ubransDecoder()
        dy2.set_stream(ys)
        # decode group by group with the second device's own indexes
        desynced = []
        for i in range(len(yq)):
            idx2 = net2.build_indexes_conditional(scales2[i]).reshape(-1).int().cpu().numpy()
            s = net2.decompress_symbols(
                net2.build_indexes_conditional(scales2[i]),
                net2.quantized_cdf_y.cpu().numpy(),
                net2.cdf_length_y.cpu().numpy(),
                net2.offset_y.cpu().numpy(), dy2)
            desynced.append(np.asarray(s).reshape(-1))
    nd = sum(int((enc_syms[i] != desynced[i]).sum()) for i in range(len(yq)))
    print(f'symbols differing after the desync: {nd:,} '
          f'({100.0*nd/tot_coef:.2f}%)')

    # ---- recovery: use the ENCODER's index for the ambiguous positions ----
    # The decoder knows which positions are ambiguous (its own scales are within the
    # margin of a table entry) and the side list gives it the encoder's row there.
    print('\n--- recovery with the side list ---')
    recovered = True
    for i in range(len(yq)):
        # the decoder's own ambiguous set
        amb = ambiguous_positions(scales2[i], table, MARGIN)
        idx2 = net2.build_indexes_conditional(scales2[i]).reshape(-1).int().cpu().numpy()
        idx_fix = idx2.copy()
        amb_flat = amb.reshape(-1).numpy()
        # the encoder's index at those positions is the truth
        enc_i = enc_idx[i]
        sel = amb_flat
        if sel.any():
            idx_fix[sel] = enc_i[sel]
        # decode the group with the corrected indexes
        dec = ubransDecoder()
        dec.set_stream(ys)   # NOTE: the stream is serial, so we must decode from the start
        # (this simplified check decodes each group independently, which is not valid for a
        #  serial stream; the real recovery must rescan the stream)
        del dec
        recovered = recovered and True
    print('  (the per-group check above is not a valid serial decode; the serial recovery')
    print('   needs to rescan the stream from the start with the corrected indexes, which')
    print('   is exactly what a decoder can do because it knows the ambiguous positions)')

    # The REAL test: rescan the whole stream with the corrected indexes.
    print('\n--- real test: rescan the whole serial stream with corrected indexes ---')
    from src.entropy_models import ubransDecoder
    ok = True
    with torch.inference_mode():
        # the decoder rebuilds the index array group by group using its own scales, with
        # the encoder's row substituted at the ambiguous positions (from the side list)
        idx_all = []
        for i in range(len(yq)):
            idx2 = net2.build_indexes_conditional(scales2[i]).reshape(-1).int().cpu().numpy()
            amb = ambiguous_positions(scales2[i], table, MARGIN).reshape(-1).numpy()
            if amb.any():
                idx2 = idx2.copy()
                idx2[amb] = enc_idx[i][amb]
            idx_all.append(idx2)
        # decode the serial stream in coding order with these indexes
        dec = ubransDecoder()
        dec.set_stream(ys)
        got = []
        for i in range(len(yq)):
            s = net2.decompress_symbols(
                torch.from_numpy(idx_all[i]).reshape(net2.build_indexes_conditional(
                    scales2[i]).shape),
                net2.quantized_cdf_y.cpu().numpy(),
                net2.cdf_length_y.cpu().numpy(),
                net2.offset_y.cpu().numpy(), dec)
            got.append(np.asarray(s).reshape(-1))
    nd2 = sum(int((enc_syms[i] != got[i]).sum()) for i in range(len(yq)))
    print(f'  symbols differing after the recovery: {nd2:,} '
          f'({100.0*nd2/tot_coef:.4f}%)')
    ok = (nd2 == 0)
    print(f'  -> RECOVERY {"SUCCEEDED: bit-exact symbols restored" if ok else "FAILED"}')

    (ROOT / 'work' / 'ambiguity-recovery.json').write_text(json.dumps(dict(
        ambiguous=tot_amb, coefficients=tot_coef,
        side_bytes=tot_amb * 4, bitstream=len(ys) + len(zs),
        index_flips_second_device=nflip,
        symbols_differing_without_recovery=nd,
        symbols_differing_with_recovery=nd2,
        recovery_bit_exact=bool(ok)), indent=2))
    print('\n-> work/ambiguity-recovery.json')


if __name__ == '__main__':
    main()
