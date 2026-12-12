# -*- coding: utf-8 -*-
"""Empirical verification of HPCM's mask / writer algebra and of the reduced-context
student.

Everything here is MEASURED on the real code (no training, no downloads).

What it establishes, with numbers:
  1. how many symbols each written group carries, per stage (s1/s2/s3);
  2. that the groups of a stage PARTITION the latent coefficient set (so reducing the
     number of context invocations does NOT reduce the number of written groups);
  3. that the reduced-context student round-trips: compress -> decompress reproduces
     the encoder's latent exactly (bit-exact), for every candidate schedule;
  4. that a student configured with the FULL schedule reproduces the teacher bit-exactly
     (validates the checkpoint remapping);
  5. the rate cost of reducing the context WITHOUT retraining (the bitstream grows),
     which is the gap that distillation has to close.
"""
import gc
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OFFICIAL = Path(r'IPL15-baseline\official')
REPO = OFFICIAL / 'LIC-HPCM'
CKPT = Path(r'IPL16-p1\weights\hpcm-large-0.013.pth')
sys.path[:0] = [str(OFFICIAL), str(REPO), str(HERE)]

import numpy as np
import torch

from src.models.HPCM_Large import HPCM
from reduced_ctx import HPCMReduced, build_student_from_teacher, SCHEDULES

torch.set_num_threads(8)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass


def load_teacher():
    net = HPCM()
    net.load_state_dict(torch.load(CKPT, map_location='cpu', weights_only=True), strict=True)
    net.eval()
    net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
    return net


# ======================================================================================
# 1 + 2) mask algebra
# ======================================================================================
@torch.no_grad()
def mask_algebra(net, patch=256, batch=1):
    torch.manual_seed(0)
    x = torch.rand(batch, 3, patch, patch)
    y = net.g_a(x)
    z = net.h_a(y)
    z_res = torch.round(z - net.means_hyper)
    params = net.h_s(z_res + net.means_hyper)
    B, C, H, W = y.size()
    dtype, device = params.dtype, params.device
    out = {'latent_shape': list(y.size())}

    # ---- s1 ---------------------------------------------------------------------
    ml_s2 = net.get_mask_for_s2(B, C, H, W, dtype, device)
    ml_rec_s2 = net.get_mask_for_rec_s2(B, C, H // 2, W // 2, dtype, device)
    ml_s1 = net.get_mask_two_parts(B, C, H // 4, W // 4, dtype, device)
    out['s1'] = {
        'res': [H // 4, W // 4],
        'n_masks': len(ml_s1),
        'support_per_mask': [int(m.bool().sum().item()) for m in ml_s1],
        'support_total': int(sum(m.bool().sum().item() for m in ml_s1)),
        'latent_elems': C * H * W,
        'mask_covers_all_coeffs': int(sum(m.bool().sum().item() for m in ml_s1)) == C * (H // 4) * (W // 4),
    }

    # ---- s2 ---------------------------------------------------------------------
    ml_s1_full = net.get_mask_for_s1(B, C, H, W, dtype, device)
    ml_four = net.get_mask_four_parts(B, C, H // 2, W // 2, dtype, device)
    out['s2'] = {
        'res': [H // 2, W // 2],
        'n_masks_total': len(ml_four),
        'n_masks_used': len(ml_four[1:]),
        'support_per_mask': [int(m.bool().sum().item()) for m in ml_four],
        'support_used_total': int(sum(m.bool().sum().item() for m in ml_four[1:])),
        'all_masks_total': int(sum(m.bool().sum().item() for m in ml_four)),
        'partition_complete': int(sum(m.bool().sum().item() for m in ml_four)) == C * (H // 2) * (W // 2),
        'overlap_max': int(max((ml_four[i].bool() & ml_four[j].bool()).sum().item()
                                for i in range(len(ml_four)) for j in range(i + 1, len(ml_four)))),
    }

    # ---- s3 ---------------------------------------------------------------------
    ml_eight = net.get_mask_eight_parts(B, C, H, W, dtype, device)
    out['s3'] = {
        'res': [H, W],
        'n_masks_total': len(ml_eight),
        'n_masks_used': len(ml_eight[2:]),
        'support_per_mask': [int(m.bool().sum().item()) for m in ml_eight],
        'support_used_total': int(sum(m.bool().sum().item() for m in ml_eight[2:])),
        'all_masks_total': int(sum(m.bool().sum().item() for m in ml_eight)),
        'partition_complete': int(sum(m.bool().sum().item() for m in ml_eight)) == C * H * W,
        'overlap_max': int(max((ml_eight[i].bool() & ml_eight[j].bool()).sum().item()
                                for i in range(len(ml_eight)) for j in range(i + 1, len(ml_eight)))),
    }
    return out


# ======================================================================================
# 3 + 4 + 5) round-trip, teacher equivalence, rate cost
# ======================================================================================
@torch.no_grad()
def roundtrip(net, patch=256, seed=0):
    """compress -> decompress; check the decoded latent equals the encoder's latent."""
    from src.entropy_models import ubransEncoder, ubransDecoder
    torch.manual_seed(seed)
    x = torch.rand(1, 3, patch, patch)
    net.eval()

    y = net.g_a(x)
    z = net.h_a(y)
    z_res_hat = torch.round(z - net.means_hyper)
    enc_z = ubransEncoder()
    net.compress_symbols(z_res_hat, net.build_indexes_z(z_res_hat.size()),
                         net.quantized_cdf_z.cpu().numpy(), net.cdf_length_z.cpu().numpy(),
                         net.offset_z.cpu().numpy(), enc_z)
    z_string = enc_z.flush()
    z_hat = z_res_hat + net.means_hyper
    params = net.h_s(z_hat)

    y_q_list, scales_list = net.compress_hpcm(
        y, params, net.y_spatial_prior_adaptor_list_s1, net.y_spatial_prior_s1_s2,
        net.y_spatial_prior_adaptor_list_s2, net.y_spatial_prior_s1_s2,
        net.y_spatial_prior_adaptor_list_s3, net.y_spatial_prior_s3,
        net.adaptive_params_list, net.context_net)
    enc_y = ubransEncoder()
    for i in range(len(y_q_list)):
        net.compress_symbols(y_q_list[i], net.build_indexes_conditional(scales_list[i]),
                             net.quantized_cdf_y.cpu().numpy(), net.cdf_length_y.cpu().numpy(),
                             net.offset_y.cpu().numpy(), enc_y)
    y_string = enc_y.flush()

    # decode
    dec_z = ubransDecoder()
    dec_z.set_stream(z_string)
    z_dec = net.decompress_symbols(net.build_indexes_z(z_res_hat.size()),
                                    net.quantized_cdf_z.cpu().numpy(),
                                    net.cdf_length_z.cpu().numpy(),
                                    net.offset_z.cpu().numpy(), dec_z)
    params_d = net.h_s(z_dec + net.means_hyper)
    dec_y = ubransDecoder()
    dec_y.set_stream(y_string)
    y_hat_dec = net.decompress_hpcm(params_d,
                                     net.y_spatial_prior_adaptor_list_s1, net.y_spatial_prior_s1_s2,
                                     net.y_spatial_prior_adaptor_list_s2, net.y_spatial_prior_s1_s2,
                                     net.y_spatial_prior_adaptor_list_s3, net.y_spatial_prior_s3,
                                     net.adaptive_params_list, net.context_net, dec_y)

    # encoder-side latent reconstruction (what the encoder believes it wrote)
    y_res, y_q, y_hat, scales_y = net.forward_hpcm(y, params,
                                                    net.y_spatial_prior_adaptor_list_s1, net.y_spatial_prior_s1_s2,
                                                    net.y_spatial_prior_adaptor_list_s2, net.y_spatial_prior_s1_s2,
                                                    net.y_spatial_prior_adaptor_list_s3, net.y_spatial_prior_s3,
                                                    net.adaptive_params_list, net.context_net)
    d = (y_hat_dec - y_hat).abs().max().item()
    num_pixels = patch * patch
    bpp = (len(y_string) + len(z_string)) * 8.0 / num_pixels
    return dict(max_abs_latent_diff=d,
                roundtrip_exact=(d == 0.0),
                y_bytes=len(y_string), z_bytes=len(z_string),
                bpp=bpp, n_groups=len(y_q_list))


@torch.no_grad()
def teacher_equivalence(teacher, student, patch=256, seed=0):
    torch.manual_seed(seed)
    x = torch.rand(1, 3, patch, patch)
    teacher.eval()
    student.eval()
    a = teacher(x)['x_hat']
    b = student(x)['x_hat']
    d = (a - b).abs().max().item()
    return dict(max_abs_recon_diff=d, identical=(d == 0.0))


def main():
    out = {'mask_algebra': None, 'schedules': {}}
    teacher = load_teacher()

    print('=' * 78)
    print('1+2) MASK ALGEBRA  (measured from the real code)')
    print('=' * 78)
    ma = mask_algebra(teacher)
    out['mask_algebra'] = ma
    for st in ('s1', 's2', 's3'):
        d = ma[st]
        print(f'  {st}: res={d["res"]}  masks_used={d.get("n_masks_used", d.get("n_masks"))}'
              f'  support/used={d.get("support_used_total", d.get("support_total"))}'
              f'  partition_complete={d.get("partition_complete", d.get("mask_covers_all_coeffs"))}'
              f'  overlap_max={d.get("overlap_max", 0)}')
    print(f'  latent shape (C,H,W) = {ma["latent_shape"]}')

    print()
    print('=' * 78)
    print('4) TEACHER EQUIVALENCE: student with the FULL schedule must be bit-identical')
    print('=' * 78)
    t_sd = torch.load(CKPT, map_location='cpu', weights_only=True)
    full_student, _, _ = build_student_from_teacher(t_sd, 1, 3, 6, verbose=True)
    full_student.eval()
    full_student.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
    eq = teacher_equivalence(teacher, full_student)
    out['teacher_equivalence'] = eq
    print(f'  max |x_hat_teacher - x_hat_student| = {eq["max_abs_recon_diff"]}  '
          f'identical={eq["identical"]}')

    print()
    print('=' * 78)
    print('3+5) ROUND-TRIP AND RATE COST PER SCHEDULE (teacher weights, NO training)')
    print('=' * 78)
    base = roundtrip(teacher)
    out['schedules']['teacher-10'] = base
    print(f'  teacher-10 : groups={base["n_groups"]}  bytes={base["y_bytes"]+base["z_bytes"]}'
          f'  bpp={base["bpp"]:.4f}  roundtrip_exact={base["roundtrip_exact"]}')

    for name in ['A-4', 'B-3', 'C-4', 'D-2']:
        ctx = SCHEDULES[name]
        st, _, _ = build_student_from_teacher(t_sd, *ctx, verbose=False)
        st.eval()
        st.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
        r = roundtrip(st)
        r['ctx'] = list(ctx)
        r['bpp_ratio_vs_teacher'] = r['bpp'] / base['bpp']
        out['schedules'][name] = r
        print(f'  {name:10s} ctx={ctx} groups={r["n_groups"]} '
              f'bytes={r["y_bytes"]+r["z_bytes"]} bpp={r["bpp"]:.4f} '
              f'ratio={r["bpp_ratio_vs_teacher"]:.3f} '
              f'roundtrip_exact={r["roundtrip_exact"]}')
        del st
        gc.collect()

    p = HERE / 'mask_algebra_results.json'
    p.write_text(json.dumps(out, indent=2))
    print(f'\nwrote {p}')


if __name__ == '__main__':
    main()
