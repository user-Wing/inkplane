# -*- coding: utf-8 -*-
"""Reduced-context HPCM-Large student (IPL17-d3d12 / prep).

WHAT THIS IS
------------
`src/models/HPCM_Large.py` (LIC-HPCM, ICCV 2025) runs a 3-stage hierarchical progressive
context with 10 *context-network invocations*:

    stage s1 : loop of 2 iterations, of which iteration 0 uses ONLY the hyper prior
               (no context net) and iteration 1 runs one context net   -> 1 invocation
    stage s2 : loop of 3 iterations, every iteration runs a context net  -> 3 invocations
    stage s3 : loop of 6 iterations, every iteration runs a context net  -> 6 invocations
                                                             total       -> 10 invocations

The number of *written groups* (rANS units) is 2 + 3 + 6 = 11 and is INDEPENDENT of how
many context invocations happen inside a stage: each group writes a dense block of
(C/k) channels at the stage resolution, and the groups of a stage together cover the
stage's coefficient set exactly once (proof in STEP_BUDGET.md).

This module implements the reduced-context student by *freezing* the context inside a
stage: the first `ctx_sN` iterations behave exactly as the teacher, and the remaining
iterations of that stage reuse the last computed (scales, means).  Encoder and decoder
mirror each other exactly, so the bitstream stays decodable and the writer is untouched.

It also (a) prunes the adaptors that the reduced schedule no longer uses, and
(b) fixes the upstream `adaptive_params_list` bug (see `FIXES` below).

FIXES relative to the checked-out upstream
------------------------------------------
`HPCM_Large.py:200` declares
        self.adaptive_params_list = [ torch.nn.Parameter(...) for _ in range(10) ]
a PLAIN PYTHON LIST, not an nn.ParameterList.  Consequences (all verified by
prep/_probe.py against the real checkpoint):
  * the 10 tensors are NOT in `model.parameters()`  -> `optim.Adam(net.parameters())`
    in train.py:333 never trains them; they stay at 1.0 forever;
  * they are NOT in `state_dict()`                -> the released checkpoints do not
    contain them at all (346 keys in, 346 keys out, zero adaptive_params keys);
  * `net.to(device)` does not move them.  The checked-out tree uses device='cpu'
    (uncommitted local edit), so the model only runs on CPU; the upstream file uses
    device='cuda', so it only runs on CUDA.  Either way it cannot be moved.
Here they are registered as a real nn.ParameterList so they are trained, saved, and
move with the model.  Their initial value (all ones) is EXACTLY the value the teacher
effectively uses at inference, so the warm-start stays bit-exact.

CHECKPOINT SURGERY
------------------
`build_student_from_teacher()` produces the student's state dict from the teacher's:
  * every shared module is copied verbatim;
  * for each adaptor list only the FIRST `ctx_sN` entries are kept, renumbered to
    0..ctx_sN-1 (the teacher's schedule always uses adaptor[i-1] at iteration i, so the
    kept prefix maps to itself);
  * `adaptive_params_list.*` is created and set to ones (the teacher's effective value).
`verify_identical_to_teacher()` checks that a student configured with the FULL schedule
(1/3/6) reproduces the teacher's reconstruction bit-exactly, which validates the
remapping.

MIT licensed upstream (LIC-HPCM, (c) 2025 lyq133); this file is a derived work under the
same terms.
"""
import math
import sys
from pathlib import Path

OFFICIAL = Path(r'IPL15-baseline\official')
REPO = OFFICIAL / 'LIC-HPCM'
if str(REPO) not in sys.path:
    sys.path[:0] = [str(OFFICIAL), str(REPO)]

import torch
import torch.nn as nn

from src.models.HPCM_Large import HPCM
from src.layers import conv1x1

__all__ = ['HPCMReduced', 'build_student_from_teacher', 'verify_identical_to_teacher',
           'SCHEDULES', 'schedule_cost_model']


# --------------------------------------------------------------------------------------
# Candidate schedules.  ctx_sN = number of context-network invocations inside stage sN.
# The teacher is (1, 3, 6) = 10 invocations.
# --------------------------------------------------------------------------------------
SCHEDULES = {
    'teacher-10': (1, 3, 6),
    'A-4':        (1, 1, 2),   # s1 unchanged, s2 frozen after 1, s3 frozen after 2
    'B-3':        (1, 1, 1),   # one context invocation per stage
    'C-4':        (1, 2, 1),   # more mid-resolution refinement, one full-res invocation
    'D-2':        (1, 1, 0),   # aggressive: s3 has NO context net at all (hyper prior only)
}


class HPCMReduced(HPCM):
    """HPCM-Large with a reduced (frozen-context) progressive schedule.

    ctx_s1 : 0 or 1  -- s1 iteration 0 is hyper-only in the teacher; with ctx_s1=0
                       iteration 1 is also hyper-only and attn_s1/adaptor_s1 are dropped.
    ctx_s2 : 0..3    -- number of s2 iterations that run the context net.
    ctx_s3 : 0..6    -- number of s3 iterations that run the context net.
    """

    def __init__(self, M=320, N=256, ctx_s1=1, ctx_s2=1, ctx_s3=1):
        super().__init__(M=M, N=N)
        assert 0 <= ctx_s1 <= 1 and 0 <= ctx_s2 <= 3 and 0 <= ctx_s3 <= 6

        self.ctx_s1 = ctx_s1
        self.ctx_s2 = ctx_s2
        self.ctx_s3 = ctx_s3

        # --- prune the adaptors the reduced schedule no longer uses -------------------
        self.y_spatial_prior_adaptor_list_s1 = nn.ModuleList(
            conv1x1(3 * M, 3 * M) for _ in range(ctx_s1))
        self.y_spatial_prior_adaptor_list_s2 = nn.ModuleList(
            conv1x1(3 * M, 3 * M) for _ in range(ctx_s2))
        self.y_spatial_prior_adaptor_list_s3 = nn.ModuleList(
            conv1x1(3 * M, 3 * M) for _ in range(ctx_s3))

        # --- FIX: register the adaptive params so they are trained / saved / moved -----
        self.adaptive_params_list = nn.ParameterList([
            nn.Parameter(torch.ones((1, M * 3, 1, 1))) for _ in range(10)
        ])

    # ---------------------------------------------------------------------------------
    def describe(self):
        return dict(ctx_s1=self.ctx_s1, ctx_s2=self.ctx_s2, ctx_s3=self.ctx_s3,
                    ctx_total=self.ctx_s1 + self.ctx_s2 + self.ctx_s3)

    # ---------------------------------------------------------------------------------
    def forward_hpcm(self, y, common_params,
                     y_spatial_prior_adaptor_list_s1, y_spatial_prior_s1,
                     y_spatial_prior_adaptor_list_s2, y_spatial_prior_s2,
                     y_spatial_prior_adaptor_list_s3, y_spatial_prior_s3,
                     adaptive_params_list, context_net, write=False):
        B, C, H, W = y.size()
        dtype = common_params.dtype
        device = common_params.device

        ############### stage s1 : H//4 resolution, 2 written groups
        mask_list_s2 = self.get_mask_for_s2(B, C, H, W, dtype, device)
        y_s2 = self.get_s1_s2_with_mask(y, mask_list_s2, B, C, H // 2, W // 2, reduce=8)
        mask_list_rec_s2 = self.get_mask_for_rec_s2(B, C, H // 2, W // 2, dtype, device)
        y_s1 = self.get_s1_s2_with_mask(y_s2, mask_list_rec_s2, B, C, H // 4, W // 4, reduce=4)

        scales_all, means_all = common_params.chunk(2, 1)
        scales_s2 = self.get_s1_s2_with_mask(scales_all, mask_list_s2, B, C, H // 2, W // 2, reduce=8)
        scales_s1 = self.get_s1_s2_with_mask(scales_s2, mask_list_rec_s2, B, C, H // 4, W // 4, reduce=4)
        means_s2 = self.get_s1_s2_with_mask(means_all, mask_list_s2, B, C, H // 2, W // 2, reduce=8)
        means_s1 = self.get_s1_s2_with_mask(means_s2, mask_list_rec_s2, B, C, H // 4, W // 4, reduce=4)
        common_params_s1 = torch.cat((scales_s1, means_s1), dim=1)
        context_next = common_params_s1

        mask_list = self.get_mask_two_parts(B, C, H // 4, W // 4, dtype, device)
        y_res_list_s1 = []
        y_q_list_s1 = []
        y_hat_list_s1 = []
        scale_list_s1 = []

        s1_scales = s1_means = None
        for i in range(2):
            if i == 0 or self.ctx_s1 == 0:
                # hyper-prior only (teacher behaviour at i==0; also the whole stage when
                # ctx_s1 == 0)
                s1_scales, s1_means = scales_s1, means_s1
            else:
                y_hat_so_far = torch.sum(torch.stack(y_hat_list_s1), dim=0)
                params = torch.cat((context_next, y_hat_so_far), dim=1)
                context = y_spatial_prior_s1(
                    y_spatial_prior_adaptor_list_s1[i - 1](params), adaptive_params_list[i - 1])
                context_next = self.attn_s1(context, context_next)
                s1_scales, s1_means = context.chunk(2, 1)
            y_res_0, y_q_0, y_hat_0, s_hat_0 = self.process_with_mask(
                y_s1, s1_scales, s1_means, mask_list[i])
            y_res_list_s1.append(y_res_0)
            y_q_list_s1.append(y_q_0)
            y_hat_list_s1.append(y_hat_0)
            scale_list_s1.append(s_hat_0)

        y_res = torch.sum(torch.stack(y_res_list_s1), dim=0)
        y_q = torch.sum(torch.stack(y_q_list_s1), dim=0)
        y_hat = torch.sum(torch.stack(y_hat_list_s1), dim=0)
        scales_hat = torch.sum(torch.stack(scale_list_s1), dim=0)

        if write:
            y_q_write_list_s1 = [self.combine_for_writing_s1(y_q_list_s1[i])
                                 for i in range(len(y_q_list_s1))]
            scales_hat_write_list_s1 = [self.combine_for_writing_s1(scale_list_s1[i])
                                        for i in range(len(scale_list_s1))]

        y_res = self.recon_for_s2_s3(y_res, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
        y_q = self.recon_for_s2_s3(y_q, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
        y_hat = self.recon_for_s2_s3(y_hat, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
        scales_hat = self.recon_for_s2_s3(scales_hat, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)

        context_next_scales, context_next_means = context_next.chunk(2, 1)
        context_next_scales = self.recon_for_s2_s3(context_next_scales, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
        context_next_means = self.recon_for_s2_s3(context_next_means, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
        context = torch.cat((context_next_scales, context_next_means), dim=1)

        ############### stage s2 : H//2 resolution, 3 written groups
        mask_list_s1 = self.get_mask_for_s1(B, C, H, W, dtype, device)
        scales_s2 = self.get_s2_hyper_with_mask(scales_all, mask_list_s1, mask_list_s2, mask_list_rec_s2,
                                                 B, C, H // 2, W // 2, dtype, device)
        means_s2 = self.get_s2_hyper_with_mask(means_all, mask_list_s1, mask_list_s2, mask_list_rec_s2,
                                               B, C, H // 2, W // 2, dtype, device)
        common_params_s2 = torch.cat((scales_s2, means_s2), dim=1)
        context += common_params_s2
        context_next = context_net[0](context)

        mask_list = self.get_mask_four_parts(B, C, H // 2, W // 2, dtype, device)[1:]
        y_res_list_s2 = [y_res]
        y_q_list_s2 = [y_q]
        y_hat_list_s2 = [y_hat]
        scale_list_s2 = [scales_hat]

        # frozen fallback = the stage's own hyper prior (scales_s2/means_s2); used for
        # every group once the context invocations are exhausted (and for ALL groups
        # when ctx_s2 == 0, in which case the stage has no context net at all).
        s2_scales, s2_means = scales_s2, means_s2
        for i in range(3):
            if i < self.ctx_s2:
                y_hat_so_far = torch.sum(torch.stack(y_hat_list_s2), dim=0)
                params = torch.cat((context_next, y_hat_so_far), dim=1)
                context = y_spatial_prior_s2(y_spatial_prior_adaptor_list_s2[i - 1](params),
                                             adaptive_params_list[i + 1])
                context_next = self.attn_s2(context, context_next)
                s2_scales, s2_means = context.chunk(2, 1)
            # else: reuse the frozen (s2_scales, s2_means) of the last context iteration
            y_res_1, y_q_1, y_hat_1, s_hat_1 = self.process_with_mask(
                y_s2, s2_scales, s2_means, mask_list[i])
            y_res_list_s2.append(y_res_1)
            y_q_list_s2.append(y_q_1)
            y_hat_list_s2.append(y_hat_1)
            scale_list_s2.append(s_hat_1)

        y_res = torch.sum(torch.stack(y_res_list_s2), dim=0)
        y_q = torch.sum(torch.stack(y_q_list_s2), dim=0)
        y_hat = torch.sum(torch.stack(y_hat_list_s2), dim=0)
        scales_hat = torch.sum(torch.stack(scale_list_s2), dim=0)

        if write:
            y_q_write_list_s2 = [self.combine_for_writing_s2(y_q_list_s2[i])
                                 for i in range(1, len(y_q_list_s2))]
            scales_hat_write_list_s2 = [self.combine_for_writing_s2(scale_list_s2[i])
                                        for i in range(1, len(scale_list_s2))]

        y_res = self.recon_for_s2_s3(y_res, mask_list_s2, B, C, H, W, dtype, device)
        y_q = self.recon_for_s2_s3(y_q, mask_list_s2, B, C, H, W, dtype, device)
        y_hat = self.recon_for_s2_s3(y_hat, mask_list_s2, B, C, H, W, dtype, device)
        scales_hat = self.recon_for_s2_s3(scales_hat, mask_list_s2, B, C, H, W, dtype, device)

        context_next_scales, context_next_means = context_next.chunk(2, 1)
        context_next_scales = self.recon_for_s2_s3(context_next_scales, mask_list_s2, B, C, H, W, dtype, device)
        context_next_means = self.recon_for_s2_s3(context_next_means, mask_list_s2, B, C, H, W, dtype, device)
        context = torch.cat((context_next_scales, context_next_means), dim=1)

        ############### stage s3 : full latent resolution, 6 written groups
        scales_s3 = self.get_s3_hyper_with_mask(scales_all, mask_list_s2, B, C, H, W, dtype, device)
        means_s3 = self.get_s3_hyper_with_mask(means_all, mask_list_s2, B, C, H, W, dtype, device)
        common_params_s3 = torch.cat((scales_s3, means_s3), dim=1)
        context += common_params_s3
        context_next = context_net[1](context)

        mask_list = self.get_mask_eight_parts(B, C, H, W, dtype, device)[2:]
        y_res_list_s3 = [y_res]
        y_q_list_s3 = [y_q]
        y_hat_list_s3 = [y_hat]
        scale_list_s3 = [scales_hat]

        s3_scales, s3_means = scales_s3, means_s3
        for i in range(6):
            if i < self.ctx_s3:
                y_hat_so_far = torch.sum(torch.stack(y_hat_list_s3), dim=0)
                params = torch.cat((context_next, y_hat_so_far), dim=1)
                context = y_spatial_prior_s3(y_spatial_prior_adaptor_list_s3[i - 1](params),
                                             adaptive_params_list[i + 4])
                context_next = self.attn_s3(context, context_next)
                s3_scales, s3_means = context.chunk(2, 1)
            y_res_1, y_q_1, y_hat_1, s_hat_1 = self.process_with_mask(
                y, s3_scales, s3_means, mask_list[i])
            y_res_list_s3.append(y_res_1)
            y_q_list_s3.append(y_q_1)
            y_hat_list_s3.append(y_hat_1)
            scale_list_s3.append(s_hat_1)

        y_res = torch.sum(torch.stack(y_res_list_s3), dim=0)
        y_q = torch.sum(torch.stack(y_q_list_s3), dim=0)
        y_hat = torch.sum(torch.stack(y_hat_list_s3), dim=0)
        scales_hat = torch.sum(torch.stack(scale_list_s3), dim=0)

        if write:
            y_q_write_list_s3 = [self.combine_for_writing_s3(y_q_list_s3[i])
                                 for i in range(1, len(y_q_list_s3))]
            scales_hat_write_list_s3 = [self.combine_for_writing_s3(scale_list_s3[i])
                                        for i in range(1, len(scale_list_s3))]
            return (y_q_write_list_s1 + y_q_write_list_s2 + y_q_write_list_s3,
                    scales_hat_write_list_s1 + scales_hat_write_list_s2 + scales_hat_write_list_s3)

        return y_res, y_q, y_hat, scales_hat

    # ---------------------------------------------------------------------------------
    def decompress_hpcm(self, common_params,
                        y_spatial_prior_adaptor_list_s1, y_spatial_prior_s1,
                        y_spatial_prior_adaptor_list_s2, y_spatial_prior_s2,
                        y_spatial_prior_adaptor_list_s3, y_spatial_prior_s3,
                        adaptive_params_list, context_net, decoder_y):
        scales, means = common_params.chunk(2, 1)
        dtype = means.dtype
        device = means.device
        B, C, H, W = means.size()

        ############### stage s1
        mask_list_s2 = self.get_mask_for_s2(B, C, H, W, dtype, device)
        mask_list_rec_s2 = self.get_mask_for_rec_s2(B, C, H // 2, W // 2, dtype, device)

        scales_all, means_all = common_params.chunk(2, 1)
        scales_s2 = self.get_s1_s2_with_mask(scales_all, mask_list_s2, B, C, H // 2, W // 2, reduce=8)
        scales_s1 = self.get_s1_s2_with_mask(scales_s2, mask_list_rec_s2, B, C, H // 4, W // 4, reduce=4)
        means_s2 = self.get_s1_s2_with_mask(means_all, mask_list_s2, B, C, H // 2, W // 2, reduce=8)
        means_s1 = self.get_s1_s2_with_mask(means_s2, mask_list_rec_s2, B, C, H // 4, W // 4, reduce=4)
        common_params_s1 = torch.cat((scales_s1, means_s1), dim=1)
        context_next = common_params_s1

        mask_list = self.get_mask_two_parts(B, C, H // 4, W // 4, dtype, device)

        s1_scales = s1_means = None
        for i in range(2):
            if i == 0 or self.ctx_s1 == 0:
                s1_scales, s1_means = scales_s1, means_s1
            else:
                params = torch.cat((context_next, y_hat_so_far), dim=1)
                context = y_spatial_prior_s1(
                    y_spatial_prior_adaptor_list_s1[i - 1](params), adaptive_params_list[i - 1])
                context_next = self.attn_s1(context, context_next)
                s1_scales, s1_means = context.chunk(2, 1)
            scales_r = self.combine_for_writing_s1(s1_scales * mask_list[i])
            indexes_r = self.build_indexes_conditional(scales_r)
            y_q_r = self.decompress_symbols(indexes_r, self.quantized_cdf_y.cpu().numpy(),
                                            self.cdf_length_y.cpu().numpy(),
                                            self.offset_y.cpu().numpy(), decoder_y)
            y_hat_curr_step = (torch.cat([y_q_r for _ in range(2)], dim=1) + s1_means) * mask_list[i]
            if i == 0:
                y_hat_so_far = y_hat_curr_step
            else:
                y_hat_so_far = y_hat_so_far + y_hat_curr_step

        y_hat_so_far = self.recon_for_s2_s3(y_hat_so_far, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)

        context_next_scales, context_next_means = context_next.chunk(2, 1)
        context_next_scales = self.recon_for_s2_s3(context_next_scales, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
        context_next_means = self.recon_for_s2_s3(context_next_means, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
        context = torch.cat((context_next_scales, context_next_means), dim=1)

        ############### stage s2
        mask_list_s1 = self.get_mask_for_s1(B, C, H, W, dtype, device)
        scales_s2 = self.get_s2_hyper_with_mask(scales_all, mask_list_s1, mask_list_s2, mask_list_rec_s2,
                                                 B, C, H // 2, W // 2, dtype, device)
        means_s2 = self.get_s2_hyper_with_mask(means_all, mask_list_s1, mask_list_s2, mask_list_rec_s2,
                                               B, C, H // 2, W // 2, dtype, device)
        common_params_s2 = torch.cat((scales_s2, means_s2), dim=1)
        context += common_params_s2
        context_next = context_net[0](context)

        mask_list = self.get_mask_four_parts(B, C, H // 2, W // 2, dtype, device)[1:]

        s2_scales, s2_means = scales_s2, means_s2
        for i in range(3):
            if i < self.ctx_s2:
                params = torch.cat((context_next, y_hat_so_far), dim=1)
                context = y_spatial_prior_s2(y_spatial_prior_adaptor_list_s2[i - 1](params),
                                             adaptive_params_list[i + 1])
                context_next = self.attn_s2(context, context_next)
                s2_scales, s2_means = context.chunk(2, 1)
            scales_r = self.combine_for_writing_s2(s2_scales * mask_list[i])
            indexes_r = self.build_indexes_conditional(scales_r)
            y_q_r = self.decompress_symbols(indexes_r, self.quantized_cdf_y.cpu().numpy(),
                                            self.cdf_length_y.cpu().numpy(),
                                            self.offset_y.cpu().numpy(), decoder_y)
            y_hat_curr_step = (torch.cat([y_q_r for _ in range(4)], dim=1) + s2_means) * mask_list[i]
            y_hat_so_far = y_hat_so_far + y_hat_curr_step

        y_hat_so_far = self.recon_for_s2_s3(y_hat_so_far, mask_list_s2, B, C, H, W, dtype, device)

        context_next_scales, context_next_means = context_next.chunk(2, 1)
        context_next_scales = self.recon_for_s2_s3(context_next_scales, mask_list_s2, B, C, H, W, dtype, device)
        context_next_means = self.recon_for_s2_s3(context_next_means, mask_list_s2, B, C, H, W, dtype, device)
        context = torch.cat((context_next_scales, context_next_means), dim=1)

        ############### stage s3
        scales_s3 = self.get_s3_hyper_with_mask(scales_all, mask_list_s2, B, C, H, W, dtype, device)
        means_s3 = self.get_s3_hyper_with_mask(means_all, mask_list_s2, B, C, H, W, dtype, device)
        common_params_s3 = torch.cat((scales_s3, means_s3), dim=1)
        context += common_params_s3
        context_next = context_net[1](context)

        mask_list = self.get_mask_eight_parts(B, C, H, W, dtype, device)[2:]

        s3_scales, s3_means = scales_s3, means_s3
        for i in range(6):
            if i < self.ctx_s3:
                params = torch.cat((context_next, y_hat_so_far), dim=1)
                context = y_spatial_prior_s3(y_spatial_prior_adaptor_list_s3[i - 1](params),
                                             adaptive_params_list[i + 4])
                context_next = self.attn_s3(context, context_next)
                s3_scales, s3_means = context.chunk(2, 1)
            scales_r = self.combine_for_writing_s3(s3_scales * mask_list[i])
            indexes_r = self.build_indexes_conditional(scales_r)
            y_q_r = self.decompress_symbols(indexes_r, self.quantized_cdf_y.cpu().numpy(),
                                            self.cdf_length_y.cpu().numpy(),
                                            self.offset_y.cpu().numpy(), decoder_y)
            y_hat_curr_step = (torch.cat([y_q_r for _ in range(8)], dim=1) + s3_means) * mask_list[i]
            y_hat_so_far = y_hat_so_far + y_hat_curr_step

        return y_hat_so_far


# ======================================================================================
# checkpoint surgery
# ======================================================================================
def build_student_from_teacher(teacher_sd, ctx_s1=1, ctx_s2=1, ctx_s3=1, verbose=True):
    """Map the teacher's state dict onto a reduced-context student.

    Rules (see STEP_BUDGET.md for the full table):
      * every key that exists in the student and in the teacher is copied verbatim,
        EXCEPT the three adaptor lists, which keep only their first ctx_sN entries;
      * the kept entries keep their own index (the teacher always uses adaptor[i-1] at
        iteration i, so the kept prefix is index-identical);
      * `adaptive_params_list.<i>` is created for i in 0..9 and set to ones, which is the
        value the teacher effectively uses (they are absent from the teacher checkpoint
        because upstream registers them in a plain list).
    """
    student = HPCMReduced(ctx_s1=ctx_s1, ctx_s2=ctx_s2, ctx_s3=ctx_s3)
    student_keys = set(student.state_dict().keys())
    new_sd = {}
    dropped = []

    for k, v in teacher_sd.items():
        if k.startswith('y_spatial_prior_adaptor_list_s1.'):
            keep = ctx_s1
        elif k.startswith('y_spatial_prior_adaptor_list_s2.'):
            keep = ctx_s2
        elif k.startswith('y_spatial_prior_adaptor_list_s3.'):
            keep = ctx_s3
        else:
            keep = None
        if keep is None:
            new_sd[k] = v
            continue
        idx = int(k.split('.')[-2])
        if idx < keep:
            new_sd[k] = v
        else:
            dropped.append(k)

    # adaptive params: not in the teacher checkpoint -> create them as ones
    for i in range(10):
        new_sd[f'adaptive_params_list.{i}'] = torch.ones((1, 960, 1, 1))

    missing = student_keys - set(new_sd.keys())
    extra = set(new_sd.keys()) - student_keys
    if verbose:
        print(f'[surgery] ctx=({ctx_s1},{ctx_s2},{ctx_s3})  '
              f'kept={len(new_sd)}  dropped_adaptor_keys={len(dropped)}  '
              f'missing={sorted(missing)}  extra={sorted(extra)}')
    if missing or extra:
        raise RuntimeError(f'key mismatch: missing={missing} extra={extra}')
    student.load_state_dict(new_sd, strict=True)
    return student, new_sd, dropped


@torch.no_grad()
def verify_identical_to_teacher(teacher, student, x, tol=0.0):
    """The student configured with the FULL schedule must reproduce the teacher exactly.

    This validates the checkpoint remapping end-to-end (a wrong slot mapping shows up
    immediately as a non-zero reconstruction difference).
    """
    teacher.eval()
    student.eval()
    a = teacher(x)['x_hat']
    b = student(x)['x_hat']
    d = (a - b).abs().max().item()
    return d, d <= tol


def schedule_cost_model(per_step_cost, sched):
    """Decode-side context cost model.

    per_step_cost: dict with 's1', 's2', 's3' = seconds for ONE context-network
    invocation at that stage's resolution (measured on this machine at 4K).
    sched: (ctx_s1, ctx_s2, ctx_s3)
    Returns the projected context time and the speed-up vs the teacher.
    """
    c = per_step_cost
    teacher = c['s1'] * 1 + c['s2'] * 3 + c['s3'] * 6
    student = c['s1'] * sched[0] + c['s2'] * sched[1] + c['s3'] * sched[2]
    return dict(teacher_s=teacher, student_s=student, speedup=teacher / student if student else float('inf'))
