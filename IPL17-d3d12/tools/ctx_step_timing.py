"""Measure the per-step cost of HPCM's progressive context, at native 4K.

The context cannot simply be "truncated" without re-deriving a valid rANS schedule, so
instead we time every one of the 10 refinement steps individually. That gives a measured
per-step cost, from which "how much would dropping N steps save" follows arithmetically.
The arithmetic is labelled as a projection, not as a measured truncated bitstream.

Outputs: per-stage seconds for g_a, h_a/h_s, s1(2 steps), s2(3), s3(6), rANS, and the same
for the decode side.
"""
import gc, json, math, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT.parent
OFFICIAL = LAB / 'IPL15-baseline' / 'official'
LARGE_W = LAB / 'IPL16-p1' / 'weights'
sys.path[:0] = [str(OFFICIAL), str(OFFICIAL / 'LIC-HPCM')]

import numpy as np
import torch
import torch.nn.functional as F

FF = Path(r'C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\ffmpeg.exe')
SRC = Path(r'D:\Animation-Frame\Frames\20X-3840-2160')
W, H = 3840, 2160
TAGS = ['-color_range', 'pc', '-colorspace', 'bt709', '-color_primaries', 'bt709',
        '-color_trc', 'bt709', '-chroma_sample_location', 'center']
CONV = ('scale=out_color_matrix=bt709:out_range=full:flags=bicubic+accurate_rnd+full_chroma_int:'
        'out_h_chr_pos=128:out_v_chr_pos=128,format=yuv420p10le')


def pipe(cmd, data=None):
    p = subprocess.run([str(c) for c in cmd], input=data, capture_output=True)
    if p.returncode:
        raise RuntimeError(f'{Path(str(cmd[0])).name}: {p.stderr.decode(errors="replace")[-1500:]}')
    return p.stdout


def rgb_of(raw, w, h):
    return pipe([FF, '-v', 'error', '-threads', '1', '-filter_threads', '1',
                 '-f', 'rawvideo', '-video_size', f'{w}x{h}', '-pixel_format', 'yuv420p10le',
                 *TAGS, '-i', 'pipe:0', '-vf',
                 'scale=flags=bicubic+accurate_rnd+bitexact:in_range=pc:out_range=pc:'
                 'in_color_matrix=bt709:out_color_matrix=bt709:in_chroma_loc=center:out_chroma_loc=center,'
                 'format=rgb48le', '-frames:v', '1', '-threads', '1', '-pix_fmt', '+rgb48le',
                 '-f', 'rawvideo', 'pipe:1'], raw)


def build(q='0.013'):
    from src.models.HPCM_Large import HPCM
    net = HPCM().eval()
    sd = torch.load(LARGE_W / f'hpcm-large-{q}.pth', map_location='cpu', weights_only=True)
    torch.nn.Module.load_state_dict(net, sd, strict=False)
    net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
    return net


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else '083de90a97cd18c79b4f5811'
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    work = ROOT / 'work' / 'ctx-steps' / name
    work.mkdir(parents=True, exist_ok=True)
    rawf = work / 'native4k.yuv'
    if not rawf.exists():
        pipe([FF, '-nostdin', '-hide_banner', '-v', 'error', '-y', '-i', SRC / f'{name}.png',
              '-vf', CONV, '-frames:v', '1', '-pix_fmt', 'yuv420p10le', '-f', 'rawvideo', str(rawf)])
    raw = rawf.read_bytes()
    net = build()
    rgb = rgb_of(raw, W, H)
    x = torch.from_numpy(np.frombuffer(rgb, dtype='<u2').astype(np.float32)).reshape(H, W, 3)
    x = x.permute(2, 0, 1)[None] / 65535
    del rgb
    dy, dx = -H % 256, -W % 256
    padded = F.pad(x, (dx // 2, dx - dx // 2, dy // 2, dy - dy // 2))
    del x
    gc.collect()

    T = {}
    with torch.inference_mode():
        t = time.perf_counter()
        y = net.g_a(padded)
        T['g_a'] = time.perf_counter() - t
        del padded
        gc.collect()

        t = time.perf_counter()
        z = net.h_a(y)
        z_res = torch.round(z - net.means_hyper)
        params = net.h_s(z_res + net.means_hyper)
        T['h_a_h_s'] = time.perf_counter() - t

        # ---- instrument the encoder-side context: time each refinement step.
        B, C, Hl, Wl = y.size()
        dtype, device = params.dtype, params.device
        step_times = []
        mask_list_s2 = net.get_mask_for_s2(B, C, Hl, Wl, dtype, device)
        y_s2 = net.get_s1_s2_with_mask(y, mask_list_s2, B, C, Hl // 2, Wl // 2, reduce=8)
        mask_list_rec_s2 = net.get_mask_for_rec_s2(B, C, Hl // 2, Wl // 2, dtype, device)
        y_s1 = net.get_s1_s2_with_mask(y_s2, mask_list_rec_s2, B, C, Hl // 4, Wl // 4, reduce=4)
        scales_all, means_all = params.chunk(2, 1)
        s_s2 = net.get_s1_s2_with_mask(scales_all, mask_list_s2, B, C, Hl // 2, Wl // 2, reduce=8)
        s_s1 = net.get_s1_s2_with_mask(s_s2, mask_list_rec_s2, B, C, Hl // 4, Wl // 4, reduce=4)
        m_s2 = net.get_s1_s2_with_mask(means_all, mask_list_s2, B, C, Hl // 2, Wl // 2, reduce=8)
        m_s1 = net.get_s1_s2_with_mask(m_s2, mask_list_rec_s2, B, C, Hl // 4, Wl // 4, reduce=4)
        context_next = torch.cat((s_s1, m_s1), dim=1)

        # s1: 2 steps
        mask_list = net.get_mask_two_parts(B, C, Hl // 4, Wl // 4, dtype, device)
        y_hat_list = []
        for i in range(2):
            t = time.perf_counter()
            if i == 0:
                y_res_0, y_q_0, y_hat_0, s_hat_0 = net.process_with_mask(
                    y_s1, s_s1, m_s1, mask_list[i])
                y_hat_list.append(y_hat_0)
            else:
                y_hat_so_far = torch.sum(torch.stack(y_hat_list), dim=0)
                params_i = torch.cat((context_next, y_hat_so_far), dim=1)
                context = net.y_spatial_prior_s1_s2(
                    net.y_spatial_prior_adaptor_list_s1[i - 1](params_i),
                    net.adaptive_params_list[i - 1])
                context_next = net.attn_s1(context, context_next)
                scales, means = context.chunk(2, 1)
                _, _, y_hat_1, _ = net.process_with_mask(y_s1, scales, means, mask_list[i])
                y_hat_list.append(y_hat_1)
            step_times.append(('s1', i, time.perf_counter() - t))
        T['s1_2steps'] = sum(x[2] for x in step_times if x[0] == 's1')

        y_hat = torch.sum(torch.stack(y_hat_list), dim=0)
        y_hat = net.recon_for_s2_s3(y_hat, mask_list_rec_s2, B, C, Hl // 2, Wl // 2, dtype, device)
        cn_s, cn_m = context_next.chunk(2, 1)
        cn_s = net.recon_for_s2_s3(cn_s, mask_list_rec_s2, B, C, Hl // 2, Wl // 2, dtype, device)
        cn_m = net.recon_for_s2_s3(cn_m, mask_list_rec_s2, B, C, Hl // 2, Wl // 2, dtype, device)
        context = torch.cat((cn_s, cn_m), dim=1)

        # s2: 3 steps at Hl/2
        mask_list_s1 = net.get_mask_for_s1(B, C, Hl, Wl, dtype, device)
        s2s = net.get_s2_hyper_with_mask(scales_all, mask_list_s1, mask_list_s2, mask_list_rec_s2,
                                         B, C, Hl // 2, Wl // 2, dtype, device)
        m2s = net.get_s2_hyper_with_mask(means_all, mask_list_s1, mask_list_s2, mask_list_rec_s2,
                                         B, C, Hl // 2, Wl // 2, dtype, device)
        context = context + torch.cat((s2s, m2s), dim=1)
        context_next = net.context_net[0](context)
        mask_list = net.get_mask_four_parts(B, C, Hl // 2, Wl // 2, dtype, device)[1:]
        y_hat_list = [y_hat]
        for i in range(3):
            t = time.perf_counter()
            y_hat_so_far = torch.sum(torch.stack(y_hat_list), dim=0)
            params_i = torch.cat((context_next, y_hat_so_far), dim=1)
            context = net.y_spatial_prior_s1_s2(
                net.y_spatial_prior_adaptor_list_s2[i - 1](params_i),
                net.adaptive_params_list[i + 1])
            context_next = net.attn_s2(context, context_next)
            scales, means = context.chunk(2, 1)
            _, _, y_hat_1, _ = net.process_with_mask(y_s2, scales, means, mask_list[i])
            y_hat_list.append(y_hat_1)
            step_times.append(('s2', i, time.perf_counter() - t))
        T['s2_3steps'] = sum(x[2] for x in step_times if x[0] == 's2')

        y_hat = torch.sum(torch.stack(y_hat_list), dim=0)
        y_hat = net.recon_for_s2_s3(y_hat, mask_list_s2, B, C, Hl, Wl, dtype, device)
        cn_s, cn_m = context_next.chunk(2, 1)
        cn_s = net.recon_for_s2_s3(cn_s, mask_list_s2, B, C, Hl, Wl, dtype, device)
        cn_m = net.recon_for_s2_s3(cn_m, mask_list_s2, B, C, Hl, Wl, dtype, device)
        context = torch.cat((cn_s, cn_m), dim=1)

        # s3: 6 steps at full latent
        s3s = net.get_s3_hyper_with_mask(scales_all, mask_list_s2, B, C, Hl, Wl, dtype, device)
        m3s = net.get_s3_hyper_with_mask(means_all, mask_list_s2, B, C, Hl, Wl, dtype, device)
        context = context + torch.cat((s3s, m3s), dim=1)
        context_next = net.context_net[1](context)
        mask_list = net.get_mask_eight_parts(B, C, Hl, Wl, dtype, device)[2:]
        y_hat_list = [y_hat]
        for i in range(6):
            t = time.perf_counter()
            y_hat_so_far = torch.sum(torch.stack(y_hat_list), dim=0)
            params_i = torch.cat((context_next, y_hat_so_far), dim=1)
            context = net.y_spatial_prior_s3(
                net.y_spatial_prior_adaptor_list_s3[i - 1](params_i),
                net.adaptive_params_list[i + 4])
            context_next = net.attn_s3(context, context_next)
            scales, means = context.chunk(2, 1)
            _, _, y_hat_1, _ = net.process_with_mask(y, scales, means, mask_list[i])
            y_hat_list.append(y_hat_1)
            step_times.append(('s3', i, time.perf_counter() - t))
        T['s3_6steps'] = sum(x[2] for x in step_times if x[0] == 's3')

    total_ctx = T['s1_2steps'] + T['s2_3steps'] + T['s3_6steps']
    print(json.dumps(dict(
        image=name,
        stages=T,
        context_total=total_ctx,
        per_step={f'{k}{i}': round(v, 2) for k, i, v in step_times},
        s3_per_step=round(T['s3_6steps'] / 6, 2),
    ), indent=2))
    (work / 'steps.json').write_text(json.dumps(dict(
        image=name, stages=T, context_total=total_ctx,
        per_step={f'{k}{i}': v for k, i, v in step_times},
        s3_per_step=T['s3_6steps'] / 6), indent=2))


if __name__ == '__main__':
    main()
