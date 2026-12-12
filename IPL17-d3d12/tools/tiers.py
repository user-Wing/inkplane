"""Multi-tier ladder: measure speed AND volume for several model sizes at native 4K,
per-image, so we can see how close each tier gets to AOM p4.

Tiers so far
  large-l13 : HPCM-Large, lambda 0.013   (89.7 M params, 12 PConvRB in g_a/g_s)
  base-*    : HPCM-Base,  lambda varies  (8 PConvRB -> ~2/3 the FLOPs)
  frappe-18 / frappe-21 : FRAPPE variants (different structure, no progressive context)

Each tier is bracketed against AOM p4 at the SAME VMAF, and reported separately for the
two quality bands the brief asks about:
    band A : 85 <= VMAF <= 93   (fast, small files)
    band B : 93 < VMAF <= 97    (high fidelity)

Native 4K only. One image per process to keep the 4K activations inside 31 GB.

Usage:
  python tools/tiers.py --tier base-0.013 --only <image>
  python tools/tiers.py --tier base-0.013 --all
"""
import argparse, gc, json, math, os, struct, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT.parent
OFFICIAL = LAB / 'IPL15-baseline' / 'official'
BASE_W = ROOT / 'weights'
LARGE_W = LAB / 'IPL16-p1' / 'weights'
OFFICIAL_W = OFFICIAL / 'weights'
sys.path[:0] = [str(OFFICIAL), str(OFFICIAL / 'LIC-HPCM')]

import numpy as np
import torch
import torch.nn.functional as F

FF = Path(r'C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\ffmpeg.exe')
MODEL = Path(r'C:\Private\ffmpeg-native\deps-full\vmaf\model\vmaf_v1.0.16\vmaf_v1.0.16_3d0h.json')
SRC = Path(r'D:\Animation-Frame\Frames\20X-3840-2160')
W, H, VW, VH = 3840, 2160, 1920, 1080
TAGS = ['-color_range', 'pc', '-colorspace', 'bt709', '-color_primaries', 'bt709',
        '-color_trc', 'bt709', '-chroma_sample_location', 'center']
CONV = ('scale=out_color_matrix=bt709:out_range=full:flags=bicubic+accurate_rnd+full_chroma_int:'
        'out_h_chr_pos=128:out_v_chr_pos=128,format=yuv420p10le')
VIEW = ('flags=bicubic+accurate_rnd+bitexact:in_range=pc:out_range=tv:'
        'in_color_matrix=bt709:out_color_matrix=bt709:in_chroma_loc=center:out_chroma_loc=center')

# tier name -> (family, lambda string, weights dir, lambda index for HPCM_Q)
TIERS = {
    'large-0.0018': ('large', '0.0018', LARGE_W),
    'large-0.0067': ('large', '0.0067', LARGE_W),
    'large-0.013':  ('large', '0.013',  LARGE_W),
    'large-0.025':  ('large', '0.025',  OFFICIAL_W),
    'large-0.0483': ('large', '0.0483', OFFICIAL_W),
    'base-0.0018':  ('base',  '0.0018', BASE_W),
    'base-0.0035':  ('base',  '0.0035', BASE_W),
    'base-0.0067':  ('base',  '0.0067', BASE_W),
    'base-0.013':   ('base',  '0.013',  BASE_W),
    'base-0.025':   ('base',  '0.025',  BASE_W),
    'frappe-18':    ('frappe', '18',    OFFICIAL_W),
    'frappe-21':    ('frappe', '21',    OFFICIAL_W),
}


def pipe(cmd, data=None):
    p = subprocess.run([str(c) for c in cmd], input=data, capture_output=True)
    if p.returncode:
        raise RuntimeError(f'{Path(str(cmd[0])).name}: {p.stderr.decode(errors="replace")[-2000:]}')
    return p.stdout


def rgb_of(raw, w, h):
    return pipe([FF, '-v', 'error', '-threads', '1', '-filter_threads', '1',
                 '-f', 'rawvideo', '-video_size', f'{w}x{h}', '-pixel_format', 'yuv420p10le',
                 *TAGS, '-i', 'pipe:0', '-vf',
                 'scale=flags=bicubic+accurate_rnd+bitexact:in_range=pc:out_range=pc:'
                 'in_color_matrix=bt709:out_color_matrix=bt709:in_chroma_loc=center:out_chroma_loc=center,'
                 'format=rgb48le', '-frames:v', '1', '-threads', '1', '-pix_fmt', '+rgb48le',
                 '-f', 'rawvideo', 'pipe:1'], raw)


def yuv_of(rgb, w, h):
    return pipe([FF, '-v', 'error', '-threads', '1', '-filter_threads', '1',
                 '-f', 'rawvideo', '-video_size', f'{w}x{h}', '-pixel_format', 'rgb48le',
                 '-i', 'pipe:0', '-vf',
                 'scale=flags=bicubic+accurate_rnd+bitexact:in_range=pc:out_range=pc:'
                 'in_color_matrix=bt709:out_color_matrix=bt709:in_chroma_loc=center:out_chroma_loc=center,'
                 'format=yuv420p10le', '-frames:v', '1', '-threads', '1', '-pix_fmt', '+yuv420p10le',
                 '-f', 'rawvideo', 'pipe:1'], rgb)


def score(rec4k, refv, work):
    v10 = pipe([FF, '-hide_banner', '-nostdin', '-v', 'error', '-xerror', '-y', '-filter_threads', '1',
                '-f', 'rawvideo', '-video_size', f'{W}x{H}', '-pixel_format', 'yuv420p10le', *TAGS,
                '-i', 'pipe:0', '-map', '0:v:0',
                '-vf', f'scale=w={VW}:h={VH}:{VIEW},format=pix_fmts=yuv420p10le,setsar=1',
                '-frames:v', '1', '-c:v', 'rawvideo', '-threads:v', '1', '-pix_fmt', '+yuv420p10le',
                '-f', 'rawvideo', 'pipe:1'], rec4k)
    (work / 'v1080.yuv').write_bytes(v10)
    if not (work / 'model.json').exists():
        import shutil
        shutil.copyfile(MODEL, work / 'model.json')
    opts = r'\\:'.join(['path=model.json', f'cambi.enc_width={W}', f'cambi.enc_height={H}',
                        'cambi.enc_bitdepth=10'])
    graph = (f'[0:v]setpts=PTS-STARTPTS[d];[1:v]setpts=PTS-STARTPTS[r];'
             f'[d][r]libvmaf=model={opts}:log_fmt=json:log_path=score.json:n_threads=1')
    D = ['-f', 'rawvideo', '-pixel_format', 'yuv420p10le', '-video_size', f'{VW}x{VH}',
         '-framerate', '24', '-chroma_sample_location', 'center', '-color_range', 'tv',
         '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709']
    subprocess.run([str(c) for c in [FF, '-hide_banner', '-nostdin', '-v', 'error', '-xerror', '-y',
                                     '-filter_complex_threads', '1', *D, '-i', work / 'v1080.yuv',
                                     *D, '-i', refv, '-filter_complex', graph, '-frames:v', '1',
                                     '-f', 'null', '-']], cwd=work, capture_output=True, check=True)
    (work / 'v1080.yuv').unlink(missing_ok=True)
    return json.loads((work / 'score.json').read_bytes())['frames'][0]['metrics']['vmaf']


def build(tier):
    family, lam, wdir = TIERS[tier]
    if family in ('large', 'base'):
        sys.path.insert(0, str(ROOT / 'tools'))
        from hpcm_base_cpu import load_base_model, load_large_model
        net = (load_large_model() if family == 'large' else load_base_model())()
        net = net.eval()
        sd = torch.load(wdir / f'hpcm-{family}-{lam}.pth', map_location='cpu',
                        weights_only=True)
        # HPCM_Base registers adaptive_params_list as an nn.ParameterList, so those keys are
        # expected in state_dict but the released checkpoints do not carry them (the authors
        # initialise them to ones and never train them). Large keeps them in a plain list and
        # therefore has no such keys. Accept exactly that difference and nothing else.
        # Note: base.py overrides load_state_dict without returning the result, so call
        # torch.nn.Module's implementation directly.
        missing, unexpected = torch.nn.Module.load_state_dict(net, sd, strict=False)
        bad_missing = [k for k in missing if 'adaptive_params_list' not in k]
        if bad_missing or unexpected:
            raise RuntimeError(f'{tier}: state_dict mismatch '
                               f'missing={bad_missing[:6]} unexpected={list(unexpected)[:6]}')
        net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
        return net, family, lam
    # FRAPPE
    sys.path.insert(0, str(OFFICIAL / 'compressors-wheel'))
    from compressors.frappe.model import load_progressive_model
    from safetensors.torch import load_file
    from types import SimpleNamespace
    cfg = SimpleNamespace(**json.loads((OFFICIAL_W / 'frappe-config.json').read_text()))
    net = load_progressive_model(load_file(OFFICIAL_W / f'frappe-{lam}.safetensors'), cfg,
                                 int(lam), 'cpu').eval()
    return net, family, lam


def roundtrip(net, family, raw, w, h):
    """Encode+decode one frame at w x h. Returns (bytes, yuv420p10le reconstruction)."""
    if family in ('large', 'base'):
        rgb = rgb_of(raw, w, h)
        x = torch.from_numpy(np.frombuffer(rgb, dtype='<u2').astype(np.float32)).reshape(h, w, 3)
        x = x.permute(2, 0, 1)[None] / 65535
        del rgb
        dy, dx = -h % 256, -w % 256
        padded = F.pad(x, (dx // 2, dx - dx // 2, dy // 2, dy - dy // 2))
        del x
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
            from src.entropy_models import ubransEncoder, ubransDecoder
            ez = ubransEncoder()
            net.compress_symbols(z_res, net.build_indexes_z(z_res.size()),
                                 net.quantized_cdf_z.cpu().numpy(), net.cdf_length_z.cpu().numpy(),
                                 net.offset_z.cpu().numpy(), ez)
            zs = ez.flush()
            ey = ubransEncoder()
            for i in range(len(yq)):
                net.compress_symbols(yq[i], net.build_indexes_conditional(scales[i]),
                                     net.quantized_cdf_y.cpu().numpy(),
                                     net.cdf_length_y.cpu().numpy(),
                                     net.offset_y.cpu().numpy(), ey)
            ys = ey.flush()
            del y, yq, scales, params
            gc.collect()
            dz = ubransDecoder()
            dz.set_stream(zs)
            zh = net.decompress_symbols(net.build_indexes_z(z_res.size()),
                                        net.quantized_cdf_z.cpu().numpy(),
                                        net.cdf_length_z.cpu().numpy(),
                                        net.offset_z.cpu().numpy(), dz)
            zh = zh + net.means_hyper
            p2 = net.h_s(zh)
            del zh
            gc.collect()
            dy2 = ubransDecoder()
            dy2.set_stream(ys)
            yh = net.decompress_hpcm(p2, net.y_spatial_prior_adaptor_list_s1,
                                     net.y_spatial_prior_s1_s2, net.y_spatial_prior_adaptor_list_s2,
                                     net.y_spatial_prior_s1_s2, net.y_spatial_prior_adaptor_list_s3,
                                     net.y_spatial_prior_s3, net.adaptive_params_list,
                                     net.context_net, dy2)
            del p2
            gc.collect()
            out = net.g_s(yh)
            del yh
            gc.collect()
        top, left = (out.shape[2] - h) // 2, (out.shape[3] - w) // 2
        out = out[:, :, top:top + h, left:left + w].clamp(0, 1)
        rgbout = (out[0].permute(1, 2, 0) * 65535).round().numpy().astype('<u2').tobytes()
        del out
        gc.collect()
        rec = yuv_of(rgbout, w, h)
        return len(ys) + len(zs), rec

    # FRAPPE: uses the author's helper for exactness
    from compressors.frappe import entropy_coding_hybrid as ent
    rgb = rgb_of(raw, w, h)
    x = torch.from_numpy(np.frombuffer(rgb, dtype='<u2').astype(np.float32)).reshape(h, w, 3)
    x = x.permute(2, 0, 1)[None] / 65535
    del rgb
    padded = F.pad(x * 2 - 1, (0, -w % 32, 0, -h % 32), mode='replicate')
    del x
    with torch.inference_mode():
        latents = [z.round().clamp(-127, 127).to(torch.int8) for z in net.encode(padded)]
        payload = ent.encode_latents(ent.arrange_latents(latents))
        del latents
        gc.collect()
        arr = ent.unarrange_latents(ent.decode_latents(payload), net.scale_groups)
        decoded = (net.decode(arr)[:, :, :h, :w].clamp(-1, 1) + 1) / 2
        del arr
        gc.collect()
    rgbout = (decoded[0].permute(1, 2, 0).clamp(0, 1) * 65535).round().numpy().astype('<u2').tobytes()
    del decoded
    gc.collect()
    rec = yuv_of(rgbout, w, h)
    return len(payload), rec


def aom_bytes_at(vmaf, base_row):
    pts = [dict(bytes=v['bytes'], vmaf=v['vmaf']) for v in base_row['points'].values()]
    pts.sort(key=lambda p: p['vmaf'])
    for a, b in zip(pts, pts[1:]):
        if a['vmaf'] <= vmaf <= b['vmaf']:
            t = (vmaf - a['vmaf']) / (b['vmaf'] - a['vmaf'])
            return math.exp((1 - t) * math.log(max(a['bytes'], 1)) + t * math.log(max(b['bytes'], 1)))
    return None


def run_one(tier, name, stage):
    work = stage / tier / name
    work.mkdir(parents=True, exist_ok=True)
    rawf = work / 'native4k.yuv'
    if not rawf.exists():
        pipe([FF, '-nostdin', '-hide_banner', '-v', 'error', '-y', '-i', SRC / f'{name}.png',
              '-vf', CONV, '-frames:v', '1', '-pix_fmt', 'yuv420p10le', '-f', 'rawvideo', str(rawf)])
    raw = rawf.read_bytes()
    refv = work / 'ref1080.yuv'
    if not refv.exists():
        refv.write_bytes(pipe([FF, '-hide_banner', '-nostdin', '-v', 'error', '-xerror', '-y',
                               '-filter_threads', '1', '-f', 'rawvideo', '-video_size', f'{W}x{H}',
                               '-pixel_format', 'yuv420p10le', *TAGS, '-i', 'pipe:0', '-map', '0:v:0',
                               '-vf', f'scale=w={VW}:h={VH}:{VIEW},format=pix_fmts=yuv420p10le,setsar=1',
                               '-frames:v', '1', '-c:v', 'rawvideo', '-threads:v', '1',
                               '-pix_fmt', '+yuv420p10le', '-f', 'rawvideo', 'pipe:1'], raw))
    t0 = time.perf_counter()
    net, family, lam = build(tier)
    load_s = time.perf_counter() - t0
    t = time.perf_counter()
    nbytes, rec = roundtrip(net, family, raw, W, H)
    roundtrip_s = time.perf_counter() - t
    del net
    gc.collect()
    v = score(rec, refv, work)
    del rec
    gc.collect()
    rawf.unlink(missing_ok=True)
    return dict(tier=tier, image=name, family=family, lam=lam, bytes=nbytes, vmaf=v,
                load_s=round(load_s, 2), roundtrip_s=round(roundtrip_s, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', required=True, choices=sorted(TIERS))
    ap.add_argument('--only')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--threads', type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    stage = ROOT / 'work' / 'tiers'
    stage.mkdir(parents=True, exist_ok=True)
    dest = stage / f'{args.tier}.json'
    data = json.loads(dest.read_text()) if dest.exists() else {}
    base = json.loads((ROOT / 'baseline' / 'aom-p4.json').read_text())

    names = [args.only] if args.only else sorted(p.stem for p in SRC.glob('*.png'))
    for name in names:
        if name in data:
            print(f'{name}: cached', flush=True)
            continue
        row = run_one(args.tier, name, stage)
        ab = aom_bytes_at(row['vmaf'], base['images'][name])
        row['aom_at_vmaf'] = ab
        row['ratio_vs_aom'] = row['bytes'] / ab if ab else None
        data[name] = row
        dest.write_text(json.dumps(data, indent=2))
        print(f"{args.tier} {name[:10]}: {row['bytes']:>8,} B vmaf={row['vmaf']:6.2f} "
              f"ratio={(row['ratio_vs_aom'] or 0):.3f} rt={row['roundtrip_s']:5.1f}s", flush=True)


if __name__ == '__main__':
    main()
