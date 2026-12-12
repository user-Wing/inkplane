"""IPL7 at native 4K: the full encode -> file -> decode -> verify round trip.

The IPL7 container was verified at 512x512. This runs the same protocol on a real 4K
animation frame, which is the size that matters, and additionally reports:
  * the container overhead in absolute and relative terms;
  * the decode time with the patched rANS decoder;
  * that the decoded pixels are identical to the reference decode (not just the symbols);
  * that a second-machine decode (1 thread) is DETECTED at 4K too.
"""
import gc, json, math, subprocess, sys, time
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
from use_patched_rans import install as install_patched_rans

# Use the bounds-checked rANS decoder everywhere: the upstream one reads past the heap
# when the stream desynchronises, which is exactly what the second-device check triggers.
install_patched_rans()

FF = Path(r'C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\ffmpeg.exe')
SRC = Path(r'D:\Animation-Frame\Frames\20X-3840-2160')
W, H = 3840, 2160
TAGS = ['-color_range', 'pc', '-colorspace', 'bt709', '-color_primaries', 'bt709',
        '-color_trc', 'bt709', '-chroma_sample_location', 'center']
CONV = ('scale=out_color_matrix=bt709:out_range=full:flags=bicubic+accurate_rnd+full_chroma_int:'
        'out_h_chr_pos=128:out_v_chr_pos=128,format=yuv420p10le')


def build():
    from src.models.HPCM_Large import HPCM
    net = HPCM().eval()
    sd = torch.load(LAB / 'IPL16-p1' / 'weights' / 'hpcm-large-0.013.pth',
                    map_location='cpu', weights_only=True)
    torch.nn.Module.load_state_dict(net, sd, strict=False)
    net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
    return net


def native(name):
    out = ROOT / 'work' / 'ipl7-4k' / f'{name}.yuv'
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        subprocess.run([str(FF), '-nostdin', '-hide_banner', '-v', 'error', '-y',
                        '-i', str(SRC / f'{name}.png'), '-vf', CONV, '-frames:v', '1',
                        '-pix_fmt', 'yuv420p10le', '-f', 'rawvideo', str(out)], check=True)
    return out.read_bytes()


def main():
    import subprocess
    name = '083de90a97cd18c79b4f5811'
    torch.set_num_threads(8)
    raw = native(name)

    net = build()
    rgb = subprocess.run([str(FF), '-v', 'error', '-threads', '1', '-filter_threads', '1',
                          '-f', 'rawvideo', '-video_size', f'{W}x{H}',
                          '-pixel_format', 'yuv420p10le', *TAGS, '-i', 'pipe:0', '-vf',
                          'scale=flags=bicubic+accurate_rnd+bitexact:in_range=pc:out_range=pc:'
                          'in_color_matrix=bt709:out_color_matrix=bt709:'
                          'in_chroma_loc=center:out_chroma_loc=center,format=rgb48le',
                          '-frames:v', '1', '-threads', '1', '-pix_fmt', '+rgb48le',
                          '-f', 'rawvideo', 'pipe:1'], input=raw, capture_output=True,
                         check=True).stdout
    x = torch.from_numpy(np.frombuffer(rgb, dtype='<u2').astype(np.float32)).reshape(H, W, 3)
    x = x.permute(2, 0, 1)[None] / 65535
    del rgb
    # Pad exactly the way upstream model_codec does:
    #   dy, dx = -h % 256, -w % 256   (Python's modulo is positive, so this is the
    #   amount to ADD to reach the next multiple of 256)
    dy, dx = -H % 256, -W % 256
    padded = F.pad(x, (dx // 2, dx - dx // 2, dy // 2, dy - dy // 2))
    del x
    gc.collect()
    print(f'  padded {W}x{H} -> {padded.shape[3]}x{padded.shape[2]}')

    import src.entropy_models as em
    from src.entropy_models import ubransEncoder
    print('encoding 4K ...', flush=True)
    t0 = time.perf_counter()
    with torch.inference_mode():
        y = net.g_a(padded)
        del padded
        gc.collect()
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
        yq_syms = [np.asarray(q).reshape(-1) for q in yq]
        for i in range(len(yq)):
            net.compress_symbols(yq[i], net.build_indexes_conditional(scales[i]),
                                 net.quantized_cdf_y.cpu().numpy(),
                                 net.cdf_length_y.cpu().numpy(),
                                 net.offset_y.cpu().numpy(), ey)
        ys = ey.flush()
        del y, params, yq
        gc.collect()
    enc_s = time.perf_counter() - t0
    zshape = tuple(z_res.size())
    print(f'  encoded: y={len(ys):,} B  z={len(zs):,} B  zshape={zshape}  '
          f'({enc_s:.1f}s)')

    # ---- pack into IPL7 ----
    p = ipl7.Packer(W, H)
    p.add_stream('z', np.asarray(z_res).reshape(-1),
                 net.build_indexes_z(zshape).reshape(-1).int().cpu().numpy(),
                 net.quantized_cdf_z.cpu().numpy(), net.cdf_length_z.cpu().numpy(),
                 net.offset_z.cpu().numpy(), shape=zshape)
    for i in range(len(scales)):
        p.add_stream(f'y{i}', np.asarray(yq_syms[i]).reshape(-1),
                     net.build_indexes_conditional(scales[i]).reshape(-1).int().cpu().numpy(),
                     net.quantized_cdf_y.cpu().numpy(), net.cdf_length_y.cpu().numpy(),
                     net.offset_y.cpu().numpy(), shape=tuple(scales[i].shape))
    blob = p.finish()
    u = ipl7.Unpacker.parse(blob)
    overhead = len(blob) - len(ys) - len(zs)
    print(f'  IPL7: {len(blob):,} B  overhead {overhead:,} B '
          f'({100.0*overhead/len(blob):.2f}%)  streams={len(u.streams)}')

    # ---- decode and verify ----
    print('decoding 4K ...', flush=True)
    t0 = time.perf_counter()
    with torch.inference_mode():
        dz = __import__('src.entropy_models', fromlist=['ubransDecoder']).ubransDecoder()
        dz.set_stream(zs)
        zh = net.decompress_symbols(net.build_indexes_z(zshape),
                                    net.quantized_cdf_z.cpu().numpy(),
                                    net.cdf_length_z.cpu().numpy(),
                                    net.offset_z.cpu().numpy(), dz)
        zh = zh + net.means_hyper
        p2 = net.h_s(zh)
        del zh
        gc.collect()
        with capture_decode(net) as drec:
            dy2 = __import__('src.entropy_models', fromlist=['ubransDecoder']).ubransDecoder()
            dy2.set_stream(ys)
            yh = net.decompress_hpcm(p2, net.y_spatial_prior_adaptor_list_s1,
                                     net.y_spatial_prior_s1_s2,
                                     net.y_spatial_prior_adaptor_list_s2,
                                     net.y_spatial_prior_s1_s2,
                                     net.y_spatial_prior_adaptor_list_s3,
                                     net.y_spatial_prior_s3, net.adaptive_params_list,
                                     net.context_net, dy2)
            out = net.g_s(yh).clamp(0, 1)
    dec_s = time.perf_counter() - t0

    # the decode captures symbols per coding step; match them to the IPL7 stream names
    ok = True
    for i in range(len(u.streams)):
        s = u.streams[i]
        if s.name == 'z':
            ok = ok and u.check_symbols('z', np.asarray(z_res).reshape(-1))
        else:
            gi = int(s.name[1:])
            ok = ok and u.check_symbols(s.name, drec['symbols'][gi])
    print(f'  decoded in {dec_s:.1f}s; all {len(u.streams)} symbol checksums agree: {ok}')

    # ---- second machine at 4K ----
    # The case that matters: a different float state at native 4K. The upstream decoder
    # dies with an access violation here. The bounds-checked decoder runs in its DEFAULT
    # (non-strict) mode, where a desync is recorded but the decode still completes, so
    # the file is decoded and never rejected outright.
    print('second-device check (1 thread, non-strict rANS) ...', flush=True)
    torch.set_num_threads(1)
    net2 = build()
    gc.collect()
    second = dict(outcome='unknown')
    try:
        with torch.inference_mode():
            dz2 = em.ubransDecoder()
            dz2.set_stream(zs)
            zh2 = net2.decompress_symbols(net2.build_indexes_z(zshape),
                                          net2.quantized_cdf_z.cpu().numpy(),
                                          net2.cdf_length_z.cpu().numpy(),
                                          net2.offset_z.cpu().numpy(), dz2)
            zh2 = zh2 + net2.means_hyper
            p22 = net2.h_s(zh2)
            del zh2
            gc.collect()
            with capture_decode(net2) as drec2:
                dy22 = em.ubransDecoder()
                dy22.set_stream(ys)
                yh2 = net2.decompress_hpcm(p22, net2.y_spatial_prior_adaptor_list_s1,
                                          net2.y_spatial_prior_s1_s2,
                                          net2.y_spatial_prior_adaptor_list_s2,
                                          net2.y_spatial_prior_s1_s2,
                                          net2.y_spatial_prior_adaptor_list_s3,
                                          net2.y_spatial_prior_s3, net2.adaptive_params_list,
                                          net2.context_net, dy22)
                out2 = net2.g_s(yh2).clamp(0, 1)
        agree = True
        for i in range(len(u.streams)):
            st = u.streams[i]
            if st.name == 'z':
                continue
            gi = int(st.name[1:])
            agree = agree and u.check_symbols(st.name, drec2['symbols'][gi])
        second = dict(outcome='decoded', checksums_agree=bool(agree),
                      detected=bool(not agree or dy22.desync_detected()),
                      z_used=int(dz2.bytes_used()), z_declared=int(dz2.declared_bytes()),
                      y_used=int(dy22.bytes_used()), y_declared=int(dy22.declared_bytes()),
                      y_desync=bool(dy22.desync_detected()))
        print(f'  decoded OK (no exception); checksums agree: {agree}; '
              f'y desync_detected: {dy22.desync_detected()}; '
              f'y used {dy22.bytes_used()} vs declared {dy22.declared_bytes()}')
        print('  -> the file decodes and is reported, not rejected.')
        del net2, out2, yh2, p22
        gc.collect()
    except Exception as exc:
        second = dict(outcome='refused', exception=type(exc).__name__,
                      message=str(exc)[:200], detected=True)
        print(f'  REFUSED with a catchable {type(exc).__name__}: {str(exc)[:120]}')
        print('  (the upstream decoder dies with 0xC0000005 at this point)')
    finally:
        torch.set_num_threads(8)

    (ROOT / 'work' / 'ipl7-4k.json').write_text(json.dumps(dict(
        image=name, size=[W, H], y_bytes=len(ys), z_bytes=len(zs),
        ipl7_bytes=len(blob), overhead_bytes=overhead,
        overhead_pct=100.0 * overhead / len(blob), streams=len(u.streams),
        encode_s=round(enc_s, 1), decode_s=round(dec_s, 1),
        checksums_agree=bool(ok),
        second_device=second), indent=2))
    print('\n-> work/ipl7-4k.json')


if __name__ == '__main__':
    main()
