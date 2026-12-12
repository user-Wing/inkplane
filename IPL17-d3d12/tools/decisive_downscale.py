"""DECISIVE TEST: is 0.7x AOM-P4 volume reachable without a neural codec?

For each base resolution R in {3840x2160, 2560x1440, 1920x1080, 1280x720}:
  * downscale source to R with Lanczos, encode at AOM p4 with a CRF sweep
  * upscale the decode back to 3840x2160 (Lanczos), then score the 1920x1080 VMAF view
  * bracket the byte count at the *same* target VMAF the 4K direct encode reaches

If bytes(1080p base -> upscale) / bytes(4K direct) at equal VMAF is already < 0.7,
the volume target needs no neural network at all, and the whole problem becomes speed.
"""
import argparse, json, math, os, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = Path(r'D:\Animation-Frame\Frames\20X-3840-2160')
FF = Path(r'C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\ffmpeg.exe')
MODEL = Path(r'C:\Private\ffmpeg-native\deps-full\vmaf\model\vmaf_v1.0.16\vmaf_v1.0.16_3d0h.json')
W, H, VW, VH = 3840, 2160, 1920, 1080
THREADS = os.cpu_count()
TAGS = ['-color_range', 'pc', '-colorspace', 'bt709', '-color_primaries', 'bt709',
        '-color_trc', 'bt709', '-chroma_sample_location', 'center']
CONV = ('scale=out_color_matrix=bt709:out_range=full:flags=bicubic+accurate_rnd+full_chroma_int:'
        'out_h_chr_pos=128:out_v_chr_pos=128,format=yuv420p10le')
VIEW = ('flags=bicubic+accurate_rnd+bitexact:in_range=pc:out_range=tv:'
        'in_color_matrix=bt709:out_color_matrix=bt709:in_chroma_loc=center:out_chroma_loc=center')


def run(cmd, work, timeout=3600):
    t = time.perf_counter()
    p = subprocess.run([str(c) for c in cmd], cwd=work, capture_output=True, timeout=timeout)
    el = time.perf_counter() - t
    if p.returncode:
        raise RuntimeError(f'{Path(str(cmd[0])).name} {p.returncode}: '
                           f'{p.stderr.decode(errors="replace")[-2500:]}')
    return el


def raw_in(w, h):
    return ['-f', 'rawvideo', '-pixel_format', 'yuv420p10le', '-video_size', f'{w}x{h}', *TAGS]


def scale(src, sw, sh, dw, dh, out, work):
    run([FF, '-nostdin', '-hide_banner', '-v', 'error', '-y', *raw_in(sw, sh), '-i', src,
         '-map', '0:v:0', '-vf',
         f'scale={dw}:{dh}:flags=lanczos+accurate_rnd+bitexact:in_range=pc:out_range=pc:'
         f'in_chroma_loc=center:out_chroma_loc=center',
         '-frames:v', '1', '-pix_fmt', 'yuv420p10le', '-f', 'rawvideo', out], work)


def aom(src, w, h, crf, stream, work, threads=None):
    return run([FF, '-nostdin', '-hide_banner', '-v', 'error', '-y', *raw_in(w, h), '-i', src,
                '-map', '0:v:0', '-frames:v', '1', '-c:v', 'libaom-av1', '-usage', 'allintra',
                '-cpu-used', '4', '-still-picture', '1', '-threads:v', str(threads or THREADS),
                '-row-mt', '1', '-b:v', '0', '-crf', crf, *TAGS, '-pix_fmt', 'yuv420p10le',
                '-f', 'obu', stream], work)


def decode(stream, out, work):
    run([FF, '-nostdin', '-hide_banner', '-v', 'error', '-y', '-c:v', 'libdav1d', '-threads', '1',
         '-f', 'obu', '-i', stream, '-map', '0:v:0', '-c:v', 'rawvideo', '-threads:v', '1',
         '-pix_fmt', 'yuv420p10le', '-fps_mode', 'passthrough', '-f', 'rawvideo', out], work)


def score(rec4k, refv, work):
    d10 = work / 'v.yuv'
    run([FF, '-hide_banner', '-nostdin', '-v', 'error', '-xerror', '-y', '-filter_threads', '1',
         *raw_in(W, H), '-i', rec4k, '-map', '0:v:0',
         '-vf', f'scale=w={VW}:h={VH}:{VIEW},format=pix_fmts=yuv420p10le,setsar=1',
         '-frames:v', '1', '-c:v', 'rawvideo', '-threads:v', '1', '-pix_fmt', '+yuv420p10le',
         '-f', 'rawvideo', d10], work)
    return vmaf(d10, refv, work)


def vmaf(d10, refv, work):
    if not (work / 'model.json').exists():
        shutil.copyfile(MODEL, work / 'model.json')
    opts = r'\\:'.join(['path=model.json', f'cambi.enc_width={W}', f'cambi.enc_height={H}',
                        'cambi.enc_bitdepth=10'])
    graph = (f'[0:v]setpts=PTS-STARTPTS[d];[1:v]setpts=PTS-STARTPTS[r];'
             f'[d][r]libvmaf=model={opts}:log_fmt=json:log_path=score.json:n_threads=1')
    run([FF, '-hide_banner', '-nostdin', '-v', 'error', '-xerror', '-y', '-filter_complex_threads', '1',
         '-f', 'rawvideo', '-pixel_format', 'yuv420p10le', '-video_size', f'{VW}x{VH}',
         '-framerate', '24', '-chroma_sample_location', 'center', '-color_range', 'tv',
         '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-i', d10,
         '-f', 'rawvideo', '-pixel_format', 'yuv420p10le', '-video_size', f'{VW}x{VH}',
         '-framerate', '24', '-chroma_sample_location', 'center', '-color_range', 'tv',
         '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-i', refv,
         '-filter_complex', graph, '-frames:v', '1', '-f', 'null', '-'], work)
    return json.loads((work / 'score.json').read_bytes())['frames'][0]['metrics']['vmaf']


def bracket(points, target):
    by = sorted(points, key=lambda p: p['crf'])
    pairs = [(a, b) for a, b in zip(by, by[1:]) if a['vmaf'] >= target >= b['vmaf']]
    if not pairs:
        return None
    a, b = min(pairs, key=lambda p: p[1]['crf'] - p[0]['crf'])
    t = (a['vmaf'] - target) / (a['vmaf'] - b['vmaf'])
    byt = math.exp((1 - t) * math.log(a['bytes']) + t * math.log(b['bytes']))
    return dict(bytes=byt, enc_s=a['enc_s'], crf=(a['crf'], b['crf']),
                vmaf=(a['vmaf'], b['vmaf']), span=a['vmaf'] - b['vmaf'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='083de90a97cd18c79b4f5811')
    ap.add_argument('--targets', type=float, nargs='*', default=[85.0, 90.0, 93.0])
    a = ap.parse_args()
    work = ROOT / 'work' / 'decisive' / a.only
    work.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(MODEL, work / 'model.json')
    fourk = work / 'native4k.yuv'
    if not fourk.exists():
        run([FF, '-nostdin', '-hide_banner', '-v', 'error', '-y', '-i', SRC / f'{a.only}.png',
             '-vf', CONV, '-frames:v', '1', '-pix_fmt', 'yuv420p10le', '-f', 'rawvideo', fourk], work)
    ref = work / 'ref1080.yuv'
    if not ref.exists():
        run([FF, '-hide_banner', '-nostdin', '-v', 'error', '-xerror', '-y', '-filter_threads', '1',
             *raw_in(W, H), '-i', fourk, '-map', '0:v:0',
             '-vf', f'scale=w={VW}:h={VH}:{VIEW},format=pix_fmts=yuv420p10le,setsar=1',
             '-frames:v', '1', '-c:v', 'rawvideo', '-threads:v', '1', '-pix_fmt', '+yuv420p10le',
             '-f', 'rawvideo', ref], work)

    results = {}
    for bw, bh in ((3840, 2160), (2560, 1440), (1920, 1080), (1280, 720)):
        tag = f'{bw}x{bh}'
        base = work / f'base-{tag}.yuv'
        if bw == W:
            base = fourk
        elif not base.exists():
            scale(fourk, W, H, bw, bh, base, work)
        pts = []
        # Coarse sweep; refine around the seeds afterwards.
        for crf in (21, 27, 33, 39, 45, 51):
            st = work / f'{tag}-c{crf}.obu'
            if not st.exists() or st.stat().st_size == 0:
                enc = aom(base, bw, bh, crf, st, work)
            else:
                enc = None
            dec = work / f'{tag}-c{crf}.dec.yuv'
            decode(st, dec, work)
            if (bw, bh) != (W, H):
                up = work / f'{tag}-c{crf}.up.yuv'
                scale(dec, bw, bh, W, H, up, work)
                dec.unlink(missing_ok=True)
                view = score(up, ref, work)
            else:
                view = score(dec, ref, work)
                dec.unlink(missing_ok=True)
            pts.append(dict(crf=crf, bytes=st.stat().st_size, enc_s=enc, vmaf=view))
            print(f'{tag} crf{crf}: {st.stat().st_size:8d} B '
                  f'{("%.2fs" % enc) if enc else "cached":>7} vmaf={view:.3f}', flush=True)
        row = dict(points=pts, targets={})
        for t in a.targets:
            row['targets'][t] = bracket(pts, t)
        results[tag] = row
        (work / 'results.json').write_text(json.dumps(results, indent=2))

    print('\n=== equal-VMAF volume vs 4K direct ===')
    ref_row = results['3840x2160']['targets']
    for t in a.targets:
        base_t = ref_row.get(t)
        if not base_t:
            print(f'VMAF {t}: 4K not bracketed')
            continue
        print(f'VMAF {t}: 4K {base_t["bytes"]:9.0f} B')
        for tag in ('2560x1440', '1920x1080', '1280x720'):
            r = results[tag]['targets'].get(t)
            if r:
                print(f'   {tag}: {r["bytes"]:9.0f} B  ratio={r["bytes"]/base_t["bytes"]:.3f} '
                      f'enc={r["enc_s"]:.2f}s')
            else:
                print(f'   {tag}: not bracketed')


if __name__ == '__main__':
    main()
