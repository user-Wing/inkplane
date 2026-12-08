"""Frozen 4K baseline: AOM cpu-used 4 (allintra, still-picture, all threads) size/speed/VMAF.

Protocol (single source of truth for every later comparison):
  * input  = 20 PNGs in D:\\Animation-Frame\\Frames\\20X-3840-2160, decoded once to one
             BT.709 full-range yuv420p10le frame each (3840x2160, center chroma).
  * codec  = libaom-av1, usage=allintra, cpu-used=4, still-picture=1, threads=all,
             row-mt=1, tiles=4x2 (explicit), crf swept per image.
  * quality= VMAF v1.0.16 (3H, 1080p viewport), exactly as IPC1-chroma/tools/fullframe_vmaf.
  * result = per-image bracketing of 85, 89, 93, 95, 97 by log-linear interpolation of
             file bytes between two real CRF points that straddle the target.
Everything is cached on disk so the sweep can be resumed.
"""
import argparse, hashlib, json, os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = Path(r'D:\Animation-Frame\Frames\20X-3840-2160')
FF = Path(r'C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\ffmpeg.exe')
MODEL = Path(r'C:\Private\ffmpeg-native\deps-full\vmaf\model\vmaf_v1.0.16\vmaf_v1.0.16_3d0h.json')
WORK = ROOT / 'work' / 'baseline'
RAW = WORK / 'raw'
OUT = ROOT / 'baseline'
W, H, VW, VH = 3840, 2160, 1920, 1080
THREADS = os.cpu_count()
TARGETS = (85.0, 89.0, 93.0, 95.0, 97.0)
TILES = '4x2'

TAGS = ['-color_range', 'pc', '-colorspace', 'bt709', '-color_primaries', 'bt709',
        '-color_trc', 'bt709', '-chroma_sample_location', 'center']
RAW10 = ['-f', 'rawvideo', '-pixel_format', 'yuv420p10le', '-video_size', f'{W}x{H}', *TAGS]
CONV = ('scale=out_color_matrix=bt709:out_range=full:flags=bicubic+accurate_rnd+full_chroma_int:'
        'out_h_chr_pos=128:out_v_chr_pos=128,format=yuv420p10le')
SCALE = ('flags=bicubic+accurate_rnd+bitexact:in_range=pc:out_range=tv:'
         'in_color_matrix=bt709:out_color_matrix=bt709:in_chroma_loc=center:out_chroma_loc=center')
D10 = ['-f', 'rawvideo', '-pixel_format', 'yuv420p10le', '-video_size', f'{VW}x{VH}',
       '-framerate', '24', '-chroma_sample_location', 'center',
       '-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709']


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def run(cmd, work=None, timeout=3600):
    t = time.perf_counter()
    p = subprocess.run([str(c) for c in cmd], cwd=work, capture_output=True, timeout=timeout)
    el = time.perf_counter() - t
    if p.returncode:
        raise RuntimeError(f'{Path(str(cmd[0])).name} exit {p.returncode}: '
                           f'{p.stderr.decode(errors="replace")[-3000:]}')
    return el


def save(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def names():
    return sorted(p.stem for p in SRC.glob('*.png'))


def native(name):
    r = RAW / f'{name}.yuv'
    if r.exists() and r.stat().st_size == W * H * 3:
        return r
    RAW.mkdir(parents=True, exist_ok=True)
    tmp = RAW / f'{name}.tmp.yuv'
    run([FF, '-nostdin', '-hide_banner', '-v', 'error', '-y', '-i', SRC / f'{name}.png',
         '-vf', CONV, '-frames:v', '1', '-pix_fmt', 'yuv420p10le', '-f', 'rawvideo', tmp])
    if tmp.stat().st_size != W * H * 3:
        raise RuntimeError(f'{name}: bad native size {tmp.stat().st_size}')
    os.replace(tmp, r)
    return r


def view(src, dst):
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    run([FF, '-hide_banner', '-nostdin', '-v', 'error', '-xerror', '-y', '-filter_threads', '1',
         *RAW10, '-i', src, '-map', '0:v:0',
         '-vf', f'scale=w={VW}:h={VH}:{SCALE},format=pix_fmts=yuv420p10le,setsar=1',
         '-frames:v', '1', '-c:v', 'rawvideo', '-threads:v', '1', '-pix_fmt', '+yuv420p10le',
         '-f', 'rawvideo', dst])


def vmaf(d10, refv, work):
    if not (work / 'model.json').exists():
        shutil.copyfile(MODEL, work / 'model.json')
    opts = r'\\:'.join(['path=model.json', f'cambi.enc_width={W}', f'cambi.enc_height={H}',
                        'cambi.enc_bitdepth=10'])
    graph = (f'[0:v]setpts=PTS-STARTPTS[d];[1:v]setpts=PTS-STARTPTS[r];'
             f'[d][r]libvmaf=model={opts}:log_fmt=json:log_path=score.json:n_threads=1')
    r = run([FF, '-hide_banner', '-nostdin', '-v', 'error', '-xerror', '-y', '-filter_complex_threads', '1',
             *D10, '-i', d10, *D10, '-i', refv, '-filter_complex', graph, '-frames:v', '1',
             '-f', 'null', '-'], work)
    data = json.loads((work / 'score.json').read_bytes())
    m = data['frames'][0]['metrics']
    keys = [k for k in m if k.startswith('cambi_')]
    if len(keys) != 1 or data['version'] != '3.2.0':
        raise RuntimeError(f'unexpected VMAF features: {keys} version={data.get("version")}')
    return float(m['vmaf']), r


def encode(name, crf):
    """Encode one native frame; return dict with bytes/enc_s/sha and decoded recon VMAF."""
    d = WORK / 'points' / name
    d.mkdir(parents=True, exist_ok=True)
    rec_file = d / 'points.json'
    book = json.loads(rec_file.read_bytes()) if rec_file.exists() else {}
    key = str(crf)
    if key in book:
        return book[key]
    raw = native(name)
    stream = d / f'crf{crf}.obu'
    if not (stream.exists() and stream.stat().st_size):
        enc_s = run([FF, '-nostdin', '-hide_banner', '-v', 'error', '-y', *RAW10, '-i', raw,
                     '-map', '0:v:0', '-frames:v', '1', '-c:v', 'libaom-av1', '-usage', 'allintra',
                     '-cpu-used', '4', '-still-picture', '1', '-threads:v', str(THREADS),
                     '-row-mt', '1', '-tiles', TILES, '-b:v', '0', '-crf', crf,
                     *TAGS, '-pix_fmt', 'yuv420p10le', '-f', 'obu', stream])
    else:
        enc_s = None
    rec = d / f'crf{crf}.rec.yuv'
    dec_s = run([FF, '-nostdin', '-hide_banner', '-v', 'error', '-y', '-c:v', 'libdav1d', '-threads', '1',
                 '-f', 'obu', '-i', stream, '-map', '0:v:0', '-c:v', 'rawvideo', '-threads:v', '1',
                 '-pix_fmt', 'yuv420p10le', '-fps_mode', 'passthrough', '-f', 'rawvideo', rec])
    if rec.stat().st_size != W * H * 3:
        raise RuntimeError(f'{name} crf{crf}: bad recon size')
    d10 = d / f'crf{crf}.v1080.yuv'
    view(rec, d10)
    refv = WORK / 'view' / f'{name}.1080.yuv'
    if not refv.exists():
        view(raw, refv)
    score, score_s = vmaf(d10, refv, d)
    point = dict(crf=crf, bytes=stream.stat().st_size, enc_s=enc_s, dec_s=dec_s,
                 score_s=score_s, vmaf=score, sha=sha(stream))
    book[key] = point
    save(rec_file, book)
    rec.unlink(missing_ok=True)
    d10.unlink(missing_ok=True)
    return point


def bracket(points, target):
    by = sorted(points.values(), key=lambda p: p['crf'])
    pairs = [(a, b) for a, b in zip(by, by[1:]) if a['vmaf'] >= target >= b['vmaf']]
    if not pairs:
        return None
    a, b = min(pairs, key=lambda p: p[1]['crf'] - p[0]['crf'])
    if a['vmaf'] <= b['vmaf']:
        return dict(crf_low=a['crf'], crf_high=b['crf'], bytes=a['bytes'], vmaf=(a['vmaf'], b['vmaf']),
                    exact=False)
    # log-linear interpolation of bytes in VMAF
    t = (a['vmaf'] - target) / (a['vmaf'] - b['vmaf'])
    import math
    byt = math.exp((1 - t) * math.log(a['bytes']) + t * math.log(b['bytes']))
    return dict(crf_low=a['crf'], crf_high=b['crf'], bytes=byt, vmaf=(a['vmaf'], b['vmaf']),
                exact=a['vmaf'] - b['vmaf'] <= 0.5)


def search(name, targets=TARGETS):
    d = WORK / 'points' / name
    rec_file = d / 'points.json'
    book = json.loads(rec_file.read_bytes()) if rec_file.exists() else {}
    # Seed from the probe: 4K VMAF 85..97 lives around CRF 27..48 depending on content.
    seeds = [21, 27, 33, 39, 45, 51, 57]
    todo = [c for c in seeds if str(c) not in book]
    for c in todo:
        p = encode(name, c)
        print(f'  {name} crf{c}: {p["bytes"]:8d} B vmaf={p["vmaf"]:.3f}', flush=True)
    for target in targets:
        for _ in range(6):
            book = json.loads(rec_file.read_bytes())
            b = bracket(book, target)
            if b and b['exact']:
                break
            if b and b['crf_high'] - b['crf_low'] <= 2:
                break
            if b:
                lo, hi = b['crf_low'], b['crf_high']
                cand = (lo + hi) // 2
            else:
                book_v = book.values()
                if all(p['vmaf'] >= target for p in book_v):
                    cand = min(book.values(), key=lambda p: p['crf'])['crf'] - 6
                else:
                    cand = max(book.values(), key=lambda p: p['crf'])['crf'] + 6
                cand = max(1, min(63, cand))
            if str(cand) in book:
                break
            p = encode(name, cand)
            print(f'  {name} crf{cand}: {p["bytes"]:8d} B vmaf={p["vmaf"]:.3f}', flush=True)
    return {t: bracket(json.loads(rec_file.read_bytes()), t) for t in targets}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--targets', type=float, nargs='*', default=list(TARGETS))
    args = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(MODEL, WORK / 'model.json')
    pick = args.only or names()
    data_file = OUT / 'aom-p4.json'
    data = json.loads(data_file.read_bytes()) if data_file.exists() else {}
    data.setdefault('protocol', dict(
        source=str(SRC), width=W, height=H, viewport=[VW, VH],
        native='BT.709 full-range yuv420p10le from 16-bit RGB PNG',
        codec='libaom-av1 usage=allintra cpu-used=4 still-picture=1 threads=%d row-mt=1 tiles=%s'
              % (THREADS, TILES),
        vmaf='v1.0.16 3d0h model, libvmaf 3.2.0, 1920x1080 viewport',
        ffmpeg=sha(FF), model=sha(MODEL)))
    data.setdefault('images', {})
    for name in pick:
        print(f'=== {name} ===', flush=True)
        if name in data['images'] and all(data['images'][name].get('targets', {}).get(str(t)) for t in args.targets):
            print('  cached', flush=True)
            continue
        row = data['images'].setdefault(name, {})
        row['targets'] = search(name, args.targets)
        row['points'] = json.loads((WORK / 'points' / name / 'points.json').read_bytes())
        save(data_file, data)
        print(json.dumps({k: (round(v['bytes']) if v else None) for k, v in row['targets'].items()}),
              flush=True)


if __name__ == '__main__':
    main()
