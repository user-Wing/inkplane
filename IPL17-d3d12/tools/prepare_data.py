"""Training-data preparation for the reduced-context distillation.

WHAT THE TRAINING NEEDS
-----------------------
From prep/STEP_BUDGET.md and prep/train_cost.py (measured on this machine):
  * the model must be trained at 256x256 -- that is a HARD floor, not a default:
    64/96/128/160/192 all fail (attn_s1 has window 4 on latent/4, attn_s2 window 8 on
    latent/2);
  * one 4K source frame yields 120 usable 256x256 crops;
  * the recommended budget is >= 2 000 4K source frames = 2 M image-views
    (240 000 crops, each seen ~8.3 times);
  * preparing 1 M crops takes ~1.12 h single-threaded; crop+save runs at 220.8/s on one
    process and 248.3/s with 8 processes;
  * a 256x256 PNG is 125.6 KB, so 240 000 crops = 30 GB if stored as PNG.

DESIGN DECISIONS THIS SCRIPT ENCODES
-------------------------------------
  * Store 1024x1024 intermediates (18 GB for 240 000 crops) rather than 256x256 PNGs
    (30 GB): the loader can then crop 256x256 on the fly, which also gives the random
    crop diversity that a fixed crop set loses.
  * Record the provenance of every crop (source file, source pixel offset, crop size) so
    a training set can be audited and de-duplicated.
  * Keep the source PNGs untouched.

The script is resumable and writes a manifest that the training loader can read.

Usage:
  python tools/prepare_data.py --scan <dir> --out work/traindata --limit 2000
  python tools/prepare_data.py --scan <dir> --out work/traindata --crop-size 1024 --workers 8
"""
import argparse, hashlib, json, os, shutil, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FF = Path(r'C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\ffmpeg.exe')
CROP = 1024          # intermediate size stored on disk
TRAIN = 256          # the size the model is actually trained at
SUFFIXES = ('.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff')


def hash8(path, size=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()[:16]


def parse_dims(stderr: str):
    """Extract (width, height) from ffmpeg's stream line.

    ffmpeg prints e.g.
      Stream #0:0[0x1](und): Video: png (Portable Network Graphics), bgra, 3840x2160 [SAR 1:1 DAR 16:9], 3784 kb/s, 29.83 fps, 29.83 tbr, 32768 tbn
    The size may also appear as `1920x1080 (SAR ...)` or with a trailing `, 30 fps`.
    """
    import re
    best = None
    for m in re.finditer(r'(\d{2,6})x(\d{2,6})', stderr):
        w, h = int(m.group(1)), int(m.group(2))
        if 16 <= w <= 65535 and 16 <= h <= 65535:
            # prefer the first match that is not an SAR/DAR ratio
            if best is None:
                best = (w, h)
    return best


def probe(path):
    """Return (w, h) of an image using ffmpeg (no full decode)."""
    p = subprocess.run([str(FF), '-hide_banner', '-i', str(path)],
                       capture_output=True)
    err = p.stderr.decode('utf-8', errors='replace')
    dims = parse_dims(err)
    if dims:
        return dims
    # fall back to ffprobe if available
    fp = Path(str(FF).replace('ffmpeg.exe', 'ffprobe.exe'))
    if fp.exists():
        q = subprocess.run([str(fp), '-v', 'error', '-select_streams', 'v:0',
                            '-show_entries', 'stream=width,height', '-of', 'csv=p=0',
                            str(path)], capture_output=True)
        out = q.stdout.decode('utf-8', errors='replace').strip().splitlines()
        if out:
            parts = out[0].split(',')
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                return int(parts[0]), int(parts[1])
    return None


def crop_worker(args):
    """Crop one source into CROP-sized tiles with a non-overlapping grid."""
    src, dst_dir, size, max_tiles, min_source = args
    src = Path(src)
    dst_dir = Path(dst_dir)
    out = []
    try:
        p = subprocess.run([str(FF), '-hide_banner', '-i', str(src)],
                           capture_output=True)
        err = p.stderr.decode('utf-8', errors='replace')
        dims = parse_dims(err)
        if not dims:
            print(f'  [crop] no dims for {src}', flush=True)
            return []
        w, h = dims
        if min_source and min(w, h) < min_source:
            # Upscale so the short side reaches min_source, then tile. A 1920x1080 frame
            # upscaled to 2048 gives 2x2 = 4 tiles of 1024 instead of 1.
            scale = min_source / min(w, h)
            tw = max(args.crop_size, int(round(w * scale)))
            th = max(args.crop_size, int(round(h * scale)))
            tmp_src = dst_dir / f'_up_{src.stem}.png'
            subprocess.run([str(FF), '-hide_banner', '-v', 'error', '-y', '-i', str(src),
                            '-vf', f'scale={tw}:{th}:flags=lanczos', '-frames:v', '1',
                            str(tmp_src)], capture_output=True, check=True)
            src_img = tmp_src
            w, h = tw, th
        elif w < size or h < size:
            # upscale the short side so at least one tile exists
            scale = size / min(w, h)
            tw, th = int(round(w * scale)), int(round(h * scale))
            if tw < size:
                tw = size
            if th < size:
                th = size
            work = dst_dir / f'_tmp_{src.stem}.png'
            subprocess.run([str(FF), '-hide_banner', '-v', 'error', '-y', '-i', str(src),
                            '-vf', f'scale={tw}:{th}:flags=lanczos', '-frames:v', '1',
                            str(work)], capture_output=True, check=True)
            src_img = work
            w, h = tw, th
        else:
            src_img = src
        nx, ny = w // size, h // size
        for iy in range(ny):
            for ix in range(nx):
                if max_tiles and len(out) >= max_tiles:
                    return out
                dst = dst_dir / f'{src.stem}_{iy:03d}_{ix:03d}.png'
                if dst.exists():
                    out.append((str(dst), str(src), ix * size, iy * size, size))
                    continue
                cmd = [str(FF), '-hide_banner', '-v', 'error', '-y', '-i', str(src_img),
                       '-vf', f'crop={size}:{size}:{ix*size}:{iy*size}',
                       '-frames:v', '1', '-pix_fmt', 'rgb24']
                tmp = dst.with_suffix('.tmp.png')
                cmd.append(str(tmp))
                r = subprocess.run(cmd, capture_output=True)
                if r.returncode == 0 and tmp.exists():
                    os.replace(tmp, dst)
                    out.append((str(dst), str(src), ix * size, iy * size, size))
                elif tmp.exists():
                    tmp.unlink(missing_ok=True)
                else:
                    print(f'  [crop] {dst.name} failed rc={r.returncode} '
                          f'{r.stderr.decode("utf-8", errors="replace")[:160]}', flush=True)
        if src_img != src and src_img.exists():
            src_img.unlink(missing_ok=True)
    except Exception as e:
        import traceback
        print(f'  [crop] {Path(src).name} raised {type(e).__name__}: {e}', flush=True)
        traceback.print_exc()
        return []
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scan', action='append', default=[],
                    help='directory to scan (repeatable)')
    ap.add_argument('--out', default=str(ROOT / 'work' / 'traindata'))
    ap.add_argument('--crop-size', type=int, default=CROP)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--limit', type=int, default=0, help='max source files (0 = all)')
    ap.add_argument('--max-tiles-per-source', type=int, default=0)
    ap.add_argument('--min-source', type=int, default=0,
                    help='upscale a source so its short side reaches this many pixels '
                         '(0 = never upscale). 1080p frames upscaled to 2048 yield 4 tiles '
                         'instead of 1, which is what makes a 70k-frame corpus sufficient.')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    out = Path(args.out)
    tiles = out / 'tiles'
    tiles.mkdir(parents=True, exist_ok=True)

    # ---- scan ----
    sources = []
    for d in args.scan:
        p = Path(d)
        if p.is_file():
            sources.append(p)
            continue
        for f in sorted(p.rglob('*')):
            if f.suffix.lower() in SUFFIXES and f.is_file():
                sources.append(f)
    if args.limit:
        sources = sources[:args.limit]
    print(f'sources: {len(sources)}')

    # ---- probe + select ----
    t0 = time.perf_counter()
    selected = []
    for i, s in enumerate(sources):
        d = probe(s)
        if d is None:
            continue
        w, h = d
        if w < TRAIN or h < TRAIN:
            continue
        selected.append((s, w, h))
        if (i + 1) % 200 == 0:
            print(f'  probed {i+1}/{len(sources)}  ({time.perf_counter()-t0:.1f}s)', flush=True)
    print(f'usable sources: {len(selected)}  '
          f'(>= {TRAIN}x{TRAIN})  [{time.perf_counter()-t0:.1f}s]')

    manifest = dict(crop_size=args.crop_size, train_size=TRAIN,
                    sources=len(selected), tiles=0, tiles_per_source=0)
    if not args.dry_run:
        # ---- crop ----
        t0 = time.perf_counter()
        jobs = [(str(s), str(tiles), args.crop_size, args.max_tiles_per_source,
                 args.min_source) for s, w, h in selected]
        records = []
        done = 0
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for res in pool.map(crop_worker, jobs, chunksize=4):
                records.extend(res)
                done += 1
                if done % 50 == 0:
                    print(f'  cropped {done}/{len(jobs)} sources, '
                          f'{len(records)} tiles  [{time.perf_counter()-t0:.1f}s]', flush=True)
        manifest['tiles'] = len(records)
        manifest['tiles_per_source'] = (len(records) / len(selected)) if selected else 0
        manifest['seconds'] = round(time.perf_counter() - t0, 1)
        print(f'cropped {len(records)} tiles from {len(selected)} sources '
              f'in {manifest["seconds"]}s '
              f'({manifest["tiles_per_source"]:.1f} tiles/source)')

        # ---- manifest ----
        with (out / 'manifest.jsonl').open('w', encoding='utf-8') as f:
            for dst, src, ox, oy, size in records:
                f.write(json.dumps(dict(tile=os.path.basename(dst), source=src,
                                        offset=[ox, oy], size=size)) + '\n')
        print(f'manifest -> {out / "manifest.jsonl"}')

    # ---- sizing estimate ----
    per_tile = 125.6 * 1024 if args.crop_size == TRAIN else 1024 * 1024 * 0.55
    for target_views in (400_000, 2_000_000):
        need_tiles = target_views
        need_sources = int(need_tiles / max(manifest['tiles_per_source'], 1e-9))
        print(f'  for {target_views:,} image-views: {need_tiles:,} tiles '
              f'from {need_sources:,} sources; '
              f'storage ~{need_tiles*per_tile/1e9:.1f} GB')
    (out / 'summary.json').write_text(json.dumps(manifest, indent=2))
    print(f'\n-> {out / "summary.json"}')


if __name__ == '__main__':
    main()
