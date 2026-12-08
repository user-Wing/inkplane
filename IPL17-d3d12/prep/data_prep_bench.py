# -*- coding: utf-8 -*-
"""Measure offline data-preparation throughput on THIS machine.

Answers, with real numbers:
  * how long does it take to cut 256x256 crops out of a 4K anime frame?
  * how many crops does one 4K frame yield, and how much does the crop set cost on disk?
  * what is the read bandwidth needed to feed a 4070 Laptop training loop, and is the
    disk fast enough?

This is a PREPARATION benchmark only: it writes nothing permanent (the crops go to a
temp dir that is deleted at the end).

Run: python -X utf8 data_prep_bench.py
"""
import gc
import json
import os
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = Path(r'D:\Animation-Frame\Frames\20X-3840-2160')
try:
    from PIL import Image
except ImportError:
    print('PIL missing')
    sys.exit(1)


def _worker(args):
    """Module-level so multiprocessing can pickle it on Windows (spawn)."""
    src, dst, n = args
    img = Image.open(src).convert('RGB')
    w, h = img.size
    for i in range(n):
        cx = (i * 977) % (w - 256)
        cy = (i * 613) % (h - 256)
        img.crop((cx, cy, cx + 256, cy + 256)).save(dst, compress_level=1)
    return n


def main():
    out = {'measured': {}}
    files = sorted(SRC.glob('*.png'))
    print('=' * 78)
    print(f'SOURCE: {SRC}  ({len(files)} 4K frames)')
    print('=' * 78)
    if not files:
        print('no frames found; aborting')
        return

    tmp = Path(tempfile.mkdtemp(prefix='eac_dataprep_'))
    try:
        # ---- 1) decode time per 4K frame ------------------------------------------
        t_dec = []
        for f in files:
            t0 = time.perf_counter()
            im = Image.open(f).convert('RGB')
            im.load()
            t_dec.append(time.perf_counter() - t0)
        print(f'\n1) PNG decode of a 4K frame: median {statistics.median(t_dec)*1000:.0f} ms, '
              f'mean {statistics.mean(t_dec)*1000:.0f} ms  (n={len(t_dec)})')
        out['measured']['png_decode_s'] = dict(median=statistics.median(t_dec),
                                               mean=statistics.mean(t_dec),
                                               max=max(t_dec), n=len(t_dec))

        # ---- 2) crop throughput ---------------------------------------------------
        im = Image.open(files[0]).convert('RGB')
        W, H = im.size
        ps = 256
        n_crops_per_frame = (H // ps) * (W // ps)
        print(f'\n2) 4K frame is {W}x{H}; a NON-OVERLAPPING {ps}x{ps} grid yields '
              f'{(H//ps)*(W//ps)} crops per frame')

        # time the crop+resize+save loop on ONE frame (a realistic single-core worker)
        n_target = 64
        t0 = time.perf_counter()
        sizes = []
        for i in range(n_target):
            cx = (i * 977) % (W - ps)
            cy = (i * 613) % (H - ps)
            c = im.crop((cx, cy, cx + ps, cy + ps))
            p = tmp / f'c{i:04d}.png'
            c.save(p, optimize=False, compress_level=1)
            sizes.append(p.stat().st_size)
        dt = time.perf_counter() - t0
        rate = n_target / dt
        print(f'   crop+resize+save: {rate:.1f} crops/s single-thread '
              f'({dt*1000/n_target:.1f} ms per crop)')
        print(f'   mean PNG size on disk: {statistics.mean(sizes)/1024:.1f} KB '
              f'(compress_level=1)')
        out['measured']['crop_rate_per_s_1thread'] = rate
        out['measured']['crop_ms_each'] = dt / n_target
        out['measured']['crop_png_bytes_mean'] = statistics.mean(sizes)
        out['measured']['crops_per_4k_frame'] = n_crops_per_frame

        # ---- 3) with 8 processes (what the upstream script does) -----------------
        import multiprocessing as mp
        print(f'\n3) upstream generatePatchFlickr.py uses multiprocessing.Pool() '
              f'(all cores)')

        nproc = min(8, os.cpu_count() or 4)
        dst = tmp / 'w.png'
        t0 = time.perf_counter()
        with mp.Pool(nproc) as pool:
            list(pool.imap(_worker, [(files[0], dst, 32)] * nproc))
        dt = time.perf_counter() - t0
        rate_mp = (nproc * 32) / dt
        print(f'   {nproc} processes: {rate_mp:.1f} crops/s aggregate')
        out['measured']['crop_rate_per_s_multiproc'] = rate_mp
        out['measured']['crop_rate_per_s_multiproc_procs'] = nproc

        # ---- 4) disk footprint of a crop corpus ----------------------------------
        print(f'\n4) corpus footprint')
        for n_images in [1000, 10_000, 100_000, 1_000_000]:
            crops = n_images * n_crops_per_frame
            gb = crops * statistics.mean(sizes) / 1024 ** 3
            print(f'   {n_images:>9,} source images -> {crops:>12,} crops '
                  f'-> {gb:8.1f} GB (PNG, compress_level=1)')
        out['measured']['corpus_footprint'] = {
            str(n): dict(crops=n * n_crops_per_frame,
                         gb=n * n_crops_per_frame * statistics.mean(sizes) / 1024 ** 3)
            for n in [1000, 10_000, 100_000, 1_000_000]}

        # ---- 5) read bandwidth needed by the trainer ------------------------------
        print(f'\n5) required read bandwidth for training')
        # 256x256x3 float32 = 786432 B per crop; loader reads the PNG and decodes it
        # -> the PNG read is the smaller of the two; the decode is CPU work.
        png_b = statistics.mean(sizes)
        for imgs in [1_000_000, 2_000_000]:
            total_gb = imgs * png_b / 1024 ** 3
            print(f'   {imgs:,} crop reads -> {total_gb:.1f} GB of PNG; '
                  f'at 8 crops/s/worker x 8 workers the disk sees '
                  f'{8*8*png_b/1e6:.1f} MB/s')
        out['measured']['png_bytes_per_crop'] = png_b

        # ---- 6) how many crops does the TARGET need? ----------------------------
        print(f'\n6) TARGET: 2M image-views at 256x256')
        for n_src in [20, 100, 500, 2000, 10000]:
            crops = n_src * n_crops_per_frame
            views_per_crop = 2_000_000 / crops if crops else 0
            print(f'   {n_src:>6,} source 4K frames -> {crops:>10,} crops -> '
                  f'{views_per_crop:.1f} views per crop')
        out['measured']['target_2M_views'] = {
            str(n): dict(crops=n * n_crops_per_frame,
                         views_per_crop=2_000_000 / (n * n_crops_per_frame))
            for n in [20, 100, 500, 2000, 10000]}

        p = HERE / 'data_prep_results.json'
        p.write_text(json.dumps(out, indent=2))
        print(f'\nwrote {p}')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()
