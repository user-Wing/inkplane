"""Characterise the two problem images: halftone patterns vs smooth art.

81f1d63d exceeds the 0.7x target by 0.156 (needs 18% fewer bytes); it is visually dominated
by a fine regular halftone dot pattern. This measures high-frequency energy to test whether
that is really the cause, so the finding is evidence-based rather than an eyeball guess.
"""
import json, math, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FF = Path(r'C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\ffmpeg.exe')
SRC = Path(r'D:\Animation-Frame\Frames\20X-3840-2160')
W, H = 3840, 2160
TAGS = ['-color_range', 'pc', '-colorspace', 'bt709', '-color_primaries', 'bt709',
        '-color_trc', 'bt709', '-chroma_sample_location', 'center']
CONV = ('scale=out_color_matrix=bt709:out_range=full:flags=bicubic+accurate_rnd+full_chroma_int:'
        'out_h_chr_pos=128:out_v_chr_pos=128,format=yuv420p10le')

import numpy as np

n4k = json.loads((ROOT / 'work' / 'native4k' / 'all.json').read_text())


def luma(name):
    raw = subprocess.run([str(FF), '-nostdin', '-hide_banner', '-v', 'error', '-y',
                          '-i', str(SRC / f'{name}.png'), '-vf', CONV, '-frames:v', '1',
                          '-pix_fmt', 'yuv420p10le', '-f', 'rawvideo', 'pipe:1'],
                         capture_output=True, check=True).stdout
    y = np.frombuffer(raw, '<u2', W * H).reshape(H, W).astype(np.float32)
    return y


def hf_stats(y):
    """High-frequency energy: mean |Laplacian| and the fraction of pixels on a fine grid."""
    # 3x3 Laplacian via slicing
    lap = (4 * y[1:-1, 1:-1] - y[:-2, 1:-1] - y[2:, 1:-1]
           - y[1:-1, :-2] - y[1:-1, 2:])
    hf = float(np.mean(np.abs(lap)))
    # Blockiness at 8px and 16px grids: energy of the periodic component.
    def grid_energy(step):
        diff = y[:, step:] - y[:, :-step]
        return float(np.mean(np.abs(diff)))
    return dict(hf_laplacian=hf, d8=grid_energy(8), d16=grid_energy(16),
                std=float(np.std(y)))


rows = []
for name, r in n4k.items():
    if not r.get('ratio_vs_aom'):
        continue
    s = hf_stats(luma(name))
    rows.append(dict(name=name, ratio=r['ratio_vs_aom'], bytes=r['bytes'],
                     vmaf=r['vmaf'], **s))
    print(f'{name[:10]} ratio={r["ratio_vs_aom"]:.3f} hf={s["hf_laplacian"]:7.2f} '
          f'd8={s["d8"]:6.2f} d16={s["d16"]:6.2f} std={s["std"]:6.2f}', flush=True)

rows.sort(key=lambda r: -r['ratio'])
print()
print('=== 按 ratio 降序（最差在前） ===')
print(f'{"图":<12}{"ratio":>7}{"hf_lap":>9}{"d8":>7}{"d16":>7}{"std":>7}')
for r in rows:
    print(f'{r["name"][:10]:<12}{r["ratio"]:>7.3f}{r["hf_laplacian"]:>9.2f}'
          f'{r["d8"]:>7.2f}{r["d16"]:>7.2f}{r["std"]:>7.2f}')

# Correlation between high-frequency energy and the size ratio.
ratios = np.array([r['ratio'] for r in rows])
for key in ('hf_laplacian', 'd8', 'd16', 'std'):
    v = np.array([r[key] for r in rows])
    c = float(np.corrcoef(v, ratios)[0, 1])
    print(f'corr({key}, ratio) = {c:+.3f}')

(ROOT / 'work' / 'hf-analysis.json').write_text(json.dumps(rows, indent=2))
