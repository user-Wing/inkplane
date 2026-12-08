"""Tier ladder report: speed vs volume vs quality-band, native 4K.

Answers the question "how close can a smaller model get to AOM on THIS machine, per tier".

Bands, as requested:
    band A :  85 <= VMAF <= 93
    band B :  93 <  VMAF <= 97

For every (tier, image) we have one measured (vmaf, bytes, roundtrip_s). Because each tier
was run at a single lambda on each image, a tier does not necessarily land inside a band.
The report therefore:
  * classifies each measured point into a band when it falls in one,
  * interpolates AOM p4 to the measured VMAF for the ratio,
  * aggregates per tier: geometric-mean ratio, mean roundtrip seconds, and
    speedup/slowdown against AOM p4.

Usage: python tools/tier_report.py
"""
import glob, json, math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
base = json.loads((ROOT / 'baseline' / 'aom-p4.json').read_text())
AOM_S = 2.56  # measured mean encode seconds from baseline/aom-p4-summary.json


def gm(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def band_of(v):
    if 85.0 <= v <= 93.0:
        return 'A(85-93)'
    if 93.0 < v <= 97.0:
        return 'B(93-97)'
    return None


tiers = {}
for f in sorted(glob.glob(str(ROOT / 'work' / 'tiers' / '*.json'))):
    name = Path(f).stem
    if name == 'summary':
        continue
    d = json.loads(Path(f).read_text())
    rows = [r for r in d.values() if r.get('ratio_vs_aom')]
    if rows:
        tiers[name] = rows

print('=== 档位总表（原生 4K，20 图）===')
print(f'{"档位":<16}{"图数":>5}{"几何均值ratio":>14}{"中位":>7}{"最好":>7}{"最差":>7}'
      f'{"均值秒/图":>11}{"vs AOM":>9}{"VMAF均值":>10}')
summary = {}
for name, rows in sorted(tiers.items(), key=lambda kv: gm([r['ratio_vs_aom'] for r in kv[1]])):
    ratios = sorted(r['ratio_vs_aom'] for r in rows)
    rts = [r['roundtrip_s'] for r in rows]
    vs = [r['vmaf'] for r in rows]
    mean_rt = sum(rts) / len(rts)
    summary[name] = dict(n=len(rows), gm_ratio=gm(ratios), median=ratios[len(ratios) // 2],
                         best=min(ratios), worst=max(ratios), mean_roundtrip_s=mean_rt,
                         slowdown_vs_aom=mean_rt / AOM_S, mean_vmaf=sum(vs) / len(vs))
    s = summary[name]
    print(f'{name:<16}{s["n"]:>5}{s["gm_ratio"]:>14.3f}{s["median"]:>7.3f}{s["best"]:>7.3f}'
          f'{s["worst"]:>7.3f}{s["mean_roundtrip_s"]:>11.1f}{s["slowdown_vs_aom"]:>8.1f}x'
          f'{s["mean_vmaf"]:>10.2f}')

print()
print('=== 按质量区间拆分 ===')
for band in ('A(85-93)', 'B(93-97)'):
    print(f'\n--- {band} ---')
    found = False
    for name, rows in sorted(tiers.items()):
        sel = [r for r in rows if band_of(r['vmaf']) == band]
        if not sel:
            continue
        found = True
        ratios = [r['ratio_vs_aom'] for r in sel]
        print(f'  {name:<16} n={len(sel):>2}  ratio geom={gm(ratios):.3f} '
              f'range={min(ratios):.3f}..{max(ratios):.3f}  '
              f'轮次均={sum(r["roundtrip_s"] for r in sel)/len(sel):.1f}s')
    if not found:
        print('  （该区间无落点，需要为该档调 λ 才能落进来）')

print()
print('=== 与 AOM p4 的差距（几何均值 ratio 与速度）===')
print(f'AOM p4 基准: 1.000x 体积, {AOM_S:.2f} s/图')
for name, s in sorted(summary.items(), key=lambda kv: kv[1]['gm_ratio']):
    print(f'  {name:<16} 体积 {s["gm_ratio"]:.3f}x  速度 {s["slowdown_vs_aom"]:.1f}x 慢  '
          f'(VMAF 均值 {s["mean_vmaf"]:.1f})')

(ROOT / 'work' / 'tiers' / 'summary.json').write_text(json.dumps(summary, indent=2))
print('\n-> work/tiers/summary.json')
