"""Summarise the native-4K and half-resolution runs side by side.

The distinction matters: half-resolution encodes 1920x1080 and upsamples the decode,
which changes the delivered resolution. Native-4K keeps 3840x2160 end to end.
"""
import json, math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
n4k = json.loads((ROOT / 'work' / 'native4k' / 'all.json').read_text())
half = json.loads((ROOT / 'work' / 'neural-rd' / 'all.json').read_text())
base = json.loads((ROOT / 'baseline' / 'aom-p4.json').read_text())


def gm(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


print('=== 原生 4K 编码（分辨率完全保持，无任何重采样） ===')
rows = []
for name, r in sorted(n4k.items()):
    if r.get('ratio_vs_aom'):
        rows.append(r)
ratios = [r['ratio_vs_aom'] for r in rows]
vmafs = [r['vmaf'] for r in rows]
print(f'n = {len(rows)}/20')
print(f'几何平均 ratio vs AOM = {gm(ratios):.4f}')
print(f'中位数               = {sorted(ratios)[len(ratios)//2]:.4f}')
print(f'范围                 = {min(ratios):.3f} .. {max(ratios):.3f}')
print(f'VMAF 范围            = {min(vmafs):.2f} .. {max(vmafs):.2f}  (均值 {sum(vmafs)/len(vmafs):.2f})')
print(f'max ratio 超 0.70 的 = {sum(1 for x in ratios if x > 0.70)}/{len(ratios)}')
print(f'max ratio 超 0.65 的 = {sum(1 for x in ratios if x > 0.65)}/{len(ratios)}')
print()
print(f'{"图":<20}{"神经 B":>9}{"VMAF":>8}{"AOM 等质 B":>11}{"比值":>8}{"编码s":>7}{"解码s":>7}')
for name, r in sorted(n4k.items(), key=lambda kv: kv[1].get('ratio_vs_aom') or 9):
    if not r.get('ratio_vs_aom'):
        continue
    print(f'{name[:18]:<20}{r["bytes"]:>9,}{r["vmaf"]:>8.2f}{r["aom_at_vmaf"]:>11,.0f}'
          f'{r["ratio_vs_aom"]:>8.3f}{r["encode_s"]:>7.1f}{r["decode_s"]:>7.1f}')

print()
print('=== 半分辨率编码 + 解码上采样（上一轮报的 0.509x，分辨率被改变） ===')
hrows = [v['q6-s8'] for v in half.values() if 'q6-s8' in v]
hr = [r['ratio_vs_aom'] for r in hrows if r.get('ratio_vs_aom')]
print(f'n = {len(hr)}/20  几何平均 = {gm(hr):.4f}  范围 = {min(hr):.3f}..{max(hr):.3f}')
print('  ⚠ 这条路径编码的是 1920x1080，解码后 Lanczos 上采样回 4K；')
print('    交付分辨率名义是 4K，但高频细节是插值出来的，不是模型重建的。')

print()
print('=== 两条路径的体积差（同为 VMAF 视口评分） ===')
common = [n for n in n4k if n in half and n4k[n].get('ratio_vs_aom')
          and half[n].get('q6-s8', {}).get('ratio_vs_aom')]
if common:
    n_rat = [n4k[n]['bytes'] for n in common]
    h_rat = [half[n]['q6-s8']['bytes'] for n in common]
    print(f'原生 4K 合计字节 : {sum(n_rat):>10,} B')
    print(f'半分辨率合计字节 : {sum(h_rat):>10,} B')
    print(f'原生 4K / 半分辨率 = {sum(n_rat)/sum(h_rat):.2f}x  (原生 4K 多花 {100*(sum(n_rat)/sum(h_rat)-1):.0f}% 比特)')
    print()
    print('这 +X% 就是"真正保留 4K 分辨率"的代价，换来的是模型真实重建高频细节。')

print()
print('=== 速度（CPU, 8 torch 线程） ===')
enc = [r['encode_s'] for r in rows]
dec = [r['decode_s'] for r in rows]
print(f'原生 4K 编码 : 均值 {sum(enc)/len(enc):.1f}s/图  (范围 {min(enc):.0f}–{max(enc):.0f})')
print(f'原生 4K 解码 : 均值 {sum(dec)/len(dec):.1f}s/图  (范围 {min(dec):.0f}–{max(dec):.0f})')
aom = 2.56
if (ROOT / 'baseline' / 'aom-p4-summary.json').exists():
    summ = json.loads((ROOT / 'baseline' / 'aom-p4-summary.json').read_text())
    aom = summ['encode_seconds']['mean']
print(f'AOM p4 编码  : {aom:.2f}s/图')
print(f'→ 原生 4K 神经编码是 AOM 的 {sum(enc)/len(enc)/aom:.1f}x 慢（编码端）')
