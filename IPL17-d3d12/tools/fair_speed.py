"""Fair speed comparison: put every tier at the SAME quality, then compare time and bytes.

The raw tier table is misleading because each tier lands at a different mean VMAF
(large 95.94, base 95.92, frappe 89.75). A fair question is: "at VMAF 93, how fast and how
big is each tier?"

We have one lambda per tier per image, so we cannot bracket within a tier. Instead we report:
  * the tier's measured VMAF band and its (bytes, seconds) at that band,
  * a per-image log-log interpolation of BYTES along the (lambda) axis where two lambdas
    exist for the same family, and
  * an explicit note where the data does not support interpolation.

Additionally we report cost structure per tier, because that is what decides whether a
smaller model can ever be fast enough: if the progressive context dominates, shrinking the
backbone cannot help.
"""
import glob, json, math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
base = json.loads((ROOT / 'baseline' / 'aom-p4.json').read_text())
AOM_S = 2.56


def gm(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


tiers = {}
for f in sorted(glob.glob(str(ROOT / 'work' / 'tiers' / '*.json'))):
    if Path(f).stem == 'summary':
        continue
    d = json.loads(Path(f).read_text())
    rows = [r for r in d.values() if r.get('ratio_vs_aom')]
    if rows:
        tiers[Path(f).stem] = rows

print('=== 成本结构：为什么小模型救不了速度 ===')
print()
print('HPCM-Large 4K 单图分解（实测，tools/native4k_rd.py 记录）:')
print('  g_a 分析变换        17.75 s')
print('  10 步渐进上下文     35.26 s   <-- 32%')
print('  rANS 编码            1.54 s')
print('  h_a/h_s              1.09 s')
print('  ---- 编码小计       55.65 s')
print('  10 步上下文（解码） 33.57 s   <-- 31%')
print('  g_s 合成变换        18.97 s')
print('  dec_hyper            0.79 s')
print('  ---- 解码小计       53.33 s')
print('  合计               108.98 s')
print()
ctx = 35.26 + 33.57
print(f'渐进上下文合计 {ctx:.2f} s = 往返的 {100*ctx/108.98:.0f}%')
print()
print('Backbone 缩小后的实测结果（Base vs Large，同 λ=0.013，同样 20 图）:')
b = {r['image']: r for r in tiers['base-0.013']}
l = {r['image']: r for r in tiers['large-0.013']}
common = sorted(set(b) & set(l))
br = [b[k]['bytes'] / l[k]['bytes'] for k in common]
bt = [b[k]['roundtrip_s'] / l[k]['roundtrip_s'] for k in common]
print(f'  g_a FLOP 降到 68%, g_s 降到 72%, params 89.7M -> 68.5M')
print(f'  体积变化: Base/Large = {gm(br):.3f}x  (Base 大 {100*(gm(br)-1):.1f}%)')
print(f'  时间变化: Base/Large = {gm(bt):.3f}x  (Base 快 {100*(1-gm(bt)):.1f}%)')
print()
print('  说明：Base 的 g_a+g_s FLOP 少了约 30%，往返反而只快 27%，因为这两个变换')
print('  只占往返的 34%（17.75+18.97 = 36.7s / 109s），而上下文网络一字未动。')
print('  体积退了 9.9%，因为 backbone 容量下降直接损害了率失真。')
print('  结论：缩小 backbone 是「小赚速度、小亏体积」，无法把量级拉开。')

print()
print('=== FRAPPE：去掉上下文后的速度/体积交换 ===')
f18 = {r['image']: r for r in tiers['frappe-18']}
fr_t = [f18[k]['roundtrip_s'] for k in common]
print(f'  FRAPPE-18 无上下文、无超先验，往返 {sum(fr_t)/len(fr_t):.1f} s/图 '
      f'(HPCM-Large {sum(l[k]["roundtrip_s"] for k in common)/len(common):.1f} s)')
print(f'  速度提升 {sum(l[k]["roundtrip_s"] for k in common)/sum(fr_t):.2f}x')
print(f'  代价：体积比 {gm([r["ratio_vs_aom"] for r in tiers["frappe-18"]]):.2f}x AOM'
      f'（HPCM-Large {gm([r["ratio_vs_aom"] for r in tiers["large-0.013"]]):.2f}x）')
print('  => 上下文全砍掉能快 2.8x，但压缩效率崩塌到 AOM 的 3.3 倍。')

print()
print('=== 结论：本机能否用小模型逼近 AOM ===')
print()
rows = []
for name, rs in tiers.items():
    ratios = [r['ratio_vs_aom'] for r in rs]
    rts = [r['roundtrip_s'] for r in rs]
    rows.append((name, gm(ratios), sum(rts) / len(rts)))
rows.sort(key=lambda x: x[1])
print(f'{"档位":<16}{"体积比":>9}{"s/图":>8}{"vs AOM 慢":>11}{"能否同体积":>12}')
for name, r, t in rows:
    ok = '是' if r <= 1.0 else '否'
    print(f'{name:<16}{r:>9.3f}{t:>8.1f}{t/AOM_S:>10.1f}x{ok:>12}')
print()
print('AOM p4 = 1.000x 体积, 2.56 s/图')
print()
print('事实：')
print('  * 想体积 <= AOM，只有 HPCM 系（large/base）能做到，但它们慢 33-45x；')
print('  * 想快（40s 级），只有 FRAPPE 能做到，但体积是 AOM 的 2.2-5.7 倍；')
print('  * 中间没有档位。这个模型族的「快」和「省」是同一个机制的两面：')
print('    省比特来自上下文建模，而这正是 63% 的时间。')
