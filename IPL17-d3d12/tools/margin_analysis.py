"""How much would the two >0.7x images need to shrink, and what does that imply?"""
import json, math
from pathlib import Path

R = Path(__file__).resolve().parent.parent
n4k = json.loads((R / 'work' / 'native4k' / 'all.json').read_text())
base = json.loads((R / 'baseline' / 'aom-p4.json').read_text())

rows = []
for name, r in n4k.items():
    if not r.get('ratio_vs_aom'):
        continue
    pts = {int(k): v for k, v in base['images'][name]['points'].items()}
    vs = sorted(pts.values(), key=lambda p: p['vmaf'])
    for a, b in zip(vs, vs[1:]):
        if a['vmaf'] <= r['vmaf'] <= b['vmaf']:
            t = (r['vmaf'] - a['vmaf']) / (b['vmaf'] - a['vmaf'])
            ab = math.exp((1 - t) * math.log(a['bytes']) + t * math.log(b['bytes']))
            rows.append(dict(name=name, neural=r['bytes'], aom=ab, ratio=r['ratio_vs_aom'],
                             needed=0.70 * ab))
            break

rows.sort(key=lambda r: r['ratio'])
print(f'{"图":<20}{"神经 B":>9}{"AOM B":>9}{"比值":>7}{"达标需 ≤B":>10}{"需再省":>8}')
for r in rows:
    need = max(0.0, 1 - r['needed'] / r['neural'])
    flag = '  <-- 超标' if r['ratio'] > 0.70 else ''
    print(f'{r["name"][:18]:<20}{r["neural"]:>9,}{r["aom"]:>9,.0f}{r["ratio"]:>7.3f}'
          f'{r["needed"]:>10,.0f}{100*need:>7.1f}%{flag}')

over = [r for r in rows if r['ratio'] > 0.70]
print()
print(f'共 {len(rows)} 图，超 0.70 的 {len(over)} 张。')
if over:
    print('超标图需要再省的比特比例：' + ', '.join(
        f'{r["name"][:8]} {100*(1-r["needed"]/r["neural"]):.0f}%' for r in over))
print()
gm = math.exp(sum(math.log(r['ratio']) for r in rows) / len(rows))
print(f'几何平均 = {gm:.4f}')
print(f'若把 2 张超标图压到 0.70，几何平均变为 '
      f'{math.exp(sum(math.log(min(r["ratio"],0.70)) for r in rows)/len(rows)):.4f}')
