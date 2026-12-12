"""Unify already-measured tiers into work/tiers/*.json so one report covers everything.

work/native4k/all.json holds HPCM-Large @ lambda 0.013 at native 4K (20 images).
work/tiers/base-0.013.json and frappe-18.json hold the newer tiers.
This copies the Large run into the tier layout without re-encoding anything.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TIERS = ROOT / 'work' / 'tiers'
TIERS.mkdir(parents=True, exist_ok=True)

src = ROOT / 'work' / 'native4k' / 'all.json'
if src.exists():
    d = json.loads(src.read_text())
    out = {}
    for name, r in d.items():
        if not r.get('ratio_vs_aom'):
            continue
        out[name] = dict(tier='large-0.013', image=name, family='large', lam='0.013',
                         bytes=r['bytes'], vmaf=r['vmaf'],
                         aom_at_vmaf=r['aom_at_vmaf'], ratio_vs_aom=r['ratio_vs_aom'],
                         roundtrip_s=round((r.get('encode_s') or 0) + (r.get('decode_s') or 0), 2),
                         encode_s=r.get('encode_s'), decode_s=r.get('decode_s'),
                         stages=r.get('stages'))
    dest = TIERS / 'large-0.013.json'
    dest.write_text(json.dumps(out, indent=2))
    print(f'large-0.013: {len(out)} images -> {dest}')

for f in sorted(TIERS.glob('*.json')):
    if f.stem == 'summary':
        continue
    d = json.loads(f.read_text())
    rows = [r for r in d.values() if r.get('ratio_vs_aom')]
    if not rows:
        continue
    vs = [r['vmaf'] for r in rows]
    rt = [r['roundtrip_s'] for r in rows]
    print(f'{f.stem:<16} n={len(rows):>2}  VMAF {min(vs):.2f}..{max(vs):.2f}  '
          f'roundtrip {min(rt):.0f}-{max(rt):.0f}s')
