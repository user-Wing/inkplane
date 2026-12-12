"""Summarise the frozen AOM p4 baseline into the canonical table used by every comparison."""
import json, math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
d = json.loads((ROOT / 'baseline' / 'aom-p4.json').read_text())
TARGETS = ['85.0', '89.0', '93.0', '95.0', '97.0']

rows = []
for name, row in sorted(d['images'].items()):
    for t in TARGETS:
        b = row['targets'].get(t)
        if b:
            rows.append(dict(name=name, target=float(t), bytes=b['bytes'],
                             crf=(b['crf_low'], b['crf_high']), vmaf=b['vmaf']))

summary = {}
for t in TARGETS:
    sel = [r for r in rows if r['target'] == float(t)]
    summary[t] = dict(images=len(sel), total_bytes=sum(r['bytes'] for r in sel),
                      mean_bytes=sum(r['bytes'] for r in sel) / len(sel) if sel else None,
                      min_bytes=min((r['bytes'] for r in sel), default=None),
                      max_bytes=max((r['bytes'] for r in sel), default=None))

# Mean encode seconds from the sweep points, the honest per-image p4 cost.
secs = []
for name, row in d['images'].items():
    for k, p in row['points'].items():
        if p.get('enc_s'):
            secs.append(p['enc_s'])
enc = dict(n=len(secs), mean=sum(secs) / len(secs), median=sorted(secs)[len(secs) // 2],
           min=min(secs), max=max(secs))

# One canonical pass: total wall time to encode all 20 once (median CRF per image at 93).
one_pass = sum(sorted(p['enc_s'] for p in d['images'][n]['points'].values() if p.get('enc_s'))[
                   len([p for p in d['images'][n]['points'].values() if p.get('enc_s')]) // 2]
               for n in d['images'])

out = dict(protocol=d['protocol'], targets=summary, encode_seconds=enc,
           one_pass_20_images_s=one_pass, per_image=rows)
(ROOT / 'baseline' / 'aom-p4-summary.json').write_text(json.dumps(out, indent=2, ensure_ascii=False))

print('=== AOM cpu-used 4, allintra, all 16 threads, 20 x 3840x2160 ===')
print(f'{"VMAF":>6} {"images":>7} {"total B":>12} {"mean B":>10} {"min B":>10} {"max B":>10}')
for t in TARGETS:
    s = summary[t]
    print(f'{float(t):6.0f} {s["images"]:7d} {s["total_bytes"]:12,.0f} {s["mean_bytes"]:10,.0f} '
          f'{s["min_bytes"]:10,.0f} {s["max_bytes"]:10,.0f}')
print(f'\nencode: n={enc["n"]} mean={enc["mean"]:.2f}s median={enc["median"]:.2f}s '
      f'range={enc["min"]:.2f}-{enc["max"]:.2f}s')
print(f'single full pass, 20 images: {one_pass:.1f}s wall  ({one_pass/20:.2f}s/image)')
print(f'\nper-image bytes at VMAF 93:')
for n, row in sorted(d['images'].items()):
    b = row['targets'].get('93.0')
    print(f'  {n}: {b["bytes"]:9,.0f} B  crf {b["crf_low"]}-{b["crf_high"]}')
