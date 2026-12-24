"""只读核对调优集历史双 95 实包。逐图记录可替换残差的位置和已付费用。"""
import csv
import json
import sys
from hashlib import sha256
from pathlib import Path
from struct import unpack_from

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT.parent / 'Lab'
R8 = LAB / 'Reports/p2-r8-1220'
RD = R8 / 'teacher21/rd23'
ARCHIVE = LAB / 'Archive/ipl-1223/IPL-causal23-1740/fusion'
OUT = ROOT / 'build/residual/ledger'
FIVE = {'H3', 'H7', 'H8', 'H9', 'H11'}


def index(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({r['id'] for r in rows})
    return {r['id']: r for r in rows}


def save(name, rows):
    path = OUT / name
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    if path.exists() and path.read_bytes() == tmp.read_bytes():
        tmp.unlink()
    else:
        tmp.replace(path)


def checked(path, size, digest):
    p = path.read_bytes()
    if len(p) != int(size) or sha256(p).hexdigest() != digest:
        raise ValueError(f'Packet mismatch: {path}')
    return p


def row(meta, path, p, size, digest):
    if size:
        tail = p[-size:]
        pos = tail.index(b'ICRJ')
        assert pos in (0, 5, 10, 11, 16)
        assert pos + 12 + unpack_from('<I', tail, pos+4)[0] == len(tail)
    return dict(**meta, file=len(p), res=size, path=str(path), packet=digest)


def route(r, packet, frame, references):
    from teacher21.tailfocus22 import side
    from teacher21.tailfocus22.replay2247 import wire

    # 回填缓存中原始 N17R 的 Z 后校验旧包和校正项，不能只凭底图 Q 值匹配。
    p = packet[8:]
    layer = 17 + unpack_from('<I', p, 13)[0] if p[:4] == b'IRN1' else 0
    mode = p[layer:layer+4].decode()
    k = 19 if mode == 'IVM3' else wire.offset(p)
    assert p[k:k+4] in (b'I4C1', b'IP8X')
    head = k + (30 if mode == 'IP8X' else 14)
    nq = unpack_from('<I', p, head)[0] >> 22
    cache = None
    if nq == 95:
        cache = R8 / 'cache95-v1' / ('2160-' + r['src'] + '.bin')
        if cache.is_file():
            with cache.open('rb') as f:
                base = f.read(unpack_from('<I', f.read(4))[0] + 120)
        else:
            from read95 import packed
            base = packed(cache)[36:]
    elif r['id'] in references:
        fourth = (RD.parent / 'fourth' / (r['id']+'.ip8x')).read_bytes()
        if fourth[30:454] == p[head:head+424]:
            base = fourth[26:26+unpack_from('<I', fourth, 22)[0]+120]
            cache = RD.parent / 'tailfocus22' / (r['id']+'-base.yuv')
            from read95 import read95
            pred = read95(cache)
            assert len(pred) == 24883200 and sha256(pred).hexdigest() == references[r['id']]['pred']
    if cache:
        z = unpack_from('<I', base, 4)[0] & 0x3fffff
        end = head + 424
        raw = p[:end] + base[428:428+z] + p[end + unpack_from('<I', packet, 4)[0]:]
        assert sha256(raw).hexdigest() == r['unpacked']
        full = raw[k:] if mode == 'IP8X' else side.expand(wire.restore(raw[k:]))
        assert full[26:26+len(base)] == base
    ref = RD / 'sweep44/refs' / (frame + '.json')
    if ref.exists():
        assert json.loads(ref.read_bytes())['sha'] == r['image']
    return dict(id=r['id'], frame=frame, nq=nq, mode=mode, irn=p[4] if layer else '',
                res=int(r['body']), cache95=str(cache) if nq == 95 else '', base=str(cache or ''),
                metrics=str(ref) if ref.exists() else '', pixels=r['image'])


def protected_size(wire, old, residual):
    # joint24/ledger.py 的首字节选择器。纯传统和仅带后处理的包没有融合残差。
    p = wire[1:]
    tag = p[:4]
    if wire[0] == 0:
        assert p == old
        return residual
    if tag in (b'IER1', b'ID5X', b'IP8X', b'ICL1', b'IHG1', b'IBR1', b'ISM1', b'MZC2'):
        return 0
    if tag == b'IR27':
        _, mode, _, net, side = unpack_from('<4sBHII', p)
        assert mode == 1 and side == 0
        return len(p) - 15 - net
    if tag in (b'IZM1', b'IZR3', b'MBL1'):
        # 这些归档的 I4C1 方案仅 IVF2 带有 IPR5 尾段。
        offset = 18 if tag == b'MBL1' else 8
        if p[offset:offset+4] == b'I4C1':
            assert wire[0] == 2 and b'IPR5' not in p
            return 0
        assert p[offset:offset+4] == b'IVF2'
        start = p.index(b'IPR5')
    else:
        while p[:4] in (b'IFC1', b'IFA1'):
            p = p[18 + unpack_from('<I', p, 14)[0]:]
        p = p[{b'IE24': 5, b'IPT1': 88, b'IGS1': 0}[p[:4]]:]
        magic, net, _, _, _, _, side = unpack_from('<4sI5B', p)
        assert magic == b'IGS1'
        start = 13 + net + side
    assert p[start:start+4] == b'IPR5' and p[start+6:start+10] == b'IPW2'
    return len(p) - start


def summarize(name, group, rows):
    def total(key):
        return sum(r[key] for r in rows)
    file, p4, res = map(total, ('file', 'p4', 'res'))
    gap = file - 44*p4//100
    above = [r for r in rows if 100*r['file'] > 44*r['p4']]
    return dict(baseline=name, group=group, images=len(rows), with_res=sum(r['res'] > 0 for r in rows),
                file=file, p4=p4, ratio=file / p4, res=res, other=file-res, gap=gap,
                above44=len(above), above44_no_res=sum(not r['res'] for r in above),
                needed_fraction=max(0, gap)/res if res else '')


def main():
    sys.path.insert(0, str(R8))
    plan = index(RD / 'plan.csv')
    references = index(RD.parent / 'tailfocus22/reference.csv')
    old = index(RD / 'causal1740/verified.csv')
    strict = index(RD / 'joint24/ledger999.csv')
    aom = index(R8 / 'wave1000/aom.csv')
    blind = index(R8 / 'wave1000/holdout.csv')
    assert len(old) == 1000 and set(old) == set(aom) and not old.keys() & blind.keys()
    assert not {r['src'] for r in old.values()} & {r['sha'] for r in blind.values()}
    assert set(strict) == {i for i, r in old.items() if r['band']+r['rank'] != 'H163'}
    tables = {'causal1000': [], 'protected999': []}
    routes = []
    for i, r in old.items():
        ref = aom[i]
        path = ARCHIVE / (i + '.pkt')
        p = checked(path, r['file'], r['packet'])
        checked(R8 / 'wave1000/reference/aom' / i / (ref['q'] + '.obu'), r['aom'], ref['packet'])
        assert r['aom'] == ref['bytes'] and min(float(r['v1']), float(r['frozen']), float(ref['v'])) >= 95
        assert sum(int(r[k]) for k in ('neural', 'side', 'header', 'body')) == len(p)
        res = 0 if p[:4] == b'IPF1' else int(r['body'])
        meta = dict(id=i, frame=r['band']+r['rank'], split=plan.get(i, {}).get('split', ''),
                    src=r['src'], p4=int(r['aom']))
        tables['causal1000'].append(row(meta, path, p, res, r['packet']))
        if res:
            routes.append(route(r, p, meta['frame'], references))
        if i in strict:
            j = strict[i]
            assert j['frame'] == meta['frame'] and j['p4'] == r['aom']
            path = RD / j['protected_path']
            wire = checked(path, j['protected'], j['protected_wire'])
            size = protected_size(wire, p, res)
            tables['protected999'].append(row(meta, path, wire, size, j['protected_wire']))
    OUT.mkdir(parents=True, exist_ok=True)
    save('routes378.csv', sorted(routes, key=lambda r: -r['res']))
    summary = []
    for name, rows in tables.items():
        rows.sort(key=lambda r: -r['res'])
        save(name+'.csv', rows)
        summary.append(summarize(name, 'all', rows))
        print(summary[-1])
        for group in ('H', 'M', 'L', 'HM'):
            summary.append(summarize(name, group, [r for r in rows if r['frame'][0] in group]))
        summary.append(summarize(name, 'five', [r for r in rows if r['frame'] in FIVE]))
        for count in (32, 100):
            summary.append(summarize(name, 'top'+str(count), rows[:count]))
    save('summary.csv', summary)


if __name__ == '__main__':
    main()
