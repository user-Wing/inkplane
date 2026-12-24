"""Measure YUV packets using the decoded base cache from bench.py.

Build wavelet.dll and the shared range.dll used by trial.check first.
No arguments reproduce the five development pairs. "report" verifies existing packets.
With a .wvp path, decode the residual to signed int16 without opening source pixels.
"""
import json
from math import log, exp
import struct
import sys
from pathlib import Path

import wavelet as w
import bench
import numpy as np

HEAD = struct.Struct('<4sIII')
FILTER = struct.Struct('<BBB')


def coded(x, table, p, mode, step, shape):
    q = np.ascontiguousarray(np.trunc(x / step + .25 * np.sign(x)), dtype='<i2')
    return w.encode(q, p, mode, step, table, *shape)


def subsample(y):
    return y.reshape(1080, 2, 1920, 2).sum((1, 3), dtype='i').reshape(9, 120, 16, 120)


def predict(low, params):
    slope, offset = np.frombuffer(params, 'i1').reshape(2, 9, 1, 16, 1).astype('i')
    return ((low * slope + 64 * offset + 128) >> 8).reshape(1080, 1920)


def chroma(plane, low, target):
    # 120x120 linear fits on already decoded Y, one byte per slope and offset.
    a = low.astype('f') * .25
    b = plane.reshape(a.shape)
    def avg(x):
        return x.mean((1, 3), keepdims=True)
    ma, mb = avg(a), avg(b)
    slope = avg((a-ma)*(b-mb)) / (avg((a-ma)**2) + 1)
    params = np.rint([slope*64, (mb - slope*ma)*4]).clip(-128,127).astype('i1').tobytes()
    diff = np.pad(plane - predict(low, params), ((0, 8), (0, 0)), mode='symmetric').astype('f')
    x, table = w.transform(diff, 1)
    step = w.quantize(x, target)
    return params + coded(x, table, 1, 4, step, diff.shape)


def unpack(data):
    magic, net, ny, nu = HEAD.unpack_from(data)
    if magic not in (b'WVP1', b'WVP2'):
        raise ValueError('wrong packet type')
    pos = HEAD.size + net
    base = data[HEAD.size:pos]
    y = w.decode(data[pos:pos+ny])[1]
    low = subsample(y)
    pos += ny
    planes = [y.ravel()]
    end = len(data) - (FILTER.size if magic == b'WVP2' else 0)
    for packet in (data[pos:pos+nu], data[pos+nu:end]):
        pred = predict(low, packet[:288])
        residual = w.decode(packet[288:], 1088, 1920)[1][:1080]
        planes.append((pred + residual).ravel())
    rec = np.concatenate(planes)
    if magic == b'WVP2':
        strength, top, bottom = FILTER.unpack_from(data, end)
        rec = np.rint(rec.astype('f') * (strength / 100))
        rec[:top*w.W] = 0
        rec[(w.H-bottom)*w.W:bench.N] = 0
    return base, rec.clip(-512,511).astype('<i2')


def measure(frame, factors, strength):
    src, net, base, d, _, m = bench.pair(frame)
    p, mode = (4, 5) if frame in ('H3', 'H7') else (1, 4)
    y = (d[:bench.N] - 512).reshape(2160, 3840).astype('f')
    u, v = (d[bench.N:] - 512).reshape(2,1080,1920).astype('f')
    x, table = w.transform(y, p)
    anchor = w.quantize(x, m['rmse_y'])
    black = (src[:bench.N].reshape(w.H,w.W).max(axis=1) < 20)
    top, bottom = [min(255, int(np.argmax(~mask))) for mask in (black,black[::-1])]
    for factor in factors:
        step = np.float32(anchor * factor)
        by = coded(x, table, p, mode, step, y.shape)
        low = subsample(w.decode(by)[1])
        bu = chroma(u, low, m['u'])
        bv = chroma(v, low, m['v'])
        suffix = f'-s{strength}' if strength else ''
        f = w.OUT / f'{frame}-p{p}-{factor:g}{suffix}-z.wvp'
        magic = b'WVP2' if strength else b'WVP1'
        filt = FILTER.pack(strength,top,bottom) if strength else b''
        size = f.write_bytes(HEAD.pack(magic,len(base),len(by),len(bu)) + base + by + bu + bv + filt)
        b, rec = unpack(f.read_bytes())
        assert b == base
        pic = (net+rec).clip(0,1023).astype('<i2').tobytes()
        row = dict(frame=frame, phase=p, mode=mode, step=float(step), factor=factor, strength=strength,
                   y_bytes=len(by), u_bytes=len(bu), v_bytes=len(bv), net=len(base),
                   paid=size+1, packet=bench.sha(f.read_bytes()), sha=bench.sha(pic),
                   **bench.quality(frame, src, pic))
        f.with_suffix('.json').write_text(json.dumps(row))
        print(frame, factor, len(by), len(bu), len(bv), size+1,
              row['v1'], row['cambi'], row['rmse_y'], row['u'], row['v'], flush=True)


# Development sweeps only. The H11 reconstruction strength was retuned from 80 to 83
# after the initial 93 interpolation failed the outer-rim check.
PLAN = {'H3': (91, .85, .88), 'H7': (80, .90, .93), 'H8': (68, 1.02, 1.03, 1.04),
        'H9': (86, 1.015, 1.025), 'H11': (83, 1.03, 1.105, 1.115)}


def report():
    from trial import check
    refs = {x['frame']:x for x in bench.rows(bench.PAIR / 'pair/curves93.csv')}
    rows = []
    for frame, (strength, *factors) in PLAN.items():
        _, y, base, _, _, ref = bench.pair(frame)
        records = []
        for factor in factors:
            f = next(w.OUT.glob(f'{frame}-p*-{factor:g}-s{strength}-z.wvp'))
            r = json.loads(f.with_suffix('.json').read_bytes())
            data = f.read_bytes()
            assert len(data)+1 == r['paid'] and bench.sha(data) == r['packet']
            base_new, rec = unpack(data)
            assert base == base_new
            pic = (y+rec).clip(0,1023).astype('<i2').tobytes()
            assert bench.sha(pic) == r['sha']
            r['fail'] = check(r, ref)
            records.append(r)
        lo = max((r for r in records if 91 <= r['v1'] < 93), key=lambda r:r['v1'])
        hi = min((r for r in records if 93 <= r['v1'] <= 95), key=lambda r:r['v1'])
        assert lo['paid'] < hi['paid']
        t = (93-lo['v1'])/(hi['v1']-lo['v1'])
        def interp(k):
            return exp((1-t)*log(lo[k]) + t*log(hi[k]))
        metrics = {k:interp(k) for k in ('rmse_y','u','v','rim','line','glint','dark','seam','p99')}
        metrics['cambi'] = (1-t)*lo['cambi'] + t*hi['cambi']
        anchor = refs[frame]
        expected = {k:float(anchor[k]) for k in ('line','glint','dark','seam','p99','cambi')}
        for k in ('y','u','v','rim'):
            expected['rmse_y' if k=='y' else k] = 1023*10**(-float(anchor['psnr_'+k])/20)
        valid = [r for r in records if 93 <= r['v1'] <= 95 and not r['fail']]
        best = min(valid, key=lambda r:r['paid'], default=None)
        row = dict(frame=frame, ref93=float(anchor['paid']), paid93=interp('paid'),
                   fail93=check(metrics,expected), baseline=ref['file']+1, best=best, points=records)
        rows.append(row)
        print(frame, row['paid93'], row['ref93'], row['fail93'], row['baseline'],
              best['paid'] if best else '-', flush=True)
    (w.OUT/'summary.json').write_text(json.dumps(rows, indent=2))


if __name__ == '__main__':
    if len(sys.argv) == 1:
        for frame, (strength, *factors) in PLAN.items():
            measure(frame, factors, strength)
        report()
    elif sys.argv[1] == 'report':
        report()
    elif sys.argv[1].endswith('.wvp'):
        path = Path(sys.argv[1])
        unpack(path.read_bytes())[1].tofile(path.with_suffix('.i16'))
    else:
        for frame in sys.argv[1].split(','):
            measure(frame, [float(n) for n in sys.argv[3:]], int(sys.argv[2]))
