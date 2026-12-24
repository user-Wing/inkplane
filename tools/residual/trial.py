"""Measure real, independently decoded TRX1 packets against archived IC93 pairs."""
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import numpy as np

from bench import FRAMES, OUT, pair, quality, score, sha
from transform import MODES, planes, forward, quant, inverse, encode_plane, pack, decode


def fit(c, rms):
    # Initial scalar step, followed by the actual decoder and V1 measurement.
    c = c[::5]
    lo, hi = 16, 8192
    while hi-lo > 1:
        q = (lo+hi)//2
        if np.mean((c-quant(c, q)*(q/16))**2) <= rms*rms:
            lo = q
        else:
            hi = q
    return lo


def check(result, ref):
    fail = [k for k in ('rmse_y', 'u', 'v', 'rim', 'line', 'glint', 'dark', 'seam', 'p99')
            if result[k] > ref[k]*10**((.1 if k in ('rmse_y','u','v','rim') else .5)/20)]
    if result['cambi'] > ref['cambi']+.03:
        fail.append('cambi')
    return fail


def measure(frame, mode):
    src, base, net, d, res, ref = pair(frame)
    b = planes(base)
    x = planes(d-512)
    uv = [forward(a, 'dct8') for a in x[1:]]
    qs = [fit(c, ref[k]) for c, k in zip(uv, ('u','v'))]
    pic_uv = [(v.ravel()+inverse(quant(c, q), q, 'dct8', 1920)).clip(0,1023).tobytes()
              for v,c,q in zip(b[1:],uv,qs)]
    c = forward(x[0], mode)
    q = fit(c, ref['rmse_y'])
    trace = {}
    target = 93.
    for _ in range(8):
        if q in trace:
            break
        delta = inverse(quant(c, q), q, mode, 3840)
        pic = (b[0].ravel()+delta).clip(0, 1023).tobytes() + b''.join(pic_uv)
        v = score(frame, pic)['v1']
        trace[q] = (v, sha(pic))
        above = [k for k, (v, _) in trace.items() if v >= target]
        below = [k for k, (v, _) in trace.items() if v < target]
        if above and below:
            lo, hi = max(above), min(below)
            if hi-lo <= 1 or trace[lo][0]-trace[hi][0] < .15:
                break
            q = max(lo+1, min(hi-1, round(lo+(hi-lo)*(trace[lo][0]-target)/(trace[lo][0]-trace[hi][0]))))
        else:
            q = max(16, round(q*min(1.6, max(.64, 1+(v-target)*.15))) + (1 if above else -1))
    records = []
    for side in (below, above):
        if not side:
            continue
        q = min(side, key=lambda q: abs(trace[q][0]-target))
        ctx = 1
        parts = [encode_plane(a, k, step, guide, ctx)
                 for a,k,step,guide in zip([c,*uv], (mode,'dct8','dct8'), [q,*qs], b)]
        packet = pack(mode, ctx, [q,*qs], parts)
        # One selector byte and a 32-bit base length, followed by the same N17R bytes.
        stream = b'\x01' + len(net).to_bytes(4,'little') + net + packet
        file = OUT/f'{frame}-{mode}-{q}.bin'
        file.write_bytes(stream)
        data = file.read_bytes()
        off = 5+int.from_bytes(data[1:5], 'little')
        assert data[5:off] == net
        rec = decode(data[off:], base)
        assert sha(rec) == trace[q][1]
        metrics = quality(frame, src, rec)
        r = dict(frame=frame, mode=mode, q=q, qu=qs[0], qv=qs[1], **metrics, paid=len(data), net=len(net),
                 res=len(packet), y=len(parts[0]), uv=sum(map(len,parts[1:])), sha=sha(rec), packet=sha(data),
                 saved=ref['file']+1-len(data), fail=check(metrics, ref))
        print(frame,mode,q,len(data),round(metrics['v1'],4),r['saved'],r['fail'],flush=True)
        records.append(r)
    (OUT/f'{frame}-{mode}.json').write_text(json.dumps(dict(trace=trace, results=records), indent=2))


if __name__ == '__main__':
    jobs = [(h, m) for m in (sys.argv[1:] or MODES) for h in FRAMES]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda args: measure(*args), jobs))
