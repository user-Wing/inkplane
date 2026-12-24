"""Fit compact phase-dependent FIR corrections on coarser P2 reconstructions."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np

from bench import FRAMES, OUT, PAIR, REF, pair, quality, rows, samples, sha, uhd
from ipl_phase import train, restore
from trial import check

TARGET = OUT.parent/'condition'
TARGET.mkdir(exist_ok=True)
LOW = {r['frame']: PAIR/r['low_path'] for r in rows(PAIR/'pair/curves93.csv')}


def trial(h, q=None):
    src,base,net,_,_,ref = pair(h)
    f = LOW[h]
    directory = TARGET
    if q is not None:
        directory = TARGET/f'q{q}'
        directory.mkdir(exist_ok=True)
        source = directory/'src'
        source.write_bytes((src-base+512).clip(0,1023).tobytes())
        encoded,_ = uhd.encode(source,q,'preset2','cpu')
        source.unlink()
        assert encoded[:4] == b'IPR5'
        prefix = (PAIR/REF[h]['ipl_path']).read_bytes()[:16+len(net)]
        p = prefix[:5]+q.to_bytes(2,'little')+prefix[7:]+encoded[6:]
        dec = samples(uhd.decode(encoded[6:],cpu=True))-512
        pic = (base+dec).clip(0,1023).tobytes()
        f = directory/f'{h}-Q{q}.pkt'
        f.write_bytes(p)
        m = dict(q=q,packet=sha(p),res=len(encoded)-6,sha=sha(pic),**quality(h,src,pic))
        f.with_suffix('.json').write_text(json.dumps(m))
    p = f.read_bytes()
    m = json.loads(f.with_suffix('.json').read_bytes())
    assert p[15:15+len(net)] == net and not p[15+len(net)] and sha(p) == m['packet']
    dec = samples(uhd.decode(p[-m['res']:],cpu=True))-512
    assert sha((dec+base).clip(0,1023).tobytes()) == m['sha']
    fit = np.frombuffer(train(base,dec,src),'i1')
    best = None
    results = []
    # Jointly test partial correction and damping of the residual center tap.
    for scale, gain in ((1,0), (1,-12), (1,-24), (.75,-12), (.5,-24), (0,-12), (0,-24), (0,-36)):
        w = fit.copy()
        y = w[:136].reshape(4,-1)
        y[:] = np.rint(y*scale)
        y[:,12] = (y[:,12].astype('i')+gain).clip(-127,127)
        data = b'\x01'+w.tobytes()+p
        pic = restore(base,dec,data[1:241])
        result = quality(h,src,pic)
        r = dict(frame=h, q=m['q'], original=m['v1'], scale=scale, gain=gain, **result,
                 fail=check(result,ref), saved=ref['file']+1-len(data),
                 file=len(data), sha=sha(pic), packet=sha(data))
        results.append(r)
        print(h,scale,gain,r['original'],r['v1'],r['saved'],r['fail'],flush=True)
        if not r['fail'] and 93 <= r['v1'] <= 95 and (best is None or r['rmse_y'] < best[0]):
            best = r['rmse_y'],data,r
    (directory/(h+'-all.json')).write_text(json.dumps(results,indent=2))
    if best:
        _, data, r = best
        dst = directory/(h+'.selected')
        dst.write_bytes(data)
        wire = dst.read_bytes()
        assert wire[241:] == p
        assert sha(restore(base, samples(uhd.decode(wire[-m['res']:],cpu=True))-512, wire[1:241])) == r['sha']
        (directory/(h+'-pick.json')).write_text(json.dumps(r,indent=2))


if __name__ == '__main__':
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(trial,FRAMES))
        list(pool.map(lambda q: trial('H3',q), (37,38)))
