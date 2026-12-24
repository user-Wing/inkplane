"""Fit compact phase-dependent FIR corrections on coarser P2 reconstructions."""
from concurrent.futures import ThreadPoolExecutor
import json
import cv2
import numpy as np

from bench import FRAMES, OUT, PAIR, REF, pair, quality, rows, samples, sha, uhd
from transform import planes
from trial import check

TARGET = OUT.parent/'condition'
TARGET.mkdir(exist_ok=True)
LOW = {r['frame']: PAIR/r['low_path'] for r in rows(PAIR/'pair/curves93.csv')}


def features(base, dec):
    y,u,v = planes(dec)
    small = ((y.reshape(1080,2,1920,2).sum((1,3), dtype='i')+2)//4).astype('<i2')
    for i, (a,b) in enumerate(zip((y,u,v), planes(base))):
        # Already decoded residual and high-pass base. Chroma also sees the other color and luma.
        f = [(a,5), (b-cv2.blur(b,(5,5)),3)]
        if i:
            f += [(small,3), (v if i == 1 else u,3)]
        yield f


def train(base, dec, src):
    rng = np.random.default_rng(42)
    stream = []
    for i,(fields,e) in enumerate(zip(features(base, dec), planes(src-base-dec))):
        for phase in range(4 if not i else 1):
            stride = 2 if not i else 1
            j = rng.integers(0, e.shape[0]//stride, 60000)*stride + phase//2
            k = rng.integers(0, e.shape[1]//stride, 60000)*stride + phase%2
            cols = []
            for a,w in fields:
                padded = np.pad(a, w//2, mode='reflect')
                cols.extend(padded[j+dy,k+dx] for dy in range(w) for dx in range(w))
            x = np.array(cols,dtype='d')
            weights = np.linalg.solve(x@x.T+np.eye(len(x))*30000, x@e[j,k])
            stream.append(np.rint(weights*256).clip(-127,127).astype('i1').tobytes())
    return b''.join(stream)


def restore(base, dec, stream):
    out = (base+dec).copy()
    pos = 0
    for i, (fields, dst) in enumerate(zip(features(base,dec), planes(out))):
        for phase in range(4 if not i else 1):
            view = dst[phase//2::2,phase%2::2] if not i else dst
            acc = np.zeros(view.shape,'i')
            for a,w in fields:
                kernel = np.frombuffer(stream, 'i1', w*w, pos).reshape(w,w).astype('f')
                pos += w*w
                pred = cv2.filter2D(a,cv2.CV_32F,kernel)
                if not i:
                    pred = pred[phase//2::2,phase%2::2]
                acc += np.rint(pred).astype('i')
            view += ((acc+128)//256).astype('<i2')
    assert len(stream) == pos
    return out.clip(0,1023).tobytes()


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
