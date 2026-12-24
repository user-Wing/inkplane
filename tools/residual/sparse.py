"""H3 dual-95 sparse enhancement of verified lower-rate IGS1 packets."""
from concurrent.futures import ThreadPoolExecutor
import json
from struct import Struct
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np

from bench import N, OUT, samples, sha, rows, quality, original
from dual import inputs, frozen, DEST, PROOF
import entropy_bulk as entropy
from trial import check
from transform import forward, inverse, stream, quant

HEAD = Struct('<4sHI')
MODE = 'dct8'
POS = np.flatnonzero(np.sum(np.indices((8,8))**2,axis=0).ravel() <= 5)
UNGUIDED = np.zeros(N//64,'u1')


def cached(inner):
    digest = sha(inner)
    stem = next(s for s,r in PROOF.items() if r['packet'] == digest)
    return inputs(stem)[1]


def decode(data, work, decoder=cached, unpack=entropy.restore):
    tag,q,size = HEAD.unpack_from(data)
    if tag != b'SPR1':
        raise ValueError("Invalid enhancement")
    end = HEAD.size + size
    inner = unpack(work, data[end:])
    pic = decoder(inner)
    z = np.zeros((N//64,len(POS)), '<i2')
    stream(z,UNGUIDED,480,1,data[HEAD.size:end])
    full = np.zeros((N//64,64), '<i2')
    full[:,POS] = z
    out = samples(pic).copy()
    out[:N] = (out[:N]+inverse(full,q,MODE,3840)).clip(0,1023)
    return out.tobytes()


def measure(stem):
    p,pic,m = inputs(stem)
    src = original('H3')
    coeff = forward((src-samples(pic))[:N].reshape(2160,3840),MODE)[:,POS]
    results = []
    with TemporaryDirectory(dir=DEST) as tmp:
        work = Path(tmp)
        off = len(p)-m['res']+6
        assert p[off-6:off-2]==b'IPR5'
        (work/'old').write_bytes(p[off:])
        entropy.transcode(work,2,'old','new')
        coded = (work/'new').read_bytes()
        inner = coded[:1]+p[:off]+coded[1:]
        assert entropy.restore(work,inner)==p
        for count in (3200,4200,5200,8000,11000,14000,16500):
            q = round(np.partition(abs(coeff).ravel(),-count)[-count]*16/.65)
            z = quant(coeff,q)
            payload = stream(z,UNGUIDED,480,1)
            data = HEAD.pack(b'SPR1',round(.78*q),len(payload))+payload+inner
            if len(data) >= limit:
                break
            out = decode(data, work)
            v = frozen(out)
            result = quality('H3',src,out)
            fail = check(result, ref)
            if v < 95 or result['v1'] < max(95,ref['v1']-.25):
                fail.append('score')
            r = dict(stem=stem, nonzero=int(np.count_nonzero(z)), frozen=v, **result, fail=fail,
                     paid=len(data), extra=HEAD.size+len(payload), saved=limit-len(data), sha=sha(out), packet=sha(data))
            print(stem,count,v,result['v1'],fail,len(data),r['saved'],flush=True)
            results.append(r)
            if not fail:
                dst=DEST/(stem+'.spr')
                dst.write_bytes(data)
                assert decode(dst.read_bytes(),work) == out
                break
    (DEST/(stem+'-sparse.json')).write_text(json.dumps(results,indent=2))


if __name__ == '__main__':
    _,pic,ref = inputs('H3-fit20im1-Q26')
    ref['rim'] = quality('H3',original('H3'),pic)['rim']
    assert frozen(pic)==ref['frozen']
    limit = int(next(r['routed'] for r in rows(OUT.parent/'entropy/protected999-2/results.csv') if r['frame']=='H3'))
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(measure,['H3-fit20im1-Q27','H3-fit22im1-Q27','H3-fit24im1-Q26']))
