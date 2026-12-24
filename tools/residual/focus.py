"""Prioritize local quality shortfalls without transmitting a mask, at the same per-image cap."""
from concurrent.futures import ThreadPoolExecutor
import json
import time
import cv2
import numpy as np

from bench import sha, samples, original, N
from hundred import D, TOP, LEDGERS, save, refpath, metrics, gates
from primary import P, FAR, A
from levels import correct, packet, layer, coeff, HEAD
import joint

FOCUS=D/'focus'
FOCUS.mkdir(exist_ok=True)


def weights(src,pic,ref):
    y=src[:N].reshape(2160,3840)
    def grid(a):
        return cv2.resize(a.astype('f'),(480,270),interpolation=cv2.INTER_AREA)
    def mse(x):
        return grid((y-x[:N].reshape(y.shape)).astype('f')**2)
    before=mse(ref)
    now=mse(pic)
    # Compare 24x24 neighborhoods. Isolated white points and strokes receive a separate boost.
    relative=cv2.blur((now-before)/(before+6),(3,3))
    edge=cv2.morphologyEx(y,cv2.MORPH_GRADIENT,np.ones((3,3),'u1'))
    detail=grid((edge>80)|(y-cv2.blur(y,(11,11))>72))
    rim=np.ones_like(now)
    rim[22:-22,42:-42]=0
    w=1+.45*relative.clip(-.5,1.5)+.32*detail+.25*rim
    return (w/w.max()).reshape(-1,1)


def trial(h):
    stem=FOCUS/h
    log=stem.with_suffix('.test')
    if log.exists():
        return json.loads(log.read_bytes())
    f=(FAR if (FAR/(h+'.test')).is_file() else P)/h
    baseline=json.loads(f.with_suffix('.test').read_bytes())
    two=next(x for x in baseline['results'] if x['name']=='two')
    wire=f.with_suffix('.two.msr').read_bytes()
    assert sha(wire)==two['wire']
    _,_,n,k=HEAD.unpack_from(wire)
    z=HEAD.size+k
    inner=wire[HEAD.size:z]
    params=wire[z:z+n]
    color=wire[z+n:z+n+baseline['chroma']]
    src=original(h)
    pic=joint.apply(samples(f.with_suffix('.yuv').read_bytes()),params)
    prior=samples(refpath(A[h]).with_suffix('.yuv').read_bytes())
    w=weights(src,pic,prior)
    cap=int(A[h]['paid']-.30*A[h]['res'])
    available=cap-z-n-len(color)
    low=layer(coeff(src-pic,0),0,round(.76*available),w)
    rec=correct(pic,color+low)
    extra=layer(coeff(src-rec,2),2,available-len(low),w)
    p=packet(0,inner,params,color+low+extra)
    assert len(p)<=cap
    stem.with_suffix('.roi.msr').write_bytes(p)
    v=metrics(h,correct(rec,extra).tobytes())
    fail={name:gates(v,json.loads(refpath(a[h]).with_suffix('.json').read_bytes())) for name,a in LEDGERS.items()}
    r=dict(name='roi',paid=len(p),inner=k,joint=n,layers=len(p)-z-n,wire=sha(p),fail=fail,**v)
    result=dict(frame=h,family='focus',cap=cap,low=len(low),refine=len(extra),chroma=len(color),results=[r])
    save(log,result)
    return result


if __name__=='__main__':
    start=time.monotonic()
    with ThreadPoolExecutor(3) as pool:
        for i,x in enumerate(pool.map(trial,TOP)):
            r=x['results'][0]
            print(i,x['frame'],r['paid'],r['frozen'],r['v1'],round(time.monotonic()-start,1))
