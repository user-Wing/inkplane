"""Measure how concentrated the actual missing luminance signal is at the 30% cap."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np

from bench import original, samples, N, sha
from hundred import D, TOP, refpath, table
from primary import A, FAR, P
from levels import HEAD, LAYER, POS
from transform import stream


def needed(error,k,energy):
    # Ideal orthonormal k-by-k DCT. Assume exact coefficient amplitudes, linear addition
    # and no pixel rounding. This diagnostic has no entropy or VMAF guarantee.
    i=np.arange(k)
    a=np.cos((i+.5)*np.pi/k*i[:,None])*np.sqrt(2/k)
    a[0]/=np.sqrt(2)
    x=error.reshape(2160//k,k,3840//k,k).transpose(0,2,1,3)
    z=a@x@a.T
    power=np.sort((z*z).ravel())[::-1]
    return int(np.searchsorted(power.cumsum(),energy)+1) if energy>0 else 0


def count(p):
    _,_,n,k=HEAD.unpack_from(p)
    p=p[HEAD.size+n+k:]
    nnz=cost=0
    while p:
        b,_,size=LAYER.unpack_from(p)
        end=size+LAYER.size
        if b<3:
            z=np.zeros((N//64,len(POS[b])),'<i2')
            stream(z,np.zeros(len(z),'u1'),480,1,p[LAYER.size:end])
            nnz+=np.count_nonzero(z)
            cost+=end
        p=p[end:]
    return nnz,cost


def measure(h):
    f=(FAR if (FAR/(h+'.test')).is_file() else P)/h
    raw=f.with_suffix('.yuv').read_bytes()
    assert sha(raw)==json.loads(f.with_suffix('.ready').read_bytes())['sha']
    e=original(h)[:N]-samples(raw)[:N]
    ref=json.loads(refpath(A[h]).with_suffix('.json').read_bytes())
    floor=ref['rmse_y']*10**(.1/20)
    energy=float(e.astype('d')@e)-N*floor**2
    nnz,paid=count(f.with_suffix('.two.msr').read_bytes())
    return dict(frame=h,y_bytes=paid,nonzero=nnz,dct8=needed(e,8,energy),dct16=needed(e,16,energy),
                rmse_target=floor,rmse_primary=float(np.sqrt(np.mean(e.astype('d')**2))))


if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:
        rows=list(pool.map(measure,TOP))
    table(D/'allocation.csv',rows)
    for k in ('dct8','dct16'):
        print(k,sum(x[k]>x['nonzero'] for x in rows[:100]),sum(x[k] for x in rows[:100]))
    print('coded',sum(x['nonzero'] for x in rows[:100]))
