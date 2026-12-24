"""Per-frame budget tests. Retain every measured packet, including rejected controls."""
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import time

from bench import samples, original, sha
from hundred import TOP, LEDGERS, NAMES, save, refpath, metrics, gates
from primary import P, FAR, A
from near import NEAR
from levels import coeff, layer, packet, correct
import joint


def trial(stem):
    log=stem.with_suffix('.test')
    if log.exists():
        return json.loads(log.read_bytes())
    h=stem.name
    info=json.loads(stem.with_suffix('.ready').read_bytes())
    inner=stem.with_suffix('.inner').read_bytes()
    data=stem.with_suffix('.yuv').read_bytes()
    assert sha(inner)==info['wire'] and sha(data)==info['sha']
    src=original(h)
    refs={k:json.loads(refpath(a[h]).with_suffix('.json').read_bytes()) for k,a in LEDGERS.items()}
    tag=int(info['family']=='protected')
    params,stats=joint.evaluate(src,data)
    base=joint.apply(samples(data),params)
    records=[]

    def test(name,extra=b'',w=params):
        pic=correct(base,extra).tobytes() if extra else (base.tobytes() if w else data)
        p=packet(tag,inner,w,extra)
        v=metrics(h,pic)
        dst=stem.with_suffix('.'+name+'.msr')
        dst.write_bytes(p)
        records.append(dict(name=name,paid=len(p),inner=len(inner),joint=len(w),layers=len(extra),
                            wire=sha(p),fail={k:gates(v,ref) for k,ref in refs.items()},**v))
        return v

    first=test('joint' if params else 'plain')
    head=records[0]['paid']
    room=max(a[h]['paid'] for a in LEDGERS.values())-head-1
    target=int(A[h]['paid']-.30*A[h]['res'])-head
    # Chroma rescue is capped so it cannot silently consume the full luma budget.
    chroma=b''
    need=[(j+3,first[k]/refs[NAMES[0]][k]-1) for j,k in enumerate(('u','v')) if first[k]>refs[NAMES[0]][k]*1.0115]
    budget=target if target>=600 else room
    for b,loss in need:
        chroma+=layer(coeff(src-base,b),b,round(budget*min(.18,loss*3)))
    e=src-base
    low=coeff(e,0)
    # One-pass low-band control, then a coarse layer and a separate mid-band correction.
    if budget>0:
        usable=budget-len(chroma)
        single=layer(low,0,usable)
        if single:
            test('low',chroma+single)
        coarse=layer(low,0,round(.54*usable))
        mid=layer(coeff(e,1),1,usable-len(coarse))
        steps=chroma+coarse+mid
        if coarse and mid:
            test('two',steps)
    else:
        steps=b''
    # A third pass requantizes the remaining error after the first two have been decoded.
    if room-len(steps)>100:
        y=correct(base,steps)
        refinement=layer(coeff(src-y,2),2,room-len(steps))
        if refinement:
            test('refine',steps+refinement)
    result=dict(frame=h,family=stem.parent.name,target=target,room=room,chroma=len(chroma),**stats,results=records)
    save(log,result)
    return result


def batch(modes):
    start=time.monotonic()
    with ThreadPoolExecutor(3) as pool:
        tasks=[d/h for h in TOP for d in modes if (d/(h+'.ready')).exists() and not (d/(h+'.test')).exists()]
        for i,x in enumerate(pool.map(trial,tasks)):
            print(i,x['frame'],x['family'],[(r['name'],r['paid'],round(min(r['v1'],r['frozen']),3),
                  len(r['fail'][NAMES[0]])) for r in x['results']],round(time.monotonic()-start,1))


if __name__=='__main__':
    dirs={p.name:p for p in (P,FAR,NEAR)}
    batch([dirs[k] for k in sys.argv[1:]])
