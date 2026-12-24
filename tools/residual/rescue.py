"""Near-threshold repair. Compare simple routing, joint prediction and targeted sparse top-ups."""
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import time

from bench import samples, original, sha
from hundred import B, D, TOP, LEDGERS, NAMES, save, refpath, metrics, gates
from primary import A
from near import NEAR
from levels import coeff, layer, packet, correct
from models import OUT
import joint

BRIDGE=D/'bridge'
BRIDGE.mkdir(exist_ok=True)
STRICT=LEDGERS[NAMES[1]]


def model(r):
    f=OUT/r['wire']
    return f.with_suffix('.pkt') if f.with_suffix('.pkt').is_file() else B/r['packet']


def repair(stem):
    log=stem.with_suffix('.test')
    if log.exists():
        return json.loads(log.read_bytes())
    h=stem.name
    refs={k:json.loads(refpath(a[h]).with_suffix('.json').read_bytes()) for k,a in LEDGERS.items()}
    bridge=stem.parent==BRIDGE
    if bridge:
        inner=model(STRICT[h]).read_bytes()
        data=refpath(STRICT[h]).with_suffix('.yuv').read_bytes()
        assert sha(data)==STRICT[h]['sha']
    else:
        info=json.loads(stem.with_suffix('.ready').read_bytes())
        inner=stem.with_suffix('.inner').read_bytes()
        data=stem.with_suffix('.yuv').read_bytes()
        assert sha(inner)==info['wire'] and sha(data)==info['sha']
    src=original(h)
    params,stats=joint.evaluate(src,data)
    base=joint.apply(samples(data),params)
    records=[]

    def test(name,payload):
        image=correct(base,payload).tobytes()
        p=packet(1,inner,params,payload)
        v=metrics(h,image)
        stem.with_suffix('.'+name+'.msr').write_bytes(p)
        records.append(dict(name=name,paid=len(p),inner=len(inner),joint=len(params),layers=len(payload),
                            wire=sha(p),fail={k:gates(v,ref) for k,ref in refs.items()},**v))
        return v

    v=test('joint' if params else 'plain',b'')
    room=A[h]['paid']-records[0]['paid']-1
    tight=0 if bridge else min(a[h]['paid'] for a in LEDGERS.values())-records[0]['paid']-1
    budget=tight if tight>250 else room
    target=refs[NAMES[1] if tight>250 else NAMES[0]]
    chroma=b''
    bad=gates(v,target)
    if bad and budget>=160:
        # Spend only on failing channels, starting at a small fraction of the remaining room.
        e=src-base
        need=[(j+3,k) for j,k in enumerate(('u','v')) if k in bad]
        yfail=set(bad)-{'u','v'}
        if need:
            share=budget*(.30 if yfail else .94)/len(need)
            for band,k in need:
                z=coeff(e,band)
                part=layer(z,band,round(share))
                chroma+=part
            if chroma:
                test('color',chroma)
        if yfail:
            low=coeff(e,0)
            free=budget-len(chroma)
            for n,ratio in enumerate((.22,.52,.98)):
                data1=layer(low,0,int(free*ratio))
                if not data1:
                    continue
                test('low'+str(n),chroma+data1)
                if not records[-1]['fail'][NAMES[int(tight>250)]]:
                    break
            coarse=layer(low,0,int(free*.56))
            mid=layer(coeff(e,1),1,free-len(coarse))
            if coarse and mid:
                test('two',chroma+coarse+mid)
            if room>budget+500:
                more=layer(low,0,int(.90*(room-len(chroma))))
                test('wide',chroma+more)
    result=dict(frame=h,family=stem.parent.name,room=room,tight=tight,chroma=len(chroma),**stats,results=records)
    save(log,result)
    return result


if __name__=='__main__':
    cases=([BRIDGE/h for h in TOP if STRICT[h]['paid']<A[h]['paid']] if sys.argv[1]=='bridge'
           else [NEAR/h for h in TOP if (NEAR/(h+'.ready')).exists()])
    start=time.monotonic()
    with ThreadPoolExecutor(3) as pool:
        for i,x in enumerate(pool.map(repair,cases)):
            print(i,x['frame'],x['family'],[(r['name'],r['paid'],round(min(r['v1'],r['frozen']),3),
                  len(r['fail'][NAMES[0]])) for r in x['results']],round(time.monotonic()-start,1))
