"""Search correction byte budgets on already accepted near-threshold packets."""
from concurrent.futures import ThreadPoolExecutor
import json

from bench import samples, original, sha
from hundred import D, TOP, NAMES, LEDGERS, save, refpath, metrics, gates
from levels import HEAD, LAYER, packet, coeff, layer, correct
from rescue import model
import joint

TRIM=D/'trim'
TRIM.mkdir(exist_ok=True)


def refine(h):
    log=TRIM/(h+'.test')
    if log.exists():
        return json.loads(log.read_bytes())
    refs={k:json.loads(refpath(a[h]).with_suffix('.json').read_bytes()) for k,a in LEDGERS.items()}
    results=[]
    for arm in ('bridge','near'):
        f=D/arm/h
        if not f.with_suffix('.test').exists():
            continue
        values=json.loads(f.with_suffix('.test').read_bytes())['results']
        tested={}
        for key,a in LEDGERS.items():
            limit=model(a[h]).stat().st_size
            best=min((x for x in values if not x['fail'][key] and x['paid']<limit),
                     key=lambda x:x['paid'],default=None)
            if not best or best['layers']<450:
                continue
            p=f.with_suffix('.'+best['name']+'.msr').read_bytes()
            _,kind,n,k=HEAD.unpack_from(p)
            offset=HEAD.size+k
            inner=p[HEAD.size:offset]
            params=p[offset:offset+n]
            payload=p[offset+n:]
            sizes=[]
            while payload:
                band,_,size=LAYER.unpack_from(payload)
                sizes.append((band,size+LAYER.size))
                payload=payload[size+LAYER.size:]
            raw=refpath(LEDGERS[NAMES[1]][h]) if arm=='bridge' else f
            pic=joint.apply(samples(raw.with_suffix('.yuv').read_bytes()),params)
            error=original(h)-pic
            bands={b:coeff(error,b) for b,_ in sizes}
            lo,hi=0.,1.
            for _ in range(4):
                rate=(lo+hi)*.5
                parts=b''.join(layer(bands[b],b,round(size*rate)) for b,size in sizes)
                pkt=packet(kind,inner,params,parts)
                digest=sha(pkt)
                if digest not in tested:
                    v=metrics(h,correct(pic,parts).tobytes())
                    fail={k:gates(v,ref) for k,ref in refs.items()}
                    name=arm+str(len(results))
                    r=dict(name=name,paid=len(pkt),inner=len(inner),joint=len(params),layers=len(parts),
                           wire=digest,fail=fail,**v)
                    tested[digest]=r
                    results.append(r)
                    (TRIM/(h+'.'+name+'.msr')).write_bytes(pkt)
                if tested[digest]['fail'][key]:
                    lo=rate
                else:
                    hi=rate
    result=dict(frame=h,family='trim',results=results)
    save(log,result)
    return result


if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:
        for x in pool.map(refine,TOP):
            if x['results']:
                print(x['frame'],len(x['results']))
