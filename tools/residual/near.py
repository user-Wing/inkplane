"""Pick a lower-rate operating point near the quality boundary from real historical packets."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import time

from bench import rows, samples, uhd
from hundred import D, R8, RD, FROST, TOP, LEDGERS, save, sha, sparse, table
from primary import A, network
from models import choose, suffix

NEAR=D/'near'
NEAR.mkdir(exist_ok=True)
KINDS={'old.full':6,'old.dual':2,'old.fstrong':2,'old.skip':2,'texture16':4,'fixed':7,
       'thin30':7,'tile16':8,'bank144':8,'edge':9,'dots':10,'cond144':11}


def shortlist():
    hist=json.loads((RD/'sweep44/history.json').read_bytes())['rows']
    pool={h:hist.get(A[h]['id'],[]) for h in TOP}
    for r in rows(RD/'sweep44/tested.csv'):
        if r['frame'] in pool and int(r['checked']):
            pool[r['frame']].append(r)
    for stem,r in sparse.PROOF.items():
        h=stem.split('-')[0]
        p=FROST/(stem+'.pkt')
        if not p.is_file() or not p.with_suffix('.json').is_file():
            continue
        v=json.loads(p.with_suffix('.json').read_bytes())
        pool[h].append(dict(v,path=str(p),mode='frost',sha=r['sha']))
    for h,items in pool.items():
        cutoff=min(a[h]['paid'] for a in LEDGERS.values())
        cand={}
        for r in items:
            m=r['mode']
            if m not in KINDS and not m.startswith('tail.') and m!='frost':
                continue
            path=R8/r['path']
            if not path.is_file() or int(r['file'])>cutoff*1.14:
                continue
            p=path.read_bytes()
            k=12 if m=='frost' else KINDS.get(m,1)
            if k==1 and p[:4] not in (b'IGS1',b'IGP1',b'IPT1',b'IFS1',b'IFG1'):
                continue
            off=suffix(p)
            if not off:
                continue
            assert sha(p)==r['packet']
            price=len(p)-.058*(len(p)-off)
            v=min(float(r['v1']),float(r['frozen']))
            if price>=cutoff or v>=95:
                continue
            score=price+max(0,95-v)*max(16000,A[h]['res']*.54)
            cand[r['packet']]=dict(frame=h,mode=m,tag=k,path=str(path),raw=r['packet'],sha=r['sha'],
                                     score=score,frozen=float(r['frozen']),v1=float(r['v1']),cutoff=cutoff)
        if cand:
            yield min(cand.values(),key=lambda x:x['score'])


def prepare(r):
    h=r['frame']
    f=NEAR/h
    p=Path(r['path']).read_bytes()
    assert sha(p)==r['raw']
    with TemporaryDirectory(dir=NEAR) as t:
        data=bytes([r['tag']])+p
        wire,_=choose(Path(t),data,(5,))
        f.with_suffix('.pkt').write_bytes(wire)
    if r['tag']==6:
        offset=15+int.from_bytes(p[7:11],'little')
        pic=(samples(network(h))+samples(uhd.decode(p[offset:],cpu=True))-512).clip(0,1023).tobytes()
        assert sha(pic)==r['sha']
        f.with_suffix('.yuv').write_bytes(pic)
    if r['mode']=='frost':
        cache=Path(r['path']).with_suffix('.yuv')
        if cache.exists() and sha(cache.read_bytes())==r['sha']:
            f.with_suffix('.yuv').write_bytes(cache.read_bytes())
    start=suffix(wire)
    result=dict(r,file=len(wire),wire=sha(wire),body=len(wire)-start+6*int(wire[start-6:start-2]==b'IPR5'))
    save(f.with_suffix('.json'),result)
    return result


if __name__=='__main__':
    tasks=list(shortlist())
    table(NEAR/'selected.csv',tasks)
    start=time.monotonic()
    with ThreadPoolExecutor(3) as pool:
        for i,r in enumerate(pool.map(prepare,tasks)):
            print(i,r['frame'],r['mode'],r['cutoff']-r['file'],round(time.monotonic()-start,1))
