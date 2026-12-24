"""Compare models 4..6 using the identical reconstructed syntax, including dispatcher costs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import subprocess
from tempfile import TemporaryDirectory
import time

from hundred import B, D, NAMES, LEDGERS, TOP, sha, save, table
from entropy_bulk import suffix
from sparse import HEAD

EXE = B/'entropy6/entropy.exe'
OUT = D/'models'
OUT.mkdir(exist_ok=True)


def transcode(tmp,mode,data):
    (tmp/'in').write_bytes(data)
    subprocess.run([EXE,'transcode',str(mode),'in','-','out','-'],cwd=tmp,check=True)
    return (tmp/'out').read_bytes()


def restore(tmp,p):
    if p[0]==0:
        return p[1:]
    start=suffix(p)
    if start is None or p[0] not in (2,4,5,6):
        raise ValueError('Invalid packet')
    return p[1:start]+transcode(tmp,0,p[:1]+p[start:])


def choose(tmp,raw,modes,initial=None):
    best=initial or b'\0'+raw
    start=suffix(raw)
    sizes={}
    if start is not None:
        for m in modes:
            comp=transcode(tmp,m,raw[start:])
            p=comp[:1]+raw[:start]+comp[1:]
            sizes[str(m)]=len(p)
            if len(p)<len(best) and suffix(p)==start+1:
                best=p
        if best[0] and restore(tmp,best)!=raw:
            best=initial or b'\0'+raw
            assert restore(tmp,best)==raw
    return best,sizes


def probe(r):
    stem=OUT/r['wire']
    log=stem.with_suffix('.json')
    if log.exists():
        return json.loads(log.read_bytes())
    prior=(B/r['packet']).read_bytes()
    assert sha(prior)==r['wire'] and len(prior)==r['paid']
    header=b''
    with TemporaryDirectory(dir=OUT) as w:
        tmp=Path(w)
        if r['frame']=='H3':
            end=HEAD.size+HEAD.unpack_from(prior)[2]
            header,prior=prior[:end],prior[end:]
            raw=restore(tmp,prior)
        else:
            raw=Path(r['old']).read_bytes()
            assert sha(raw)==r['raw_sha']
        p,by_mode=choose(tmp,raw,(4,5,6),prior)
        assert restore(tmp,p)==raw
        wire=header+p
        stem.with_suffix('.pkt').write_bytes(wire)
        v=dict(frame=r['frame'],old=r['paid'],new=len(wire),mode=p[0],wire=sha(wire),
               restored=sha(raw),**{k:v+len(header) for k,v in by_mode.items()})
        save(log,v)
        return v


if __name__=='__main__':
    start=time.monotonic()
    with ThreadPoolExecutor(5) as pool:
        for name in NAMES:
            data=[]
            for r in pool.map(probe,[r for h,r in LEDGERS[name].items() if h in TOP and r['res']]):
                data.append(r)
                if len(data)%10==0:
                    print(name,len(data),sum(x['old']-x['new'] for x in data),round(time.monotonic()-start,1))
            table(D/(name+'-models.csv'),data)
