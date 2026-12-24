"""Encode a cheaper N95 + P2 primary on each member of the frozen union."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import subprocess
import sys
import time
from tempfile import TemporaryDirectory
import numpy as np

from hundred import D, R8, N, NAMES, LEDGERS, TOP, PLAN, legacy_env, save, sha, original
from bench import cached_base, samples, uhd
from threading import Lock

net_lock = Lock()
from models import choose
from struct import Struct

HEAD=Struct('<4sI3BBB')
P=D/'primary'
P.mkdir(exist_ok=True)
A=LEDGERS[NAMES[0]]
FAR=D/'far'
FAR.mkdir(exist_ok=True)


def prefix():
    todo={h:dict(id=A[h]['id'],src=PLAN[h]['src']) for h in TOP if not (P/(h+'.net')).exists()}
    if todo:
        save(P/'input.json',todo)
        subprocess.run([sys.executable,'-B',Path(__file__).with_name('archive_decode.py'),P,'prefix'],
                       env=legacy_env(),cwd=R8,check=True)


def network(h):
    with net_lock:
        return cached_base(R8/'cache95-v1'/('2160-'+PLAN[h]['src']+'.bin'))


def encode(h):
    r=A[h]
    far=sys.argv[1:]==['far']
    stem=(FAR if far else P)/h
    log=stem.with_suffix('.json')
    if log.exists():
        return json.loads(log.read_bytes())
    base=(P/h).with_suffix('.net').read_bytes()
    raw=Path(r['old']).read_bytes()[-r['original_res']:]
    q0=int.from_bytes(raw[4:6],'little') if raw[:4]==b'IPR5' else 8
    q=max(9,round(q0*1.17))
    if far:
        prev=json.loads((P/(h+'.json')).read_bytes())
        target=max(r['res']*.35,r['paid']-len(base)-.45*r['res'])
        if prev['body']<=target:
            return prev
        power=np.clip(np.log(r['original_res']/prev['body'])/np.log(q/q0),1.45,4)
        q=max(q+1,round(q*min(1.5,(prev['body']/target)**(1/power))))
    with TemporaryDirectory(dir=P) as work:
        tmp=Path(work)
        delta=original(h)-samples(network(h))
        delta[N:]=((delta[N:].astype('i')*38+16)//32).clip(-512,511)
        (delta+512).clip(0,1023).tofile(tmp/'src')
        res,_=uhd.encode(tmp/'src',q,'preset2','cpu')
        assert res[:4]==b'IPR5'
        raw=HEAD.pack(b'IGS1',len(base),32,38,38,0,0)+base+res
        pkt,_=choose(tmp,raw,(6,))
        stem.with_suffix('.pkt').write_bytes(pkt)
    result=dict(frame=h,q=q,q0=q0,net=len(base),body=len(pkt)-len(base)-HEAD.size-1,
                file=len(pkt),paid=r['paid'],room=r['paid']-len(pkt),wire=sha(pkt),raw=sha(raw))
    save(log,result)
    return result


if __name__=='__main__':
    prefix()
    start=time.monotonic()
    with ThreadPoolExecutor(3) as pool:
        for i,r in enumerate(pool.map(encode,TOP)):
            print(i,r['frame'],r['q'],r['file'],r['room'],round(time.monotonic()-start,1))
