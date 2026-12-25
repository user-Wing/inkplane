"""Freeze both previous ledgers, union their top 100, cold decode and measure each distinct reference."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import contextmanager
import csv
import json
import os
import subprocess
import sys
import time
import traceback

from bench import OUT, ROOT, R8, LAB, RD, FF, PLAN, N, original, rows, sha, quality
from dual import frozen, DEST
import sparse
from trial import check

B = OUT.parent
D = B/'hundred'
D.mkdir(exist_ok=True)
NAMES = ('causal1000','protected999')
ROUTES = {r['frame']:r for r in rows(B/'ledger/routes378.csv')}
FROST = RD/'tail2024/frost'


def save(path,data):
    tmp = path.with_suffix('.part')
    tmp.write_text(json.dumps(data,indent=1),encoding='utf8')
    tmp.replace(path)


def table(path,data):
    with path.open('w',newline='',encoding='utf8') as f:
        writer = csv.DictWriter(f,fieldnames=data[0])
        writer.writeheader()
        writer.writerows(data)


def previous(name):
    archive = name == NAMES[0]
    expected = {x['id']:x['image'] if archive else x['protected_pixels']
                for x in rows(RD/('causal1740/verified.csv' if archive else 'joint24/ledger999.csv'))}
    ledger = {x['frame']:x for x in rows(B/'ledger'/(name+'.csv'))}
    result = {}
    for x in rows(B/(name+'.csv')):
        h = x['frame']
        old = ledger[h]
        n = int(x['paid'])
        ref = expected[old['id']]
        nonres = int(old['file'])-int(old['res'])+1 if int(old['res']) else n
        if h == 'H3':
            ref = json.loads((DEST/'verified.json').read_bytes())['sha']
            nonres = 13+67111+114+1
        if h not in PLAN:
            PLAN[h] = dict(path=str(LAB/'Reports/p2-wave-1218-1759/teacher/raw'/(old['id']+'.yuv')),src=old['src'])
        assert old['src']==PLAN[h]['src'] and old['p4']==x['p4'] and old['file']==x['original']
        result[h] = dict(frame=h,id=old['id'],family='archive' if archive else 'protected',
                         paid=n,p4=int(x['p4']),res=n-nonres,split=old['split'],sha=ref,wire=x['packet'],
                         old=old['path'],raw_sha=old['packet'],packet=x['path'],original_res=int(old['res']))
    return dict(sorted(result.items(),key=lambda t:-t[1]['res']))


LEDGERS = {name:previous(name) for name in NAMES}
TOP = list(dict.fromkeys(h for a in LEDGERS.values() for h in list(a)[:100]))


def legacy_env():
    wave = LAB/'Reports/p2-wave-1218-1759'
    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join(map(str,(ROOT.parent/'InkPlane-Merge/build/image-env/Lib/site-packages',
                                                 wave/'.train/Lib/site-packages',wave/'teacher/numbered/exp')))
    env['PATH'] = str(FF.parent)+os.pathsep+env['PATH']
    return env


@contextmanager
def decoder(*args):
    env=legacy_env()
    with TemporaryDirectory(dir=D) as tmp:
        t=Path(tmp)
        with subprocess.Popen([sys.executable,'-B',Path(__file__).with_name('archive_decode.py'),t,*args],
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE,cwd=R8,env=env) as proc:
            def read(family,data):
                (t/'input').write_bytes(data)
                proc.stdin.write((json.dumps(family)+'\n').encode())
                proc.stdin.flush()
                for line in proc.stdout:
                    if line.strip()==b'OK':
                        return (t/'decoded').read_bytes()
                    if line.strip()==b'ERROR':
                        raise RuntimeError('Archive decoder rejected payload')
                raise RuntimeError('Archive decoder stopped')
            try:
                yield read
            finally:
                proc.stdin.close()


def gates(v,ref):
    bad=check(v,ref)
    for k in ('frozen','v1'):
        if v[k]<95:
            bad.append(k)
        elif v[k]<ref[k]-.25:
            bad.append(k+'-drop')
    return bad


def metrics(h,pic):
    assert len(pic)==3*N
    return dict(sha=sha(pic),frozen=frozen(pic,h),**quality(h,original(h),pic))


def refpath(r):
    return D/'refs'/(r['frame']+'-'+r['sha'][:16])


def measure(r,pic):
    h=r['frame']
    v=metrics(h,pic)
    assert v['sha']==r['sha']
    save(refpath(r).with_suffix('.json'),v)
    if min(v['frozen'],v['v1'])<95:
        print('below',h,v['frozen'],v['v1'],flush=True)


def audit():
    assert sha(FF.read_bytes()) == json.loads((LAB/'Native4K/manifest.json').read_bytes())['ffmpeg']
    (D/'refs').mkdir(exist_ok=True)
    wanted={}
    for name,a in LEDGERS.items():
        table(D/(name+'-start.csv'),list(a.values()))
        top=list(a.values())[:100]
        print(name,len(a),sum(r['res'] for r in a.values()),sum(r['res'] for r in top),len(TOP),flush=True)
        for r in a.values():
            assert sha((B/r['packet']).read_bytes())==r['wire']
            wanted.setdefault(r['sha'],r)
    start=time.monotonic()
    pending=[]
    with decoder() as read, ThreadPoolExecutor(4) as pool, TemporaryDirectory(dir=D) as tmp:
        failures=0
        order=sorted(wanted.values(),key=lambda x:(x['frame'] not in TOP,bool(x['res'])))
        for i,r in enumerate(order):
            h=r['frame']
            path=refpath(r)
            if path.with_suffix('.json').exists() and (h not in TOP or path.with_suffix('.yuv').exists()):
                continue
            try:
                if h=='H3':
                    pic=sparse.decode((B/r['packet']).read_bytes(),Path(tmp),lambda b:read('gain',b))
                else:
                    raw=Path(r['old']).read_bytes()
                    assert sha(raw)==r['raw_sha']
                    pic=read(r['family'],raw)
                assert sha(pic)==r['sha'],(h,sha(pic),r['sha'])
                if h in TOP:
                    path.with_suffix('.yuv').write_bytes(pic)
                failures=0
                pending.append(pool.submit(measure,r,pic))
                if len(pending)>8:
                    pending.pop(0).result()
                if i%20==0:
                    print(i,h,round(time.monotonic()-start,1),flush=True)
            except Exception:
                print('failed',h,r['family'],flush=True)
                traceback.print_exc()
                failures+=1
                if failures>=2:
                    break
        for task in pending:
            task.result()
    missed=[r['frame'] for r in wanted.values() if not refpath(r).with_suffix('.json').exists()]
    print('distinct',len(wanted),'missed',len(missed),missed[:10],flush=True)
    assert not missed


if __name__=='__main__':
    raise SystemExit("1080p VMAF and its cached scores are disabled. Use native vmaf_v1.0.16_1d5h_2160.")
