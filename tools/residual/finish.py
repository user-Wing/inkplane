"""Prove reversible packets, re-decode all changed images and join both full ledgers."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys
from tempfile import TemporaryDirectory

from hundred import B, D, TOP, NAMES, LEDGERS, save, table, sha, refpath, metrics, decoder, gates, sparse
from models import restore
from entropy_bulk import suffix
from levels import decode, HEAD
from rescue import model

PROOF=D/'proof'
PROOF.mkdir(exist_ok=True)
ARMS=('primary','far','near','bridge','focus','trim')


def reference(r):
    ref=json.loads(refpath(r).with_suffix('.json').read_bytes())
    assert ref['sha']==r['sha'] and min(ref['frozen'],ref['v1'])>=95
    return ref


def reversible(r):
    p=model(r)
    wire=p.read_bytes()
    h=r['frame']
    assert len(wire)<=r['paid']
    if h in TOP and r['res']:
        log=json.loads((D/'models'/(r['wire']+'.json')).read_bytes())
        assert sha(wire)==log['wire']
    else:
        assert sha(wire)==r['wire']
    if wire.startswith(b'SPR1'):
        assert h=='H3'
        prior=(B/r['packet']).read_bytes()
        end=sparse.HEAD.size+sparse.HEAD.unpack_from(prior)[2]
        with TemporaryDirectory(dir=D) as t:
            assert wire[:end]==prior[:end] and restore(Path(t),wire[end:])==restore(Path(t),prior[end:])
    else:
        with TemporaryDirectory(dir=D) as t:
            raw=restore(Path(t),wire)
            assert sha(raw)==r['raw_sha']
    return dict(frame=h,path=str(p.relative_to(B)),wire=sha(wire),old=r['paid'],new=len(wire),pixels=r['sha'])


def prove():
    for name,a in LEDGERS.items():
        with ThreadPoolExecutor(4) as pool:
            rows=[]
            for x in pool.map(reversible,a.values()):
                rows.append(x)
                if len(rows)%100==0:
                    print(name,len(rows),flush=True)
        table(D/(name+'-verified.csv'),rows)


def candidates(h,name):
    for arm in ARMS:
        stem=D/arm/h
        log=stem.with_suffix('.test')
        if not log.is_file():
            continue
        for x in json.loads(log.read_bytes())['results']:
            if not x['fail'][name]:
                yield x['paid'],stem.with_suffix('.'+x['name']+'.msr'),arm,x


def chosen():
    for name,a in LEDGERS.items():
        for h,r in a.items():
            if h in TOP and r['res']:
                opt=min(candidates(h,name),key=lambda x:x[0],default=None)
                if opt and opt[0]<model(r).stat().st_size:
                    yield name,h,opt


def unpack(packet,family,tmp,read):
    if packet.startswith(b'MSR1'):
        return decode(packet,tmp,read)
    if packet.startswith(b'SPR1'):
        return sparse.decode(packet,tmp,lambda b:read('gain',b),unpack=restore)
    return read(family,restore(tmp,packet))


def extract():
    family,source,dest=sys.argv[2:]
    assert family in ('archive','protected')
    with decoder() as read, TemporaryDirectory(dir=D) as tmp:
        pic=unpack(Path(source).read_bytes(),family,Path(tmp),read)
    with Path(dest).open('xb') as f:
        f.write(pic)
    print(sha(pic))


def verify():
    with decoder() as read, TemporaryDirectory(dir=D) as t:
        for name,h,(_,p,arm,x) in chosen():
            packet=p.read_bytes()
            assert sha(packet)==x['wire']
            f=PROOF/(x['wire']+'.json')
            if not f.exists():
                pic=unpack(packet,LEDGERS[name][h]['family'],Path(t),read)
                v=metrics(h,pic)
                assert v['sha']==x['sha'],(h,arm,v['sha'],x['sha'])
                assert all(v[k]==x[k] for k in v)
                save(f,v)
                print(h,arm,x['name'],len(packet),v['frozen'],v['v1'],flush=True)
            v=json.loads(f.read_bytes())
            assert v['sha']==x['sha'] and not gates(v,reference(LEDGERS[name][h]))


def enhancement_cost(p):
    _,_,n,size=HEAD.unpack_from(p)
    inner=p[HEAD.size:HEAD.size+size]
    off=suffix(inner)
    if off and inner[off-6:off-2]==b'IPR5':
        off-=6
    return (len(inner)-off if off else 0),HEAD.size+n,len(p)-size-n-HEAD.size


def report():
    from bench import rows
    wins={(name,h):opt for name,h,opt in chosen()}
    for name,a in LEDGERS.items():
        out=[]
        proofs=rows(D/(name+'-verified.csv'))
        assert len(proofs)==len(a)
        for i,((h,r),proof) in enumerate(zip(a.items(),proofs),1):
            assert proof['frame']==h and proof['pixels']==r['sha']
            v=reference(r)
            p=model(r)
            wire=proof['wire']
            arm='model' if int(proof['new'])<r['paid'] else 'prior'
            method=arm
            body=r['res']+int(proof['new'])-r['paid']
            meta=layers=0
            if (name,h) in wins:
                _,p,arm,x=wins[name,h]
                method=x['name']
                wire=x['wire']
                v=json.loads((PROOF/(wire+'.json')).read_bytes())
                assert v['sha']==x['sha'] and not gates(v,reference(r))
                body,meta,layers=enhancement_cost(p.read_bytes())
                if (arm=='bridge' or x['name'].startswith('bridge')) and not LEDGERS[NAMES[1]][h]['res']:
                    body=0  # A traditional-only carrier has no separate P2 residual.
            packet=p.read_bytes()
            assert sha(packet)==wire and len(packet)<=r['paid']
            assert min(v['frozen'],v['v1'])>=95
            out.append(dict(frame=h,rank=i,split=r['split'],arm=arm,method=method,prior=r['paid'],paid=len(packet),
                            saved=r['paid']-len(packet),entropy=r['paid']-int(proof['new']),p4=r['p4'],
                            old_res=r['res'],body=body,meta=meta,layers=layers,other=len(packet)-body-meta-layers,
                            wire=wire,path=str(p.relative_to(B)),**v))
        table(D/(name+'-final.csv'),out)
        for group in [out[:100],out]:
            paid=sum(r['paid'] for r in group)
            ref=sum(r['p4'] for r in group)
            print(name,len(group),paid,ref,round(paid/ref,8),sum(r['saved'] for r in group),paid-ref*44//100)


if __name__=='__main__':
    if sys.argv[1]!='extract':
        raise SystemExit("1080p VMAF and its cached scores are disabled. Use native vmaf_v1.0.16_1d5h_2160.")
    {'prove':prove,'verify':verify,'report':report,'extract':extract}[sys.argv[1]]()
