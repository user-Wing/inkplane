"""补测同分已过、仅高侧未过的候选。每图每种编码路线只扩展其中最小的配方。"""
from . import fresh as a
from .candidates import *
from teacher21.rd23.planes93 import run as planes
from teacher21.rd23.planes93.prepare import gain
from tempfile import TemporaryDirectory
from ipl_select import warning
import shutil

def trial(f,k,v):
    src=a.raw(plan[f]);q=v['q'];name='upper.'+k
    if k=='lines':
        p=a.rotate.encode(src,q)
        y=a.uhd.decode(p,4,cpu=True)
    elif k=='n17':
        n=a.neural.model()
        b,aux,y=n.base('dual',3840,2160,src,0,q)
        p=a.legacy.compact(a.pack8('dual',3840,2160,128,n.combine('dual',3840,2160,b,aux)))
    else:
        head=v['head'];pred=v['pred']
        with TemporaryDirectory(dir=M)as d:
            d=Path(d);(d/'source').write_bytes(v['signal'])
            res,_=a.uhd._pipe(d,q,'preset2','cpu')
        p=head+res
        y=planes.decode(p,lambda b:pred)
    a.measure(f,name,q,p,y)

def run():
    a.setup();g=gather();todo={}
    saved=A/'nearest';saved.mkdir(exist_ok=True)
    for name in ('frames','candidates','totals','packets'):
        target=saved/(name+'.csv')
        if not target.exists():shutil.copyfile(A/target.name,target)
    names={r['frame']:r for r in read(saved/'frames.csv')}
    for r in read(A/'nearest/candidates.csv'):
        if r['guard']or not r['guard_hi']or r['selected']=='1':continue
        f,k=r['frame'],r['method'];family=k.split('.')[0]
        if family not in ('plane','lines','n17'):continue
        base=anchor(f,g[f]);ref=g[f][base][1]
        if float(r['high'])>=ref['v1']or float(r['price'])>=float(names[f]['bytes93']):continue
        todo[f,family]=min(todo.get((f,family),(float('inf'),'')),(float(r['price']),k))
    for (f,family),(_,k)in todo.items():
        pair=g[f][k];lo,hi=pair;target=g[f][anchor(f,g[f])][1]['v1']
        v={}
        if family=='plane':
            p=raw(hi);hdr=p[:hi['side']+hi['net']]
            pred=gain.netpic(a.neural.model(),hdr[hi['side']:])
            assert sha(pred)==get(planes.B/'verified.json')[sha(hdr[hi['side']:])]['sha']
            v.update(head=hdr,pred=pred,signal=planes.planes(hi['mode'],bytes.fromhex(hi['bits']),hi['g'],a.raw(plan[f]),pred,False))
        for _ in range(4):
            hist=a.load(f,'upper.'+k)
            if any(abs(r['v1']-target)<.1 for r in hist):break
            under=max((r for r in [hi,*hist]if r['v1']<target),key=lambda r:r['v1'])
            above=min((r for r in hist if r['v1']>=target),key=lambda r:r['v1'],default=None)
            q=under['q']
            if above:
                if above['q']>=q-1:break
                q=round((q+above['q'])/2)
            else:
                q=max(1,round(q*(.87 if family=='plane'else .92)))
            if q in {r['q']for r in [hi,*hist]}:break
            trial(f,k,dict(v,q=q))

        ref=g[f][anchor(f,g[f])][1]
        hist=a.load(f,'upper.'+k)
        for _ in range(3):
            best=min(hist,key=lambda r:r['q'])
            if best['v1']>=95 or best['q']<2 or any(not warning(r,ref)for r in hist):break
            trial(f,k,dict(v,q=best['q']-1))
            hist=a.load(f,'upper.'+k)

if __name__=='__main__':run()
