from .repack import *
from ipl_select import select93,at93,warning
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import psutil
psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
def collect_extra():
    table=defaultdict(list)
    folders={'plane':'planes93/out','early':'planes93/early/out','shape':'shape93/out',
             'pair':'av2intra93/pair','rotate':'av2intra93/rotate','cctx':'av2intra93/cctx/points',
             'window':'split4/window','flat':'split4/batch','wide':'split4/wide','split':'split4/out','focus':'focus4/out'}
    good={r['mode'] for r in read(D/'split4/curves.csv')if r['ok']=='1'}
    proof={r['packet']:float(r['rim']) for r in read(D/'shape93/proof.csv')}
    for kind,folder in folders.items():
        for p in sorted((D/folder).glob('*.json')):
            r=get(p);f=r.get('frame','H4')
            if not isinstance(r,dict)or f not in source or 'v1'not in r:continue
            if f=='H4'and not(kind=='focus'and r.get('mode')=='anchor-D424-F13'or kind=='split'and r['mode']in good):continue
            if not 91<=r['v1']<=95:continue
            path=p.with_suffix('.bin' if kind=='plane'else'.pkt')
            if not path.exists()and kind=='cctx':path=path.with_name(path.name.replace('-safe','-all'))
            key=kind+'.'+p.stem.rsplit('-Q',1)[0]
            assert r.get('id',source[f]['id'])==source[f]['id']and r.get('src',source[f]['src'])==source[f]['src']
            if kind=='shape':r['rim']=proof[r['packet']]
            table[f,key].append(dict(r,id=source[f]['id'],frame=f,route=key,path=path.relative_to(D.parents[1]).as_posix()))
    for d in sorted(M.iterdir()):
        if d.name not in ['lines','n17','direct','halves','basis','trim']and not d.name.startswith(('patch.','wave.')):continue
        for p in sorted(d.glob('*.json')):
            r=get(p);f=r['frame']
            if f=='H4':continue
            assert r['src']==source[f]['src']
            table[f,r['route']].append(r)
    return table
def gather():
    g=get(M/'cache.json')
    for k in list(g['H4']):
        if k!='aom':del g['H4'][k]
    for (f,k),v in collect_extra().items():
        pair=bracket(v)
        if pair:g[f][k]=pair
    # A nearer high packet can fail the real-image guard even when the interpolated pair passes.
    for path in sorted(M.glob('upper.*/*.json')):
        r=get(path);f=r['frame'];k=r['route'][6:]
        v=g[f];ref=v[anchor(f,v)]
        x,y=v[k]
        assert r['id']==source[f]['id']and r['src']==source[f]['src']
        if not y['v1']<r['v1']<=95 or r['file']<x['file']:continue
        if abs(r['v1']-ref[1]['v1'])>=abs(y['v1']-ref[1]['v1']):continue
        if warning(r,ref[1])or warning(at93((x,y)),at93(ref)):continue
        name=k+'.matched'
        test=dict(x,route=name),dict(r,route=name)
        if warning(at93(test),at93(ref)):continue
        if name not in v or v[name][1]['v1']>r['v1']:v[name]=test
    return g

def anchor(f,v):
    if f=='H4':return next(k for k in v if k.startswith('focus.'))
    for k in ['old.skip','old.fstrong','old.dual','ir.full','ir.atlas','ir.drop','lines']:
        if k in v:return k
    raise ValueError(f)
def shortlist(f,v):
    return {k:p for k,p in v.items()if k!='aom'}
def run():
    g=gather()
    table={}
    for f,v in g.items():
        for k,p in shortlist(f,v).items():
            for r in p:
                if not (E/(r['packet']+'.bin')).exists():table[r['packet']]=r
    print('groups',len(g),Counter(k.split('.')[0] for v in g.values() for k in v),flush=True)
    print('pending',len(table),flush=True)
    with ThreadPoolExecutor(4)as pool:
        for i,v in enumerate(pool.map(pack,table.values())):
            if i%100==0:print(i,flush=True)
if __name__=='__main__':run()
