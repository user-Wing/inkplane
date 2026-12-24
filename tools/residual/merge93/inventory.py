"""既有实包只读。拒绝混合帧、混合方法和跨区间插值。"""
from teacher21.rd23.shape93.curve import *
from collections import defaultdict,Counter
from concurrent.futures import ThreadPoolExecutor
import os
M=D/'merge93'
A=D.parents[2]/'ipl-integration-1224'
HOME=D.parents[4]/'InkPlane-Merge'
source={r['frame']:r for r in read(D/'planes93/early/scan.csv')if '1' in (r['over95'],r['over_actual'])}
ids={r['id']:r['frame']for r in source.values()}
plan={z['band']+z['rank']:z for z in read(D/'plan.csv')}
seeds={z['id']:z for z in read(D/'legacy/seed.csv')}
def collect(frame):
    i=source[frame]['id'];records=defaultdict(list)
    def add(v,mode,p):
        s=float(v['v1'])
        if not 91<=s<=95:return
        assert v['id']==i and v.get('src',source[frame]['src'])==source[frame]['src']
        r=dict(v,frame=frame,route=mode,path=p.relative_to(D.parents[1]).as_posix(),v1=s,file=int(v['file']),q=int(v['q']))
        records[mode].append(r)
    for f in (D/'aom'/i).glob('*.json'):
        r=get(f);add(r,'aom',D.parents[1]/r['path'])
    d=D/'legacy'/i
    for f in d.glob('*.json'):
        v=get(f);add(v,'old.'+v['mode'],f.with_suffix('.wire'))
    v=seeds[i];add(v,'old.'+v['mode'],d/'anchor.pkt')
    for f in (D/'packets'/i).glob('*.json'):
        v=get(f);add(v,'ir.'+v['arm'],f.with_suffix('.pkt'))
    for k in ['sweep44/out','sweep44/soft']:
        for f in (D/k/i).glob('*.json'):
            v=get(f);add(v,'sweep.'+v['mode'],f.with_suffix('.pkt'))
    for f in (D/'joint24/out'/frame).glob('*.json'):
        v=get(f);add(v,'joint.'+v['stem'].split('-',1)[1].rsplit('-Q',1)[0],f.with_suffix('.pkt'))
    out={}
    for k,rows in records.items():
        pair=bracket(rows)
        if not pair:continue
        if k.startswith('old.')and k!='old.skip':assert pair[0]['nq']==pair[1]['nq']
        for r in pair:
            b=(D.parents[1]/r['path']).read_bytes()
            assert len(b)==r['file'] and sha(b)==r['packet'],r['path']
        out[k]=pair
    val=curve(out['aom'])['paid']
    assert abs(val-float(source[frame]['p4_93']))<.001
    return frame,out
def scan():
    M.mkdir(exist_ok=True);A.mkdir(exist_ok=True)
    with ThreadPoolExecutor(6)as pool:g=dict(pool.map(collect,source))
    (M/'cache.json').write_text(json.dumps(g))
    print(Counter(k for a in g.values()for k in a))
    print('missing',[f for f,v in g.items()if len(v)==1])
    c=Counter();cost=ref=0
    for f,v in g.items():
        if len(v)>1:
            x,k=min((curve(p)['paid'],k)for k,p in v.items()if k!='aom')
            c[k]+=1;cost+=x;ref+=curve(v['aom'])['paid']
    print(c,cost,ref,cost/ref)
    save(A/'plan.csv',list(source.values()))
if __name__=='__main__':scan()
