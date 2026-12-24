"""按旧名单分别出表，插值和实包分开。只在相同方法内部插值。"""
from .candidates import *
def price(pair):return at93(pair)['file']
def packet(r):
    return bytes([8*code(r)])+raw(r) if r.get('stored') else pack(r)
def wrap(pair):
    a,b=pair
    coded=[pack(r)for r in pair]
    store=len(coded[0])>len(coded[1])
    return tuple(dict(r,original=r['file'],file=r['file']+1 if store else len(p),
                      entropy=0 if store else p[0]&7,stored=store)for r,p in zip(pair,coded))
def materialize(task):
    f,name,r=task
    path=A/'selected'/(f+'-'+name+'.pkt')
    orig=dict(r,file=r['original'])
    data=packet(orig)
    path.write_bytes(data)
    b=path.read_bytes()
    assert b==data and len(b)==r['file']
    k,p=unwrap(b)
    assert k==code(r)and p==raw(orig)
    return dict(frame=f,side=name,method=r['route'],file=r['file'],v1=r['v1'],q=r['q'],entropy=r['entropy'],
                wire=sha(b),payload=r['packet'],pixels=r['sha'],path=r['path'])
def process(item):
    f,v=item;s=source[f];base=anchor(f,v)
    short=shortlist(f,v)
    for r in v['aom']:raw(r)
    assert all(r['id']==s['id'] and r.get('src',s['src'])==s['src'] for p in short.values() for r in p)
    opts={k:wrap(pair) for k,pair in short.items()}
    std=opts[base]
    opts={k:p for k,p in opts.items()if not k.endswith('.matched')or p[1]['file']<std[1]['file']}
    win,real,minimum,checks=select93(std,opts.values())
    lo,hi=win;cost=price(win);ref=price(v['aom']);method=hi['route']
    prior=curve(v[base],1)['paid']
    assert cost<=price(std)+.001<=prior+.002
    row=dict(frame=f,id=s['id'],split=s['split'],over95=int(s['over95']),over_actual=int(s['over_actual']),
             aom=ref,baseline=base,prior=prior,repacked=price(std),method=method,bytes93=cost,
             ratio=cost/ref,saved=prior-cost,delta44=cost-.44*ref,minimum=price(minimum),review=minimum[1]['route'],
             eligible=len(opts),available=len(v)-1,accepted=sum(not any(x)for x in checks.values()),rim=int('rim'in at93(std)),
             low=lo['v1'],high=hi['v1'],low_file=lo['file'],high_file=hi['file'],lo_mode=lo['entropy'],hi_mode=hi['entropy'],upper_side='actual' if real!=hi else 'hi',
             aom_lo=v['aom'][0]['v1'],aom_hi=v['aom'][1]['v1'],aom_lo_file=v['aom'][0]['file'],
             actual=real['file'],actual_method=real['route'],v1=real['v1'],aom_upper=v['aom'][1]['file'])
    rows=[]
    for k,p in opts.items():
        x,y=checks[k]
        rows.append(dict(frame=f,method=k,original=curve(short[k],1)['paid'],price=price(p),lo=p[0]['file'],hi=p[1]['file'],
                         low=p[0]['v1'],high=p[1]['v1'],guard=' '.join(x),guard_hi=' '.join(y),selected=int(method==k)))
    return row,rows,[(f,'lo',lo),(f,'hi',hi)]+([(f,'actual',real)]if real!=hi else [])
def total(name,rows):
    def val(k):return sum(r[k]for r in rows)
    return dict(group=name,count=len(rows),aom=val('aom'),prior=val('prior'),repacked=val('repacked'),bytes93=val('bytes93'),
                ratio=val('bytes93')/val('aom'),mean=val('ratio')/len(rows),base_ratio=val('prior')/val('aom'),
                entropy_saved=val('prior')-val('repacked'),route_saved=val('repacked')-val('bytes93'),
                unrestricted=val('minimum')/val('aom'),actual=val('actual'),aom_upper=val('aom_upper'),
                upper_ratio=val('actual')/val('aom_upper'),passed=sum(r['delta44']<=0 for r in rows),
                start_passed=sum(r['prior']<=r['aom']*.44 for r in rows),changed=sum(r['method']!=r['baseline']for r in rows),
                matched=sum(r['saved']>.01 for r in rows),needed=val('delta44'),routes=val('eligible'),guarded=val('accepted'))
def run():
    g=gather()
    assert len(g)==len(ids)==len(source)==527 and set(g)==set(source)
    with ThreadPoolExecutor(4)as pool:result=list(pool.map(process,g.items()))
    rows=sorted((r for r,c,t in result),key=lambda r:-r['delta44'])
    groups={'actual':[r for r in rows if r['over_actual']],'old95':[r for r in rows if r['over95']],'union':rows,
        **{name:[r for r in rows if r['split']==name]for name in ['fit','check']}}
    totals=[total(name,x)for name,x in groups.items()]
    for t in totals:print(t['group'],t['count'],t['base_ratio'],t['ratio'],t['passed'],t['changed'],t['unrestricted'],flush=True)
    print(Counter(r['method'].split('.')[0]for r in rows),flush=True)
    for r in rows:
        if r['frame']in ['H4','H3','H7','H10','H2']:print(r['frame'],r['method'],r['bytes93'],r['ratio'],r['review'],r['minimum'])
    if '--quick'in sys.argv:return
    tasks=[z for _,_,t in result for z in t]
    (A/'selected').mkdir(exist_ok=True)
    with ThreadPoolExecutor(4)as pool:proof=list(pool.map(materialize,tasks))
    assert len({(r['frame'],r['side'])for r in proof})==len(tasks)
    save(A/'packets.csv',proof)
    save(A/'candidates.csv',[r for _,c,_ in result for r in c])
    save(A/'frames.csv',rows);save(A/'totals.csv',totals)
    print('VERIFIED',len(proof),flush=True)
if __name__=='__main__':run()
