"""Summarize the two ledgers with separate denominators. All comparisons use byte sums."""
from collections import Counter
import json
from statistics import mean

from bench import rows
from hundred import D, LEDGERS, NAMES, save, table, gates
from primary import P, FAR
from finish import candidates, reference
from rescue import model


def group(items):
    def total(k):
        return sum(int(x[k]) for x in items)
    cost,base,res,p4=map(total,('paid','prior','old_res','p4'))
    residual=total('body')+total('meta')+total('layers')
    return dict(n=len(items),p4=p4,prior=base,paid=cost,ratio=cost/p4,delta=base-cost,
                residual=res,after=residual,net=(base-cost)/res,other_delta=total('other')-(base-res),
                saved_model=total('entropy'),target=44*p4//100,gap=cost-44*p4//100,
                passed=sum(min(float(x['v1']),float(x['frozen']))>=95 for x in items),
                min_frozen=min(float(x['frozen']) for x in items),min_v1=min(float(x['v1']) for x in items),
                arms=dict(Counter(x['arm'] for x in items)))


def stress():
    # The stress budget was set using the thousand-frame ledger, including for the eight extra images.
    out=[]
    for h in list(LEDGERS[NAMES[0]])[:100]:
        f=(FAR if (FAR/(h+'.test')).is_file() else P)/h
        meta=json.loads(f.with_suffix('.test').read_bytes())
        row=LEDGERS[NAMES[0]][h]
        hits=meta['results']
        focus=json.loads((D/'focus'/(h+'.test')).read_bytes())['results'][0]
        cap=int(row['paid']-.3*row['res'])
        out.append(dict(frame=h,cap=cap,primary=f.parent.name,prior=row['paid'],res=row['res'],
                        **{k:v for k,v in meta.items() if k in ('uv_mse','pick')},
                        points=[hits[0],next(x for x in hits if x['name']=='low'),
                                next(x for x in hits if x['name']=='two'),focus,
                                next(x for x in hits if x['name']=='refine')]))
    target=sum(x['res'] for x in out)
    stats={}
    points=[]
    for i,label in enumerate(('start','low','two','focus','refine')):
        v=[x['points'][i] for x in out]
        for x,r in zip(out,v):
            assert r['paid']<=x['cap'] or label=='refine'
            points.append(dict(frame=x['frame'],step=label,prior=x['prior'],res=x['res'],cap=x['cap'],
                               paid=r['paid'],layers=r['layers'],joint=r['joint'],frozen=r['frozen'],v1=r['v1'],
                               fail='|'.join(r['fail'][NAMES[0]])))
        stats[label]=dict(delta=sum(x['prior']-r['paid'] for x,r in zip(out,v)),layers=sum(r['layers'] for r in v),
                          mean_min=mean(min(r['frozen'],r['v1']) for r in v),
                          dual=sum(min(r['frozen'],r['v1'])>=95 for r in v),
                          safe=sum(not r['fail'][NAMES[0]] for r in v),
                          failures=dict(Counter(k for r in v for k in r['fail'][NAMES[0]])))
        stats[label]['net']=stats[label]['delta']/target
    table(D/'stress.csv',points)
    stats['planes']=dict(Counter(i for x in out for i in x['pick']))
    for j,name in enumerate(('u','v')):
        stats[name]=[sum(x['uv_mse'][i if i<3 else x['pick'][j]][j] for x in out) for i in range(4)]
    alloc=rows(D/'allocation.csv')[:100]
    assert [x['frame'] for x in alloc]==[x['frame'] for x in out]
    stats['allocation']={k:sum(int(x[k]) for x in alloc) for k in ('nonzero','y_bytes','dct8','dct16')}
    stats['short']={k:sum(int(x[k])>int(x['nonzero']) for x in alloc) for k in ('dct8','dct16')}
    save(D/'stress.json',stats)


def summarize(name):
    a=LEDGERS[name]
    full=rows(D/(name+'-final.csv'))
    assert [r['frame'] for r in full]==list(a)
    for r in full:
        assert int(r['paid'])==sum(int(r[k]) for k in ('body','layers','meta','other'))
        assert not gates({k:float(r[k]) for k in reference(a[r['frame']]) if k!='sha'},reference(a[r['frame']]))
    results={'top':group(full[:100]),'full':group(full)}
    # Separate the value of a second archive from changes to the refinement method.
    gains=Counter()
    for row in full[:100]:
        h=row['frame']
        prior=a[h]['paid']
        base=model(a[h]).stat().st_size
        offers=list(candidates(h,name))
        fresh=min([base]+[s for s,_,k,_ in offers if k in ('primary','far','focus')])
        near=min([fresh]+[s for s,_,k,x in offers if k=='near' or x['name'].startswith('near')])
        control=base
        other=LEDGERS[NAMES[1]][h]
        if name==NAMES[0] and other['paid']<prior and not gates(reference(other),reference(a[h])):
            control=min(base,model(other).stat().st_size+10)
        for k,n in dict(model=base,fresh=fresh,near=near,model_and_direct=control,final=int(row['paid'])).items():
            gains[k]+=prior-n
    results['top_byte_savings']=gains
    results['splits']={k:group([x for x in full[:100] if x['split']==k]) for k in sorted({r['split'] for r in full[:100]})}
    save(D/(name+'-summary.json'),results)
    print(name,results['full'])


if __name__=='__main__':
    stress()
    for key in NAMES:
        summarize(key)
