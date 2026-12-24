"""Recompute totals independently. Re-open packets without access to the entropy cache."""
from .candidates import *
from ipl_select import warning
from teacher21.rd23.common import source as original

def audit(f):
    original(plan[f])
    a=table[f]
    pair=groups[f][a['method']]
    baseline=groups[f][a['baseline']]
    for r in groups[f]['aom']:raw(r)
    ref=curve(groups[f]['aom'])['paid']
    assert abs(ref-float(a['aom']))<.001
    chosen=[]
    for name,r in zip(('lo','hi'),pair):
        b=(A/'selected'/(f+'-'+name+'.pkt')).read_bytes()
        note=index[f,name]
        assert len(b)==int(note['file']) and sha(b)==note['wire']
        tag,p=unwrap(b)
        assert tag==code(r)and p==raw(r) and r['sha']==note['pixels']
        chosen.append(dict(r,file=len(b)))
    assert not warning(at93(chosen),at93(baseline))
    assert not warning(chosen[1],baseline[1])
    q=curve(chosen)['paid']
    assert abs(float(a['bytes93'])-q)<.001 and abs(float(a['ratio'])-q/ref)<1e-8
    assert q<=curve(baseline,1)['paid']+.001
    return f,q,ref

if __name__=='__main__':
    table={r['frame']:r for r in read(A/'frames.csv')}
    index={(r['frame'],r['side']):r for r in read(A/'packets.csv')}
    groups=gather()
    assert len(table)==len({x['id'] for x in table.values()})==527 and 'H163'not in table
    assert all('lines'in g for f,g in groups.items()if f!='H4')
    with ThreadPoolExecutor(4) as pool:result=list(pool.map(audit,table))
    for t in read(A/'totals.csv'):
        k=t['group']
        subset=[(x,y)for f,x,y in result if k=='union'or k==source[f]['split']or
                k=='actual'and source[f]['over_actual']=='1'or k=='old95'and source[f]['over95']=='1']
        ratio=sum(x for x,y in subset)/sum(y for x,y in subset)
        assert len(subset)==int(t['count']) and abs(ratio-float(t['ratio']))<1e-10
        print(k,len(subset),ratio,flush=True)
    print('OK',len(result),flush=True)
