"""补齐高分底图的低侧锚点。CPU 传统与整图纯神经独立编码。"""
from .inventory import *
from teacher21.rd23.common import score,scoring,space,source as raw,checkpoint,T
from teacher21.rd23.shape93 import neural
from teacher21.rd23.verify import local
from teacher21.rd23.joint24.bonus import rim
from teacher21.rd23 import legacy
from teacher21.rd23.av2intra93 import rotate
from codec8 import uhd,pack8
import numpy as np,sys,time,psutil
from threading import Lock
from collections import deque
from tempfile import TemporaryDirectory
old=get(M/'cache.json')
def setup():
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    uhd.BUILD=HOME/'build';rotate.tool=uhd.BUILD/'ipl-pipe.exe'
    rotate.C=neural.B=M;scoring(M)
    from teacher21.rd23 import texture
    texture.cv.setNumThreads(1)
def measure(frame,name,q,p,y):
    a=plan[frame];src=raw(a);h=sha(y)
    f=M/name/(frame+'-Q'+str(q)+'.pkt')
    f.parent.mkdir(exist_ok=True);f.write_bytes(p)
    path=M/(h+'.yuv')
    path.write_bytes(y)
    try:ticket=score(a,path,h)
    finally:path.unlink()
    r=dict(frame=frame,id=a['id'],route=name,q=q,src=a['src'],sha=h,packet=sha(p),file=len(p),path=f.relative_to(T.parent).as_posix(),
           rim=rim(src,y),**local(src,y,np.full((45,80),32)),**ticket)
    checkpoint(f.with_suffix('.json'),r)
    print(frame,name,q,len(p),r['v1'],flush=True)
    return r
def load(frame,name):
    return [get(p)for p in (M/name).glob(frame+'-Q*.json')]
def choose(g,seed,minimum,maximum,limit=7):
    if bracket(g) or len(g)>=limit:return
    if not g:return seed
    a=min(g,key=lambda r:abs(r['v1']-93))
    slope=6.
    if len(g)>1:
        b=min((v for v in g if v!=a),key=lambda v:abs(v['q']-a['q']))
        slope=np.clip((a['v1']-b['v1'])/math.log(b['q']/a['q']),1.,22.)
    err=a['v1']-93
    pred=a['q']*math.exp(np.clip((err+np.sign(err)*.28)/slope,-.8,.8))
    lo=max([v['q']for v in g if v['v1']>=93]+[minimum-1])
    hi=min([v['q']for v in g if v['v1']<93]+[maximum+1])
    if lo+1<hi:
        if lo>=minimum and hi<=maximum:
            left=next(r['v1'] for r in g if r['q']==lo)
            right=next(r['v1'] for r in g if r['q']==hi)
            t=np.clip((left-93)/(left-right),.20,.80)
            pred=lo*(hi/lo)**t
        return int(np.clip(round(pred),lo+1,hi-1))
def lines(frame):
    g=load(frame,'lines')
    seed=max(4,min(130,round(9*2**((old[frame]['aom'][1]['q']-6)/10))))
    while (q:=choose(g,seed,1,512,12)) is not None:
        space();pkt=rotate.encode(raw(plan[frame]),q)
        g.append(measure(frame,'lines',q,pkt,uhd.decode(pkt,4,cpu=True)))
def net(frame):
    n=neural.model();s=plan[frame];src=raw(s)
    g=load(frame,'n17')
    seed=max(95,min(360,round(128*2**((old[frame]['aom'][1]['q']-32)/14))))
    if not any(k.startswith('old.') for k in old[frame])and seeds[s['id']]['mode']=='skip':seed=266
    while (q:=choose(g,seed,28,620,11)) is not None:
        space()
        with worker:
            b,aux,rec=n.base('dual',3840,2160,src,0,q)
            packet=pack8('dual',3840,2160,128,n.combine('dual',3840,2160,b,aux))
            p=legacy.compact(packet)
            assert legacy.restore(p)==packet
        g.append(measure(frame,'n17',q,p,rec))
worker=Lock()
if __name__=='__main__':
    setup();mode=sys.argv[1]
    gaps=[f for f,v in old.items()if len(v)==1]
    tail=sorted(source,key=lambda f:-float(source[f]['p4_93']))
    if mode=='lines':
        names=list(dict.fromkeys(gaps+[f for f in tail if int(source[f]['other'])<1500 or f in ['H7','H8','H9','H11','H3','H6','H32','H39','H40','H4','H2']]))
        fn=lines
    else:
        neural.model()
        names=list(dict.fromkeys(gaps+[f for f in tail if 'old.skip'not in old[f]and 'old.fstrong'not in old[f]]))
        fn=net
    if sys.argv[2:]:names=sys.argv[2:]
    print('total',len(names),names[:15],flush=True)
    with ThreadPoolExecutor(3) as pool:
        for _ in pool.map(fn,names):pass
