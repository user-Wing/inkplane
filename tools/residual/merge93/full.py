from .fresh import *
def process(f):
    pts=load(f,'lines')
    seed=round(math.exp(.06781*old[f]['aom'][1]['q']+2.365))
    while (q:=choose(pts,min(350,seed),1,512,12))is not None:
        space();pkt=rotate.encode(raw(plan[f]),q)
        pts.append(measure(f,'lines',q,pkt,uhd.decode(pkt,4,cpu=True)))
    if not bracket(pts):print('NO_BRACKET',f,flush=True)
if __name__=='__main__':
    setup()
    names=sorted(old,key=lambda f:-float(source[f]['p4_93']))
    with ThreadPoolExecutor(5) as pool:list(pool.map(process,names))
    print('complete',len(names))
