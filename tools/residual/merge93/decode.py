"""Decode a selection independently of source, measure V1 only after decoding."""
from .repack import *
from teacher21.rd23 import legacy,packet
from teacher21.rd23.common import score,scoring,checkpoint
from teacher21.rd23.shape93 import core
from teacher21.rd23.split4 import mix
from codec8 import Codec,uhd
from time import perf_counter

def decode(b,codec):
    tag,p=unwrap(b)
    if tag in (0,2):return codec.decode(legacy.restore(p))
    if tag==1:return packet.decode(p,codec.net)[0]
    if tag==3:return uhd.decode(p,4,cpu=True)
    if tag==4:return mix.restore(p)
    if tag==5:return core.decode(p)
    if tag==6:
        from teacher21.rd23.planes93 import run,prepare
        return run.decode(p,lambda b:prepare.gain.netpic(codec.net,b))
    raise ValueError("Unsupported validation mode")

def run():
    output=M/"validation";output.mkdir(exist_ok=True)
    scoring(output)
    uhd.BUILD=HOME/'build';packet.tool=uhd.BUILD/'ipl-pipe.exe'
    rows=read(A/'packets.csv')
    frames=read(A/'frames.csv')
    selected={r['frame']for r in frames if r['baseline']!=r['method']or r['actual_method']!=r['method']}
    selected.update('H1 H2 H3 H4 H7 H8 H9 H10 H11 H73 H90'.split())
    rows=[r for r in rows if r['frame']in selected or 'all'in sys.argv]
    rows.sort(key=lambda r:(r['frame']not in ('H4','H10','H1','H3','H101','H73','H2'),r['side']=='lo'))
    start=perf_counter()
    print(len(rows),flush=True)
    proofs=[]
    with Codec(2160)as c:
        mix.neural.model=lambda:c.net
        for i,r in enumerate(rows):
            f=r['frame'];path=A/'selected'/(f+'-'+r['side']+'.pkt')
            b=path.read_bytes()
            assert sha(b)==r['wire']
            proof=output/(r['wire']+'.json')
            if not proof.exists():
                y=decode(b,c)
                h=sha(y);assert h==r['pixels'],(f,r['method'],h,r['pixels'])
                p=output/(h+'.yuv');p.write_bytes(y)
                try:v=score(plan[f],p,h)['v1']
                finally:p.unlink()
                assert abs(v-float(r['v1']))<.00001,(f,v,r['v1'])
                checkpoint(proof,dict(frame=f,side=r['side'],method=r['method'],wire=r['wire'],pixels=h,v1=v))
            z=get(proof);assert z['pixels']==r['pixels']and z['wire']==r['wire']
            proofs.append(z)
            print(i+1,f,r['side'],r['method'],z['v1'],round(perf_counter()-start,1),flush=True)
    save(A/'decoded.csv',proofs)
if __name__=='__main__':run()
