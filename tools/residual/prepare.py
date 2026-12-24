"""Warm encoder-side primary reconstruction. Selected streams are cold-decoded separately."""
from tempfile import TemporaryDirectory
from pathlib import Path
import json
import sys
import time

from hundred import D, R8, TOP, PLAN, ROUTES, sha, save, decoder, N
from models import restore
from primary import P, FAR, HEAD
from near import NEAR


def prepare(work,h,tmp,read):
    f=work/h
    dst=f.with_suffix('.ready')
    if dst.exists() or not f.with_suffix('.json').exists():
        return
    row=json.loads(f.with_suffix('.json').read_bytes())
    packet=f.with_suffix('.pkt').read_bytes()
    assert sha(packet)==row['wire']
    raw=restore(tmp,packet)
    pic=f.with_suffix('.yuv')
    if work==NEAR:
        assert sha(raw[1:])==row['raw']
        if pic.is_file():
            y=pic.read_bytes()
        elif 'cached' in sys.argv:
            net=R8/'cache95-v1'/('2160-'+PLAN[h]['src']+'.bin')
            if row['tag'] in (1,12) and ROUTES[h]['base']:
                net=Path(ROUTES[h]['base'])
            y=read(['cached',str(net)],raw)
            if sha(y)!=row['sha']:
                print('needs cold decode',h)
                return
        else:
            y=read('protected',raw)
        assert sha(y)==row['sha'],(work,h,sha(y),row['sha'])
        family='protected'
    else:
        assert sha(raw)==row['raw']
        net=R8/'cache95-v1'/('2160-'+PLAN[h]['src']+'.bin')
        data=read(['fit',str(net),PLAN[h]['path']],raw)
        params,y=data[:114],data[114:]
        start=1+HEAD.size+row['net']
        packet=packet[:12]+bytes([1,len(params)])+packet[14:start]+params+packet[start:]
        assert restore(tmp,packet)==raw[:11]+bytes([1,len(params)])+raw[13:start-1]+params+raw[start-1:]
        family='gain'
    assert len(y)==N*3
    pic.write_bytes(y)
    f.with_suffix('.inner').write_bytes(packet)
    save(dst,dict(frame=h,sha=sha(y),wire=sha(packet),file=len(packet),family=family))


if __name__=='__main__':
    modes={'near':NEAR,'primary':P,'far':FAR,'cached':NEAR}
    start=time.monotonic()
    args=[] if 'near' in sys.argv else ['filter']
    with decoder(*args) as read, TemporaryDirectory(dir=D) as tmp:
        for i,h in enumerate(TOP):
            for name in sys.argv[1:]:
                prepare(modes[name],h,Path(tmp),read)
            print(i,h,round(time.monotonic()-start,1))
