"""Persistent, serial decoder for historical R8 payloads. Run from the R8 directory."""
from contextlib import contextmanager
from types import SimpleNamespace
import json
from pathlib import Path
import sys
import tempfile
import traceback

sys.path.insert(0, str(Path.cwd()))
from read95 import read95
from teacher21.rd23.tail2024 import baseline, gain, candidates
from teacher21.rd23.tail2024.frost import combine
from teacher21.rd23.sweep44 import proof as sweep
from teacher21.rd23.joint24 import proof
from teacher21.rd23.causal1740.archive import recover

work = Path(sys.argv[1])
tempfile.tempdir = str(work)


if len(sys.argv)>2 and sys.argv[2]=='prefix':
    for h,x in json.loads((work/'input.json').read_bytes()).items():
        b,_=gain.prefix(x,95)
        (work/(h+'.net')).write_bytes(b)
    sys.exit(0)


def decode(c, family, p):
    if isinstance(family,list) and family[0]=='fit':
        from codec8 import restore, ExitStack
        pred=read95(Path(family[1]))[-3*gain.N:]
        raw=Path(family[2]).read_bytes()
        tag,n,gy,gu,gv,mode,k=gain.fmt.unpack_from(p)
        assert tag==b'IGS1' and mode==k==0
        model=c.models.setdefault('fused',restore.Restore('fused'))
        with ExitStack() as stack:
            buf,q=model.prepare(p[gain.fmt.size+n:],stack)
            pre=gain.blend(pred,gain.scale(buf[:gain.N*3],(gy,gu,gv),True),False)
        model.load(3840)
        post=model.infer(bytearray(pre),q).tobytes()
        y,w=gain.wiener.filter_frame(pred,pre,post,raw=raw)
        return w+y
    if isinstance(family,list) and family[0]=='cached':
        y=read95(Path(family[1]))[-3*gain.N:]
        c.net=SimpleNamespace(raw=lambda *args:y,apply=lambda *args:y,d=work)
        c.h=2160
        c.w=3840
        c.restore_base=baseline.Codec.restore_base.__get__(c)
        c.decode=baseline.Codec.decode.__get__(c)
        return decode(c,'protected',p)
    if family == 'archive':
        data = recover(p)
        if data[:4] == b'IPF1':
            return baseline.uhd.decode(data,4,cpu=True)
        if data[:4] == b'IVM3':
            return baseline.mixed(baseline.unpack(data),c)
        return baseline.decode(c,baseline.rice.restore(data))
    if family == 'gain':
        return gain.decode(c,p,{})
    if family == 'protected':
        k, body = p[0], p[1:]
        if k == 0:
            return decode(c,'archive',body)
        if k == 24:
            return proof.decode(c,body,{})
        if k in (12,13) or (k == 1 and body[:4]==b'MBL1'):
            return combine.extra_decode(c,p)
        if k == 1:
            if body[:4] in (b'IP8X',b'ID5X'):
                return candidates.color.unpack(c,body)
            if body[:4]==b'IGS1':
                return gain.decode(c,body,{})
            if body[:4]==b'ISM1':
                old=baseline.uhd.BUILD
                baseline.uhd.BUILD=sweep.T.parents[3]/'InkPlane-Traditional/build'
                try:
                    return candidates.smooth.decode(body)
                finally:
                    baseline.uhd.BUILD=old
            if body[:4]==b'IPT1':
                return candidates.phase.decode(c,body,{})
            if body[:4]==b'IGP1':
                return candidates.protected.decode(c,body,{})
            if body[:4]==b'IFS1':
                return candidates.strong.decode(c,body,{})
            if body[:4]==b'IFG1':
                return candidates.hybrid.decode(body,c.net,{})
            return sweep.decode(c,b'\x05'+body)
        return sweep.decode(c,p)
    raise ValueError(family)


@contextmanager
def session():
    # The fitting pass only needs the fused postfilter and a predecoded N95 base.
    if len(sys.argv)>2 and sys.argv[2]=='filter':
        state=SimpleNamespace(models={})
        try:
            yield state
        finally:
            for model in state.models.values():
                model.close()
    else:
        with baseline.Codec(2160) as c:
            yield c


with session() as codec:
    for line in sys.stdin:
        try:
            family = json.loads(line)
            y = decode(codec, family, (work/'input').read_bytes())
            (work/'decoded').write_bytes(y)
            print('OK',flush=True)
        except Exception:
            traceback.print_exc()
            print('ERROR',flush=True)
