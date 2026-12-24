"""Assemble and remeasure the five selected IC93 research streams."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import entropy_bulk as entropy
from bench import FRAMES, OUT, PAIR, REF, pair, quality, samples, sha, uhd
from condition import TARGET, restore
from trial import check


def route(frame, work):
    src,base,net,_,_,ref = pair(frame)
    packets = [(b'',(PAIR/REF[frame]['ipl_path']).read_bytes())]
    for f in [TARGET/(frame+'.selected'),*TARGET.glob('q*/'+frame+'.selected')]:
        if f.exists():
            raw = f.read_bytes()
            packets.append((raw[1:241],raw[241:]))
    candidates = []
    off = len(net)+16
    for weights,p in packets:
        assert p[15:off-1] == net
        (work/'raw').write_bytes(p[off:])
        entropy.transcode(work,2,'raw','new')
        body = (work/'new').read_bytes()
        data = (b'\x01' if weights else b'\x00') + weights + body[:1] + p[:off] + body[1:]
        assert entropy.restore(work,data[len(weights)+1:]) == p
        candidates.append(data)
    path = OUT.parent/'route93'/(frame+'.pkt')
    path.write_bytes(min(candidates,key=len))
    wire = path.read_bytes()
    start = 1+240*wire[0]
    p = entropy.restore(work,wire[start:])
    assert p[15:off-1] == net and p[off-1] == 0
    dec = samples(uhd.decode(p[off:],cpu=True))-512
    pic = restore(base,dec,wire[1:start]) if wire[0] else (dec+base).clip(0,1023).tobytes()
    result = quality(frame,src,pic)
    assert 93 <= result['v1'] <= 95 and not check(result,ref)
    if not wire[0]:
        assert sha(pic)==ref['sha']
    return dict(frame=frame, q=int.from_bytes(p[5:7],'little'), baseline=ref['file']+1,
                paid=len(wire), saved=ref['file']+1-len(wire), packet=sha(wire), sha=sha(pic), **result)


if __name__ == '__main__':
    directory = OUT.parent/'route93'
    directory.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=directory) as t:
        results = [route(h,Path(t)) for h in FRAMES]
    (directory/'summary.json').write_text(json.dumps(results,indent=2))
    for r in results:
        print(r['frame'],r['paid'],r['saved'],r['v1'])
