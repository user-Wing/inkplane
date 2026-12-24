"""Cold H3 decode + aggregate actual bytes. Leave all original packets untouched."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from bench import LAB, ROOT, OUT, R8, RD, FF, original, quality, rows, sha
from dual import DEST, frozen
from sparse import decode
from trial import check

B = OUT.parent
# The archive depends on its own build and uses module names also used in the tree.
COLD = """
from teacher21.rd23.tail2024 import gain, baseline
from teacher21.rd23.causal1740.archive import recover
from pathlib import Path
import sys
p=Path(sys.argv[1]).read_bytes()
with gain.Codec(2160) as c:
    if p[:4]==b'IGS1':
        pic=gain.decode(c,p,{})
    else:
        pic=baseline.decode(c,baseline.rice.restore(recover(p)))
Path(sys.argv[2]).write_bytes(pic)
"""


def cold(packet):
    wave = LAB/'Reports/p2-wave-1218-1759'
    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join(map(str, (ROOT.parent/'InkPlane-Merge/build/image-env/Lib/site-packages',
                                                  wave/'.train/Lib/site-packages', wave/'teacher/numbered/exp')))
    env['PATH'] = str(FF.parent) + os.pathsep + env['PATH']
    with TemporaryDirectory(dir=DEST) as tmp:
        file = Path(tmp)/'input'
        pic = Path(tmp)/'output'
        file.write_bytes(packet)
        subprocess.run([sys.executable,'-B','-c',COLD,file,pic],cwd=R8,env=env,check=True)
        return pic.read_bytes()


def route(name, sample, result):
    d = B/'entropy'/(name+'-2')
    old = rows(B/'ledger'/(name+'.csv'))
    history = rows(d/'results.csv')
    assert len(history) == len(old) == (1000 if name=='causal1000' else 999)
    proof = {r['frame']:r for r in rows(d/'clean-proof.csv')}
    report = []
    for initial, repacked in zip(old, history):
        h = initial['frame']
        path = d/(h+'.pkt')
        assert initial['packet'] == repacked['packet'] == proof[h]['restored']
        assert repacked['new'] == proof[h]['wire'] == sha(path.read_bytes())
        assert path.stat().st_size == int(repacked['routed'])
        if h == 'H3':
            prior = Path(initial['path']).read_bytes()
            if name == 'protected999':
                prior = prior[1:]
                expected = next(r['protected_pixels'] for r in rows(RD/'joint24/ledger999.csv') if r['frame']==h)
            else:
                expected = json.loads((RD/'sweep44/refs/H3.json').read_bytes())['sha']
            pix = cold(prior)
            assert sha(pix)==expected
            ref = quality(h, original(h), pix)
            fail = check(result, ref)
            if result['frozen'] < max(95, frozen(pix)-.25) or result['v1'] < max(95,ref['v1']-.25):
                fail.append('score')
            print(name, 'H3', 'failed checks', fail, flush=True)
            if not fail and sample.stat().st_size < path.stat().st_size:
                path = sample
        report.append(dict(frame=h, p4=int(initial['p4']), original=int(initial['file']),
                           reversible=int(repacked['routed']), paid=path.stat().st_size,
                           path=path.relative_to(B).as_posix(), packet=sha(path.read_bytes())))
    with (B/(name+'.csv')).open('w', newline='') as dest:
        w = csv.DictWriter(dest, fieldnames=report[0])
        w.writeheader()
        w.writerows(report)
    p4,old,repacked,paid = (sum(r[k] for r in report) for k in ('p4','original','reversible','paid'))
    print(name, len(report), p4, old, repacked, paid, paid/p4, paid-44*p4//100, flush=True)


if __name__ == '__main__':
    sample = min(DEST.glob('*.spr'),key=lambda f:f.stat().st_size)
    with TemporaryDirectory(dir=DEST) as tmp:
        pic = decode(sample.read_bytes(),Path(tmp),cold)
    result = dict(sha=sha(pic),frozen=frozen(pic),**quality('H3',original('H3'),pic))
    assert any(r['sha']==result['sha'] and r['packet']==sha(sample.read_bytes()) and not r['fail']
               for r in json.loads((DEST/(sample.stem+'-sparse.json')).read_bytes()))
    print(result,flush=True)
    (DEST/'verified.json').write_text(json.dumps(result,indent=2))
    for name in ['causal1000','protected999']:
        route(name,sample,result)
