"""Dual-95 test on the largest of the five residuals using verified historical decode caches."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import numpy as np

from bench import cached_base, OUT, LAB, N, PLAN, RD, FF, original, samples, rows, sha, quality
from condition import train, restore
from trial import check
import entropy_bulk as entropy

FROST = RD/'tail2024/frost'
DEST = OUT.parent/'dual'
DEST.mkdir(exist_ok=True)
GPUCAND = LAB/'Reports/p2-wave-1218-1759/teacher/gpucand'
PROOF = {r['stem']:r for r in rows(FROST/'proof.csv')}
BASE = next(r for r in rows(OUT.parent/'ledger/routes378.csv') if r['frame']=='H3')


def frozen(pic, frame='H3'):
    graph = json.loads((GPUCAND/'metric.json').read_bytes())['graph']
    args = ('-f rawvideo -pixel_format yuv420p10le -video_size 3840x2160 -color_range pc '
            '-colorspace bt709 -color_primaries bt709 -color_trc iec61966-2-1 -chroma_sample_location center -i').split()
    with TemporaryDirectory(dir=DEST) as d:
        shutil.copyfile(GPUCAND/'model.json',Path(d)/'model.json')
        subprocess.run([FF,'-nostdin','-v','error','-filter_complex_threads','1',*args,'pipe:0',*args,
                        PLAN[frame]['path'],'-filter_complex',graph,'-frames:v','1','-f','null','NUL'],
                       input=pic,cwd=d,check=True)
        return json.loads((Path(d)/'vmaf.json').read_bytes())['frames'][0]['metrics']['vmaf']


def inputs(stem):
    p = (FROST/(stem+'.pkt')).read_bytes()
    y = (FROST/(stem+'.yuv')).read_bytes()
    meta = json.loads((FROST/(stem+'.json')).read_bytes())
    assert sha(p)==meta['packet']==PROOF[stem]['packet'] and sha(y)==meta['sha']==PROOF[stem]['sha']
    return p,y,meta


def probe(stem):
    p,pic,m = inputs(stem)
    src = original('H3')
    base = samples(cached_base(Path(BASE['base'])))
    dec = samples(pic)-base
    w = np.frombuffer(train(base,dec,src),'i1')
    allrows = []
    for scale, gain in ((.25,8), (0,8), (.125,-4), (.25,0), (.125,4), (.125,12), (-.125,-4),
                        (1,0),(.75,-12),(.5,-12),(.5,-24),(.25,-12),(0,-12)):
        coef = w.copy()
        y = coef[:136].reshape(4,-1)
        y[:] = np.rint(scale*y)
        y[:,12] = (y[:,12].astype('i')+gain).clip(-127,127)
        out = restore(base,dec,coef.tobytes())
        v = frozen(out)
        result = quality('H3',src,out)
        fail = check(result,ref)
        if v < 95 or result['v1'] < 95 or v < ref['frozen']-.25 or result['v1'] < ref['v1']-.25:
            fail.append('score')
        r = dict(stem=stem, scale=scale, gain=gain, frozen=v, **result, fail=fail, sha=sha(out))
        allrows.append(r)
        print(stem, scale,gain,v,result['v1'],fail,flush=True)
        if not fail:
            # Charge the 1 B outer selector, 240 B filter, 1 B entropy code and whole inner packet.
            with TemporaryDirectory(dir=DEST) as d:
                t=Path(d)
                (t/'source').write_bytes(p[-m['res']+6:])
                assert p[-m['res']:][:4]==b'IPR5'
                entropy.transcode(t,2,'source','coded')
                coded=(t/'coded').read_bytes()
                data=b'\x01'+coef.tobytes()+coded[:1]+p[:-m['res']+6]+coded[1:]
                path=DEST/(stem+'.bin')
                path.write_bytes(data)
                data=path.read_bytes()
                assert entropy.restore(t,data[241:])==p
                assert sha(restore(base,dec,data[1:241]))==r['sha']
                r.update(paid=len(data), packet=sha(data))
            break
    (DEST/(stem+'.json')).write_text(json.dumps(allrows,indent=2))


if __name__ == '__main__':
    _, pic, ref = inputs('H3-fit20im1-Q26')
    assert frozen(pic)==ref['frozen']
    ref['rim']=quality('H3',original('H3'),pic)['rim']
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(probe, ['H3-fit20im1-Q27','H3-fit22im1-Q27','H3-fit24im1-Q26','H3-fit28im1-Q26']))
