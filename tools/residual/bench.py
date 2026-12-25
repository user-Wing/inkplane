"""4K residual study. Inputs are read-only, no current production packets are replaced."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import uhd

cv2.setNumThreads(1)
LAB = ROOT.parent / 'Lab'
R8 = LAB / 'Reports/p2-r8-1220'
RD = R8 / 'teacher21/rd23'
PAIR = RD / 'av2intra93'
OUT = ROOT / 'build/residual/transform'
OUT.mkdir(parents=True, exist_ok=True)
FRAMES = ('H3', 'H7', 'H8', 'H9', 'H11')
N = 3840 * 2160
FF = Path(os.getenv('IPL_FFMPEG', r'C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\ffmpeg.exe'))


def rows(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def samples(raw):
    return np.frombuffer(raw, '<i2')


PLAN = {r['band'] + r['rank']: r for r in rows(RD / 'plan.csv')}
REF = {r['frame']: r for r in rows(PAIR / 'compare.csv')}


def cached_base(path):
    if path.is_file():
        return path.read_bytes()[-3*N:]
    if str(R8) not in sys.path:
        sys.path.insert(0, str(R8))
    from read95 import read95
    return read95(path)[-3*N:]


def original(frame):
    x = PLAN[frame]
    raw = Path(x['path']).read_bytes()
    assert len(raw) == N * 3 and sha(raw) == x['src']
    return samples(raw)


def pair(frame):
    f = PAIR / REF[frame]['ipl_path']
    m = json.loads(f.with_suffix('.json').read_bytes())
    p = f.read_bytes()
    assert sha(p) == m['packet'] and len(p) == m['file'] == m['net'] + m['res'] + 16
    base = p[15:15 + m['net']]
    y = samples((PAIR / 'nets' / (sha(base) + '.yuv')).read_bytes())
    src = original(frame)
    d = (src - y + 512).clip(0, 1023)
    name = frame + ('-N120' if REF[frame]['nq'] == '120' else '-diff')
    assert d.tobytes() == (PAIR / (name + '.yuv')).read_bytes()
    return src, y, base, d, p[-m['res']:], m


def score(frame, pic):
    if len(pic) != 3840*2160*3 or Path(PLAN[frame]['path']).stat().st_size != len(pic):
        raise ValueError("Expected one native 3840x2160 yuv420p10le frame per input")
    raw = ('-hwaccel none -threads 1 -f rawvideo -pixel_format yuv420p10le -video_size 3840x2160 '
           '-color_range pc -colorspace bt709 -color_primaries bt709 -color_trc iec61966-2-1 '
           '-chroma_sample_location center -i').split()
    model = r'vmaf_v1.0.16_1d5h_2160\\:cambi.cambi_high_res_speedup=0'
    graph = '[0:v][1:v]libvmaf=model=version=' + model + ':n_threads=1:log_fmt=json:log_path=v.json'
    with TemporaryDirectory(dir=OUT) as t:
        subprocess.run([FF, '-nostdin', '-v', 'error', '-xerror', '-filter_complex_threads', '1',
                        '-noauto_conversion_filters', *raw, 'pipe:0', *raw, PLAN[frame]['path'],
                        '-filter_complex', graph, '-frames:v', '1', '-threads', '1', '-f', 'null', 'NUL'],
                       cwd=t, input=pic, check=True)
        obj = json.loads((Path(t) / 'v.json').read_bytes())
    assert obj['version'] == '3.2.0' and len(obj['frames']) == 1
    m = obj['frames'][0]['metrics']
    if not any('nvd_1.5_rdh_2160' in k for k in m) or 'cambi_cmxv_17_vlt_0.06' not in m:
        raise ValueError("Expected native VMAF V1 2160p metrics")
    return dict(v1=m['vmaf'], cambi=m['cambi_cmxv_17_vlt_0.06'])


def quality(frame, src, pic):
    a = src[:N].reshape(2160, 3840)
    err = (src - samples(pic)).astype('f')
    y = err[:N].reshape(a.shape)
    d = np.sqrt((y*y).reshape(45, 48, 80, 48).mean((1, 3)))
    edge = cv2.morphologyEx(a, cv2.MORPH_GRADIENT, np.ones((3, 3), 'u1'))
    curve = cv2.blur(a, (11, 11))
    seam = np.r_[np.diff(y, axis=1)[:, 479::480].ravel(), np.diff(y, axis=0)[269::270].ravel()]
    def mae(mask):
        return float(abs(y[mask]).mean()) if mask.any() else 0.
    def rms(x):
        return float(np.sqrt((x*x).mean(dtype='d')))
    rim = np.sqrt(((y*y).sum(dtype='d') - (y[176:-176, 336:-336]**2).sum(dtype='d')) / (N - 1808*3168))
    return dict(**score(frame, pic), rmse_y=rms(y), u=rms(err[N:N+N//4]), v=rms(err[N+N//4:]),
                rim=float(rim), p99=float(np.percentile(d, 99)), line=mae(edge > 80), glint=mae(a-curve > 72),
                dark=mae((curve < 128) & (edge < 14)), seam=float(abs(seam).mean()))


def reproduce(frame):
    src, y, base, d, res, m = pair(frame)
    dec = samples(uhd.decode(res, cpu=True))
    pic = (y + dec - 512).clip(0, 1023).tobytes()
    assert sha(pic) == m['sha']
    metrics = quality(frame, src, pic)
    for k, v in metrics.items():
        assert abs(m[k] - v) < 0.0001, (k, m[k], v)
    with TemporaryDirectory(dir=OUT) as t:
        f = Path(t) / 'in.yuv'
        f.write_bytes(d.tobytes())
        encoded, _ = uhd.encode(f, m['q'], 'preset2', 'cpu')
        if encoded[:4] == b'IPR5':
            encoded = encoded[6:]  # IC93 applies no R5 restoration.
    assert uhd.decode(encoded, cpu=True) == dec.tobytes()
    return dict(frame=frame, net=len(base), res=len(res), paid=m['file']+1, **metrics,
                identical=encoded == res, pixels=sha(pic), packet=m['packet'])


if __name__ == '__main__':
    assert sha(FF.read_bytes()) == json.loads((LAB/'Native4K/manifest.json').read_bytes())['ffmpeg']
    records = []
    for frame in FRAMES:
        rec = reproduce(frame)
        print(rec, flush=True)
        records.append(rec)
    (OUT/'baseline.json').write_text(json.dumps(records, indent=2))
