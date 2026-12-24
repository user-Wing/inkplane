"""4K residual Y experiment. PyWavelets sym8 packets with optional 4x4 phase decorrelation.

From the worktree root in an x64 MSVC prompt:
    python -m pip install --target build/residual/wavelet/deps --no-deps PyWavelets==1.10.0
    cd build/residual/wavelet
    cl /nologo /O2 /MT /EHsc /LD ../../../tools/residual/wavelet.cpp
    python ../../../tools/residual/wavelet.py
    python ../../../tools/residual/wavelet.py H3-p4-c2.wvy
The final command writes signed little-endian int16 residuals in raster order.
"""
import csv
import ctypes as ct
import json
import os
from pathlib import Path
import struct
import sys
import zlib

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'build/residual/wavelet'
LAB = ROOT.parent / 'Lab/Reports/p2-r8-1220/teacher21/rd23/av2intra93'
sys.path.insert(0, str(OUT / 'deps'))
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np
import pywt

H, W = 2160, 3840
HEAD = struct.Struct('<4sBBfI')
process = ct.CDLL(str(OUT / 'wavelet.dll')).process
process.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
                    ct.c_void_p, ct.c_int, ct.c_bool]


def transform(y, p):
    h, w = y.shape
    x = y.reshape(h//p, p, w//p, p).transpose(1, 3, 0, 2).reshape(p*p, h//p, w//p)
    bands = [x]
    while len(bands) * p*p < 256:
        bands2 = []
        for v in bands:
            low, high = pywt.dwt2(v, 'sym8', 'periodization')
            bands2.extend([low, *high])
        bands = bands2
    x = np.stack(bands).reshape(len(bands), p*p, -1)
    if p == 1:
        return x, b''
    # Pay the entire matrix in every packet, including precision loss in both paths.
    basis = np.linalg.eigh(x @ x.transpose(0, 2, 1))[1][:, :, ::-1].astype('<f2')
    return basis.astype('f').transpose(0, 2, 1) @ x, basis.tobytes()


def inverse(x, p, table, h, w):
    if p > 1:
        basis = np.frombuffer(table, '<f2').reshape(-1, p*p, p*p)
        x = basis.astype('f') @ x
    bands = x.reshape(-1, p*p, h//16, w//16)
    while len(bands) > 1:
        bands = [pywt.idwt2((bands[i], bands[i+1:i+4]), 'sym8', 'periodization')
                 for i in range(0, len(bands), 4)]
    y = bands[0].reshape(p, p, h//p, w//p).transpose(2, 0, 3, 1).reshape(h, w)
    return np.rint(y).clip(-512, 511).astype('<i2')


def quantize(x, target):
    # Bisection on a histogram approximates spatial MSE for orthogonal transforms.
    hist = np.bincount(np.rint(np.abs(x.ravel()) * 16).astype('i'))
    a = np.arange(len(hist)) / 16
    lo, hi = 0., 1024.
    for _ in range(20):
        step = (lo + hi) / 2
        q = np.floor(a / step + .25)
        error = a - (q + .25 * (q > 0)) * step
        if hist @ (error * error) < (target ** 2 - 1/12) * x.size:
            lo = step
        else:
            hi = step
    return np.float32(lo)


def encode(q, p, mode, step, table, h=H, w=W):
    buf = bytearray(2*q.size)
    n = process(q.ctypes.data, w//16, h//16, p*p, mode, ct.addressof(ct.c_char.from_buffer(buf)),
                len(buf), False)
    if n < 0:
        raise ValueError('coding failure')
    payload = table + buf[:n]
    return HEAD.pack(b'WVY1', p, mode, step, zlib.crc32(payload)) + payload


def decode(packet, h=H, w=W):
    magic, p, mode, step, crc = HEAD.unpack_from(packet)
    data = packet[HEAD.size:]
    if magic != b'WVY1' or p not in (1, 4) or mode > 5 or zlib.crc32(data) != crc:
        raise ValueError('bad packet')
    k = 256*p*p*2 if p > 1 else 0
    q = np.zeros((256//(p*p), p*p, h*w//256), '<i2')
    n = process(q.ctypes.data, w//16, h//16, p*p, mode, data[k:], len(data)-k, True)
    if n != len(data)-k:
        raise ValueError('invalid range data')
    x = (q.astype('f') + .25 * np.sign(q)) * step
    return q, inverse(x, p, data[:k], h, w)


def trial(y, p, target, name):
    x, table = transform(y, p)
    step = quantize(x, target)
    q = np.ascontiguousarray(np.trunc(x / step + .25 * np.sign(x)), dtype='<i2')
    results = []
    for mode in range(3):
        f = OUT / f'{name}-p{p}-c{mode}.wvy'
        size = f.write_bytes(encode(q, p, mode, step, table))
        restored, rec = decode(f.read_bytes())
        assert np.array_equal(q, restored)
        if mode == 0:
            ref = rec
        assert np.array_equal(ref, rec)
        rmse = np.sqrt(np.mean((y - rec)**2, dtype='d'))
        results.append(size)
    return dict(phase=p, step=step, rmse=rmse, plain=results[0],
                neighbors=results[1], conditioned=results[2], table=len(table))


def benchmark():
    with (LAB / 'compare.csv').open(encoding='utf-8-sig') as src:
        for row in csv.DictReader(src):
            name = row['frame']
            if name not in ('H3', 'H7', 'H8', 'H9', 'H11'):
                continue
            meta = json.loads((LAB / row['ipl_path']).with_suffix('.json').read_bytes())
            path = LAB / (name + ('-N120' if name == 'H8' else '-diff') + '.yuv')
            y = np.fromfile(path, '<u2', W*H).reshape(H, W).astype('f') - 512
            for p in (1, 4):
                yield dict(frame=name, target=meta['rmse_y'], p2_yuv=meta['res'],
                           **trial(y, p, meta['rmse_y'], name))


if __name__ == '__main__':
    if len(sys.argv) == 2:
        path = Path(sys.argv[1])
        decode(path.read_bytes())[1].tofile(path.with_suffix('.i16'))
    else:
        with (OUT / 'results.csv').open('w', newline='') as dst:
            for i, row in enumerate(benchmark()):
                if i == 0:
                    writer = csv.DictWriter(dst, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                dst.flush()
                print(*row.values(), flush=True)
