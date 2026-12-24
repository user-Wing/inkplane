"""Experimental 10-bit 4:2:0 transform residual payload. Requires the decoded base and frozen tables."""
import ctypes as ct
from functools import lru_cache
from struct import Struct
import numpy as np

from bench import cached_base, OUT, PLAN, FRAMES, R8, N, original, samples, sha

run = ct.CDLL(str(OUT.parent/'range.dll')).run
run.argtypes = [ct.c_int, ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int]
HEADER = Struct('<4sBB3H3I')
MODES = ('dct8', 'dct16', 'klt8', 'klt16')


def blocks(x, k):
    return x.reshape(len(x)//k, k, -1, k).transpose(0, 2, 1, 3).reshape(-1, k*k)


def train():
    # Fixed training list, excluding all works represented by the five development frames.
    excluded = {PLAN[h]['work'] for h in FRAMES}
    ids = [h for h, r in PLAN.items() if r['split'] == 'fit' and r['work'] not in excluded and h != 'H163'][:48]
    cov = {k: np.zeros((k*k, k*k)) for k in (8, 16)}
    log = []
    for h in ids:
        f = R8/'cache95-v1'/('2160-' + PLAN[h]['src'] + '.bin')
        net = cached_base(f)
        diff = (original(h)[:N]-samples(net)[:N]).clip(-512, 511).reshape(2160, 3840)
        log.append(f"{h} {PLAN[h]['src']} {sha(net)}")
        for k, c in cov.items():
            x = blocks(diff, k)[::7].astype('d')
            c += x.T @ x
    for k, c in cov.items():
        basis = np.linalg.eigh(c)[1][:, ::-1]
        np.rint(basis*16384).astype('<i2').tofile(OUT/f'klt{k}.bin')
    (OUT/'fit.txt').write_text('\n'.join(log))


@lru_cache(None)
def matrix(mode):
    k = int(mode[3:])
    if mode.startswith('klt'):
        m = np.fromfile(OUT/(mode+'.bin'), '<i2').reshape(k*k, k*k)
    else:
        i = np.arange(k)
        d = np.cos((i+.5)*np.pi/k*i[:, None])*np.sqrt(2/k)
        d[0] /= np.sqrt(2)
        m = np.rint(np.kron(d, d).T*16384)
    return m.astype('f')/16384


def forward(x, mode):
    return blocks(x, int(mode[3:])).astype('f') @ matrix(mode)


def inverse(z, q, mode, w):
    k = int(mode[3:])
    # Q14 basis and Q4 step. Sums and products fit exactly in double.
    x = (z.astype('d') @ matrix(mode).astype('d').T) * (q/16)
    return np.rint(x).clip(-512, 511).astype('<i2').reshape(-1, w//k, k, k).transpose(0, 2, 1, 3).reshape(-1)


def guide(base, k):
    x = blocks(base, k)
    spread = x.max(1)-x.min(1)
    return (spread > 12).astype('u1') + (spread > 48)


def quant(c, q):
    return np.ascontiguousarray(np.trunc(c*(16/q) + np.copysign(np.float32(.35), c)), dtype='<i2')


def stream(z, guide, cols, ctx, coded=None):
    buf = np.empty(z.size*3+16, 'u1') if coded is None else np.frombuffer(coded, 'u1')
    n = run(int(coded is not None), z.ctypes.data, *z.shape, cols, guide.ctypes.data, ctx, buf.ctypes.data, len(buf))
    if n < 0 or (coded is not None and n != len(buf)):
        raise ValueError("Invalid range stream")
    return buf[:n].tobytes() if coded is None else z


def planes(x):
    return x[:N].reshape(2160, 3840), x[N:N+N//4].reshape(1080, 1920), x[N+N//4:].reshape(1080, 1920)


def encode_plane(c, mode, q, base, ctx):
    k = int(mode[3:])
    z = quant(c, q)
    return stream(z, guide(base, k), base.shape[1]//k, ctx)


def pack(mode, ctx, qs, parts):
    return HEADER.pack(b'TRX1', MODES.index(mode), ctx, *qs, *map(len, parts)) + b''.join(parts)


def decode(packet, base):
    magic, idx, ctx, *args = HEADER.unpack_from(packet)
    if magic != b'TRX1' or idx >= len(MODES) or ctx > 3 or not min(args[:3]) or sum(args[3:])+HEADER.size != len(packet):
        raise ValueError("Invalid transform payload")
    start = HEADER.size
    result = []
    for i, b in enumerate(planes(base)):
        mode = MODES[idx] if i == 0 else 'dct8'
        k = int(mode[3:])
        end = start + args[i+3]
        z = np.zeros((b.size//(k*k), k*k), '<i2')
        stream(z, guide(b, k), b.shape[1]//k, ctx, packet[start:end])
        result.append(inverse(z, args[i], mode, b.shape[1]))
        start = end
    return (base+np.concatenate(result)).clip(0, 1023).tobytes()


if __name__ == '__main__':
    train()
