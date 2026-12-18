"""Fit and invert the signalled local chroma lift on a 4K frame."""
import zlib

import numpy as np


def planes(data, w=3840, h=2160):
    x = np.frombuffer(data, '<u2')
    y = x[:w * h].reshape(h // 2, 2, w // 2, 2).transpose(1, 3, 0, 2).reshape(4, h // 2, w // 2)
    return np.concatenate([y, x[w * h:].reshape(2, h // 2, w // 2)])


def yuv(x):
    c, h, w = x.shape
    return x[:4].reshape(2, 2, h, w).transpose(2, 0, 3, 1).tobytes() + x[4:].tobytes()


def features(y, r):
    h, w = y.shape
    xg = (np.arange(w, dtype='i4') * 2 + 1 - w) * 64 // w
    yg = ((np.arange(h, dtype='i4') * 2 + 1 - h) * 64 // h)[:, None]
    a = np.pad(y, r, mode='edge')
    for d in (1, 3, 6):
        if d > r:
            break
        x = a[r:r + h, r + d:r + d + w] - a[r:r + h, r - d:r - d + w]
        v = a[r + d:r + d + h, r:r + w] - a[r - d:r - d + h, r:r + w]
        yield (x * 64)
        yield (v * 64)
        yield (x * xg)
        yield (v * yg)
        yield ((a[r:r + h, r + d:r + d + w] + a[r:r + h, r - d:r - d + w] + a[r + d:r + d + h, r:r + w] + a[r - d:r - d + h, r:r + w] - 4 * y) * 32)


def gradients(a):
    return np.stack([a[1::3, 1::3] - a[1::3, 0::3], a[1::3, 1::3] - a[0::3, 1::3]]).reshape(-1)


def train(im, r):
    y = (im[:4].sum(0, dtype='i4') + 2) // 4
    g = np.stack([gradients(p) for p in features(y, r)], axis=1).astype('f') / 64
    d = np.stack([gradients(p) for p in im[4:]], axis=1).astype('f')
    cov = g.T @ g
    a = np.linalg.solve(cov + np.eye(len(cov)) * len(g) * 0.75, g.T @ d)
    a = np.rint(a * 128).clip(-127, 127).astype('i1')
    before = (d * d).sum(0, dtype='d')
    ratio = ((d - g @ (a.astype('f') / 128)) ** 2).sum(0, dtype='d') / np.maximum(before, 1)
    ratio[before == 0] = 1.0
    return (a, ratio)


def read(f):
    return planes(f.read_bytes()).astype('i4')


def bias(im, r, coef):
    y = (im[:4].sum(0, dtype='i4') + 2) // 4
    uv = np.zeros((2, *y.shape), 'i4')
    for col, p in zip(coef, features(y, r), strict=True):
        for k, v in enumerate(col.astype('i4')):
            if v:
                uv[k] += p * v
    return (uv + 4096 >> 13).clip(-160, 160)


def gain(g):

    def expand(x):
        i = np.arange(x.shape[-1] * 64, dtype='i4')
        t = i % 64
        l = ((i - 8) // 64).clip(0, x.shape[-1] - 1)
        h = ((i + 8) // 64).clip(0, x.shape[-1] - 1)
        a = (t + 8) % 64
        return x[..., l] * (16 - a) + x[..., h] * a
    return expand(expand(g.astype('i4')).T).T[:1080]


def choose(im, p):
    a = im[4:]

    def grad(y):
        return [np.diff(y, axis=i, prepend=y[:, :, :1] if i == 2 else y[:, :1]) for i in (1, 2)]

    def dist(y):
        se = sum((x * x for x in grad(y))).sum(0)
        return np.pad(se, ((0, 8), (0, 0))).reshape(17, 64, 30, 64).sum((1, 3))
    vals = np.stack([dist(a), dist(a - (p + 1) // 2), dist(a - p)])
    return np.argmin(vals, axis=0).astype('u1')


def apply(im, p, g, sign):
    if g is not None:
        p = p * gain(g) + 256 >> 9
    im[4:] = (im[4:] + sign * p).clip(0, 1023)
    return yuv(im.astype('<u2'))


def prepare(src, dst, r=3, local=True, gate=True):
    im = read(src)
    a, ratio = train(im, r)
    if gate and np.mean(ratio) >= 0.9:
        return b''
    p = bias(im, r, a)
    g = choose(im, p) if local else None
    head = bytes([r]) + a.tobytes()
    if local:
        blob = zlib.compress(g.tobytes(), 9)
        head += len(blob).to_bytes(2, 'little') + blob
    dst.write_bytes(apply(im, p, g, -1))
    return (b'ILG8' if local else b'ILF8') + head


def inspect_packet(p):
    if p[:4] not in (b'ILG8', b'ILF8'):
        return (p, 0, None, None)
    if len(p) < 5 or p[4] not in (1, 3, 6):
        raise ValueError('Invalid filter radius')
    r = p[4]
    count = {1: 5, 3: 10, 6: 15}[r]
    n = 5 + 2 * count
    a = np.frombuffer(p, 'i1', 2 * count, 5).reshape(count, 2)
    g = None
    if p[:4] == b'ILG8':
        size = int.from_bytes(p[n:n + 2], 'little')
        stream = zlib.decompressobj()
        try:
            raw = stream.decompress(p[n + 2:n + 2 + size], 511)
        except zlib.error as exc:
            raise ValueError('Damaged chroma mask') from exc
        if len(raw) != 510 or not stream.eof or stream.unused_data:
            raise ValueError('Invalid chroma mask')
        g = np.frombuffer(raw, 'u1').reshape(17, 30)
        if g.max() > 2:
            raise ValueError('Invalid chroma mask')
        n += 2 + size
    return (p[n:], r, a, g)
