"""Native component grids. SDR sRGB / D65, full range, centred chroma."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

GRIDS = {"yuv400": None, "yuv420": (2, 2), "yuv422": (2, 1), "yuv444": (1, 1)}
DEPTHS = (8, 10, 12, 14, 16)

# Ebner and Fairchild, IPT (1998). P and T are signed, encoded over [-1, 1].
XYZ = np.array([[.4124564, .3575761, .1804375], [.2126729, .7151522, .0721750],
                [.0193339, .1191920, .9503041]], np.float32)
LMS = np.array([[.4002, .7075, -.0807], [-.2280, 1.15, .0612], [0, 0, .9184]], np.float32) @ XYZ
IPT = np.array([[.4, .4, .2], [4.455, -4.851, .396], [.8056, .3572, -1.1628]], np.float32)
LMS_INV, IPT_INV = np.linalg.inv(LMS), np.linalg.inv(IPT)


def shapes(w, h, fmt):
    grid = GRIDS[fmt]
    if not grid:
        return [(h, w)]
    sx, sy = grid
    return [(h, w)] + [((h+sy-1)//sy, (w+sx-1)//sx)] * 2


def dtype(bits):
    return np.dtype("u1" if bits == 8 else "<u2")


def read_planes(file, w, h, fmt, bits):
    planes = []
    for rows, cols in shapes(w, h, fmt):
        p = np.fromfile(file, dtype(bits), rows*cols).reshape(rows, cols)
        if p.max() >= 1 << bits:
            raise ValueError("Component exceeds declared bit depth")
        planes.append(p)
    return planes


def write_planes(file, planes):
    for p in planes:
        p.tofile(file)


def _down(a, axis):
    v = a.swapaxes(axis, 0)
    if v.shape[0] % 2:
        v = np.concatenate((v, v[-1:]))
    return ((v[::2] + v[1::2]) * .5).swapaxes(axis, 0)


def _up(a, axis, size):
    v = a.swapaxes(axis, 0)
    rows = np.repeat(v, 2, axis=0)
    rows[1:-1:2] += .25 * (v[1:] - v[:-1])
    rows[2::2] += .25 * (v[:-1] - v[1:])
    return rows[:size].swapaxes(axis, 0)


def _linear_table():
    c = np.arange(65536, dtype=np.float32) / 65535
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


_LINEAR = _linear_table()


def parallel_rgb(rgb, fmt, bits, space):
    h, w = rgb.shape[:2]
    if h*w < 512*1024:
        return from_rgb(rgb, fmt, bits, space)
    # Even stripe boundaries keep every chroma pair on the same worker.
    rows = max(16, (65536//w) & ~1)
    out = [np.empty(shape, dtype(bits)) for shape in shapes(w, h, fmt)]

    def convert(y):
        planes = from_rgb(rgb[y:y+rows], fmt, bits, space)
        for i, plane in enumerate(planes):
            top = y//2 if i and fmt == "yuv420" else y
            out[i][top:top+len(plane)] = plane

    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(convert, range(0, h, rows)))
    return out


def from_rgb(rgb, fmt, bits, space):
    if space == "ipt":
        c = _LINEAR[rgb]
        lms = c @ LMS.T
        ipt = (lms ** .43) @ IPT.T
        y, u, v = ipt[..., 0], ipt[..., 1] / 2, ipt[..., 2] / 2
    else:
        c = rgb.astype(np.float32) / 65535
        r, g, b = c[..., 0], c[..., 1], c[..., 2]
        y = .2126*r + .7152*g + .0722*b
        u, v = (b-y)/1.8556, (r-y)/1.5748
    limit = (1 << bits) - 1

    def quant(a, bias):
        return np.rint(a * limit + bias).clip(0, limit).astype(dtype(bits))

    planes = [quant(y, 0)]
    if GRIDS[fmt]:
        sx, sy = GRIDS[fmt]
        for x in (u, v):
            if sx == 2:
                x = _down(x, 1)
            if sy == 2:
                x = _down(x, 0)
            planes.append(quant(x, 1 << (bits-1)))
    return planes


def to_rgb(planes, fmt, bits, space):
    limit = (1 << bits) - 1
    y = planes[0].astype(np.float32) / limit
    h, w = y.shape
    uv = []
    for p in planes[1:]:
        x = (p.astype(np.float32) - (1 << (bits-1))) / limit
        if x.shape[1] != w:
            x = _up(x, 1, w)
        if x.shape[0] != h:
            x = _up(x, 0, h)
        uv.append(x)
    u, v = uv or (np.zeros_like(y), np.zeros_like(y))
    if space == "ipt":
        t = np.stack([y, 2*u, 2*v], axis=-1) @ IPT_INV.T
        linear = ((np.sign(t) * np.abs(t) ** (1/.43)) @ LMS_INV.T).clip(0, 1)
        c = np.where(linear <= .0031308, 12.92*linear, 1.055*linear**(1/2.4) - .055)
    else:
        r, b = y + 1.5748*v, y + 1.8556*u
        c = np.stack([r, (y - .2126*r - .0722*b)/.7152, b], axis=-1)
    if fmt == "yuv400":
        c = c.mean(axis=2, keepdims=True).repeat(3, axis=2)
    return np.rint(c * 65535).clip(0, 65535).astype("<u2")


def ipt420(src, dst, w, h, inverse=False):
    """IPT specialization for the tuned IPJ1/IPJ2 restoration filter."""
    if inverse:
        with src.open("rb") as f:
            planes = read_planes(f, w, h, "yuv420", 10)
        to_rgb(planes, "yuv420", 10, "ipt").tofile(dst)
    else:
        rgb = np.fromfile(src, "<u2").reshape(h, w, 3)
        with dst.open("wb") as f:
            write_planes(f, from_rgb(rgb, "yuv420", 10, "ipt"))
