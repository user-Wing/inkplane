"""Per-frame correction for a full UHD 10-bit 4:2:0 neural base."""
import ctypes as ct
from functools import lru_cache
import zlib

import numpy as np

from fusion import BUILD, H, LOCAL_SIZE as SIZE, W

FRAME = W * H * 3
GRIDS = (64, 32, 16)


def fit_grid(src, rec, step):
    # Repeat the last row to complete the bottom cells.
    error = (src[:W*H] - rec[:W*H]).reshape(H, W)
    padded = np.pad(error, ((0, -H % step), (0, 0)), mode="edge")
    means = padded.reshape(-1, step, W//step, step).mean((1, 3))
    return bytes([step]) + zlib.compress(means.round().clip(-48, 48).astype("i1").tobytes(), 9)


def apply_grid(raw, grid):
    if not grid or grid[0] not in GRIDS or len(raw) != FRAME:
        raise ValueError("Invalid luma grid")
    step = grid[0]
    width = W//step
    size = ((H+step-1)//step)*width
    stream = zlib.decompressobj()
    try:
        table = stream.decompress(grid[1:], size+1)
    except zlib.error as exc:
        raise ValueError("Corrupt luma grid") from exc
    if len(table) != size or not stream.eof or stream.unused_data:
        raise ValueError("Invalid luma grid length")
    cells = np.frombuffer(table, "i1").reshape(-1, width)
    if cells.min() < -48 or cells.max() > 48:
        raise ValueError("Invalid luma offset")

    # Bilinear interpolation at pixel centres. Both weights are exact binary fractions.
    def expand(x, length):
        pos = ((np.arange(length, dtype="f") + .5)/step - .5).clip(0, len(x)-1)
        i = pos.astype("i4")
        return x[i] + (pos - i.astype("f"))[:, None] * (x[(i+1).clip(max=len(x)-1)] - x[i])

    bias = expand(expand(cells.T.astype("f"), W).T, H)
    out = np.frombuffer(raw, "<i2").copy()
    y = out[:W*H].reshape(H, W)
    y[:] = (y + np.rint(bias).astype("<i2")).clip(0, 1023)
    return out.tobytes()


@lru_cache(maxsize=1)
def _correct():
    try:
        correct = ct.CDLL(str(BUILD / "ipl-hyper.dll")).correct
    except (OSError, AttributeError) as exc:
        raise RuntimeError("Local correction requires ipl-hyper.dll with correct") from exc
    correct.argtypes = (ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p)
    correct.restype = None
    return correct


def available() -> bool:
    try:
        _correct()
    except RuntimeError:
        return False
    return True


def apply(raw: bytes, side: bytes) -> bytes:
    if len(raw) != FRAME or len(side) != SIZE:
        raise ValueError("Expected a UHD yuv420p10le frame and 120 bytes of coefficients")
    dst = ct.create_string_buffer(FRAME)
    _correct()(W, H, raw, None, side, dst)
    return dst.raw


def fit(src: bytes, raw: bytes) -> bytes:
    if len(src) != FRAME or len(raw) != FRAME:
        raise ValueError("Expected two UHD yuv420p10le frames")
    coeff = ct.create_string_buffer(SIZE)
    _correct()(W, H, raw, src, coeff, None)

    def plane(data):
        return np.frombuffer(data, "<u2", count=W * H).reshape(H, W)

    gt, base, den = plane(src), plane(raw), plane(apply(raw, coeff.raw))

    # Sample off the codec grid and match the source detail energy at three scales.
    def at(v, y=0, x=0):
        return v[10+y:H-10+y:13, 10+x:W-10+x:13].ravel().astype("f")

    def band(v, k, y=0, x=0):
        return at(v, y, x) - .25 * (at(v, y-k, x) + at(v, y+k, x) + at(v, y, x-k) + at(v, y, x+k))

    def inputs(y, x):
        delta = at(den, y, x) - at(base, y, x)
        return np.stack([delta, *(band(base, j, y, x) for j in (1, 2, 4))], 1).astype("d")

    x = inputs(0, 0)
    gram, rhs = x.T @ x, x.T @ (at(gt) - at(base))
    norm, v = gram + np.eye(4) * (.001 * len(x)), rhs.copy()
    for k in (1, 2, 4):
        hi = band(base, k).astype("d")
        strength = np.linalg.norm(hi)
        if strength < 1:
            continue
        dst = np.clip(np.linalg.norm(band(gt, k)), strength * .8, strength * 1.25)
        response = x - .25 * (inputs(-k, 0) + inputs(k, 0) + inputs(0, -k) + inputs(0, k))
        g = (hi @ response) / strength
        norm += .75 * np.outer(g, g)
        v += .75 * g * (dst - strength)
    c = np.linalg.solve(norm, v).clip([0, -.3, -.2, -.1], [1, .35, .2, .1])
    # Keep predicted luma squared error within that of the decoded base.
    if c @ gram @ c > 2 * c @ rhs:
        c *= max(0, 2 * c @ rhs / max(c @ gram @ c, 1))

    a = np.frombuffer(coeff, "<i2").reshape(5, 12).astype("d")
    a[:3] *= c[0]
    for j, idx in enumerate(((2, 3), (6, 7), (8,))):
        a[:3, idx] -= 256 * c[j+1]
    # Quantize before halving the two edge classes. Both rounding steps matter.
    a = np.rint(a)
    a[0] = 0
    a[1:3] *= .5
    return np.rint(a).astype("<i2").tobytes()
