"""Content probes on native 10-bit samples, before I1 candidate pruning."""
import numpy as np


def fit_fields(y, u, v, q):
    """Screen native 32x32/16x16 tiles before the fast hybrid search."""
    counts = []
    fitted = []
    for a, n in ((y, 32), (u, 16), (v, 16)):
        h, w = a.shape
        src = np.pad(a, ((0, -h % n), (0, -w % n)), mode="edge")
        rows, cols = src.shape[0]//n, src.shape[1]//n
        blocks = src.reshape(rows, n, cols, n).transpose(0, 2, 1, 3).reshape(-1, n*n)
        x, z = np.meshgrid(np.linspace(-1, 1, n, dtype="f"), np.linspace(-1, 1, n, dtype="f"))
        basis = np.stack((np.ones_like(x), x, z, x*x, x*z, z*z), -1).reshape(-1, 6)
        remaining = np.arange(len(blocks))
        hits = []
        for degree in (1, 3, 6):
            design = basis[:, :degree].copy()
            samples = blocks[remaining].astype("f")
            fit = (samples @ np.linalg.pinv(design).T) @ design.T
            fit = np.rint(fit).clip(0, 1023)
            err = fit - samples
            # Reject a whole block if even a single stroke exceeds the peak budget.
            ok = ((np.max(abs(err), axis=1) <= min(18, max(2, (q+4)//5))) &
                  (np.mean(err*err, axis=1) <= min(3.5, .42+.056*q)**2))
            blocks[remaining[ok]] = fit[ok]
            hits.append(int(ok.sum()))
            remaining = remaining[~ok]
        counts.append(hits + [len(remaining)])
        fitted.append(blocks.reshape(rows, cols, n, n).transpose(0, 2, 1, 3).reshape(src.shape)[:h, :w])
    return b"".join(a.astype("<i2", copy=False).tobytes() for a in fitted), counts


def analyze(y, u, v):
    y, u, v = (a.astype("i2", copy=False) for a in (y, u, v))
    interior = y[64:-64, 64:-64]
    a = interior[8:-8:4, 8:-8:4]
    h, w = a.shape
    def delta(step):
        return np.maximum(np.abs(interior[8:8+h*4:4, 8+step:8+step+w*4:4] - a),
                          np.abs(interior[8+step:8+step+h*4:4, 8:8+w*4:4] - a))
    near, mid, far = (delta(k) for k in (1, 4, 8))
    p, m, f = (float(np.percentile(x, 99.9)) for x in (near, mid, far))
    chroma = np.maximum(np.abs(u[::4, ::4]-512), np.abs(v[::4, ::4]-512))
    background, color = np.percentile(chroma, (90, 99.9))
    # Gradual edges across several pixels, with a veto for thin strokes or high contrast.
    black = (a < 64).mean()
    diffuse = (black < .15 and p <= 22 and 40 <= m <= 85 and f >= 4*p and
               (near > 60).mean() < .00001 and (mid > 140).mean() < .00005 and
               near.mean() >= 1.5 and background > 64)
    if diffuse:
        diffuse = all((np.abs(np.diff(c[32:-32, 32:-32], axis=d)) > 32).mean() < .0005
                      for c in (u, v) for d in (0, 1))
    # Look for texture between contours, not the contrast of the contours themselves.
    tiles = near[:h//12*12, :w//12*12].reshape(h//12, 12, w//12, 12)
    texture = ((tiles.max((1, 3)) < 60) & (tiles.mean((1, 3)) >= 4)).mean()
    mixed = (tiles.mean((1, 3)) < 1).mean() > .5 and (tiles.max((1, 3)) > 80).mean() > .04
    sparse = background < 64 and color > 110
    edge_color = False
    if sparse:
        tiles, sharp = _chroma_tiles(y, np.stack((u, v)))
        colored = (abs(tiles-512).max(0) > 75).sum((2, 3))
        edge_color = 3*colored[sharp].sum() > colored.sum()
    return dict(diffuse=bool(diffuse), shadow=bool(black > .35),
                sparse_color=bool(sparse), edge_color=bool(edge_color),
                texture=bool(texture > .2 or (texture > .02 and mixed)), texture_area=float(texture),
                near=p, mid=m, far=f, uv90=float(background), uv999=float(color))


def _chroma_tiles(y, uv):
    a = uv.reshape(2, 270, 4, 480, 4).transpose(0, 1, 3, 2, 4)
    sharp = (np.ptp(y.reshape(270, 8, 480, 8), axis=(1, 3)) > 48) | (np.ptp(a, axis=(3, 4)).max(0) > 32)
    return a, sharp


def sample_chroma(raw):
    """Keep the color near boundaries, share four chroma samples elsewhere."""
    pixels = np.frombuffer(raw, "<i2")
    y = pixels[:3840*2160].reshape(2160, 3840)
    uv = pixels[3840*2160:].reshape(2, 1080, 1920)
    a, sharp = _chroma_tiles(y, uv)
    # Average along the least varying direction, shared by both color planes.
    square = a.reshape(2, 270, 480, 2, 2, 2, 2)
    square = np.repeat(np.repeat((square.sum((4, 6), keepdims=True)+2)//4, 2, 4), 2, 6)
    blocks = (np.broadcast_to((a.sum(3, keepdims=True)+2)//4, a.shape),
              square.reshape(a.shape), np.broadcast_to((a.sum(4, keepdims=True)+2)//4, a.shape))
    choice = np.argmin([np.square(b-a, dtype="i4").sum((0, 3, 4)) for b in blocks], 0)
    selected = a.copy()
    for i, b in enumerate(blocks):
        m = (choice == i) & ~sharp
        selected[:, m] = b[:, m]
    counts = np.bincount(choice[~sharp], minlength=3).tolist()
    return y.tobytes() + selected.transpose(0, 1, 3, 2, 4).tobytes(), counts


def _quadratic(a, size):
    t = np.linspace(-1, 1, size, dtype="f")
    x, y = np.meshgrid(t, t)
    basis = np.stack([np.ones_like(x), x, y, x*x, x*y, y*y], -1).reshape(-1, 6)
    fit = np.linalg.pinv(basis)
    weights = (1-abs(x))*(1-abs(y))*((size-1)/(size-2))**2
    # Overlap adjacent fields by half a tile to avoid a seam at low luma.
    src = np.pad(a.astype("f"), size, mode="edge")
    dst = np.zeros_like(src)
    for j in (0, size//2):
        for i in (0, size//2):
            h, w = (src.shape[0]-j)//size, (src.shape[1]-i)//size
            box = np.s_[j:j+h*size, i:i+w*size]
            tiles = src[box].reshape(h, size, w, size).transpose(0, 2, 1, 3)
            coeff = tiles.reshape(h*w, -1) @ fit.T
            field = (coeff @ basis.T).reshape(h, w, size, size)
            dst[box] += (field*weights).transpose(0, 2, 1, 3).reshape(h*size, w*size)
    return dst[size:-size, size:-size]


def shadow_field(y, uv, contrast):
    fade = np.clip((64-y.astype("f"))/25.6, 0, 1)*np.clip((48-contrast.astype("f"))/32, 0, 1)
    for _ in range(2):
        padded = np.pad(fade, ((4, 4), (0, 0)), mode="reflect")
        fade = (sum(padded[i:i+len(fade)] for i in range(9))/9).T
    half = fade.reshape(1080, 2, 1920, 2).mean((1, 3))
    out = []
    for a, size, weight in ((y, 160, fade), (uv[0], 80, half), (uv[1], 80, half)):
        delta = _quadratic(a, size)-a
        alpha = weight*np.clip((32-abs(delta))/16, 0, 1)
        out.append(np.rint(a+delta*alpha).clip(0, 1023).astype("<i2").tobytes())
    return b"".join(out)
