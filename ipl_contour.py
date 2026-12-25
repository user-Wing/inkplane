"""IPJ5 contour correction from normal direction, phase and local color edges."""
import zlib
import numpy as np

TAG = b"\x81"
SIZE = 6 * 47


def _features(pixels, reference=None):
    a = np.frombuffer(pixels, "<i2")
    y = a[:3840*2160].reshape(2160, 3840)
    uv = a[y.size:].reshape(2, 1080, 1920)
    p = np.pad(y, 8, mode="edge")
    def span(op):
        h = op(p[:, 7:-9], op(p[:, 8:-8], p[:, 9:-7]))
        return op(h[7:-9], op(h[8:-8], h[9:-7]))
    r, c = np.nonzero(span(np.maximum)-span(np.minimum) > 46)
    if reference is not None:
        step = max(1, (len(r)+349999)//350000)
        r, c = r[::step], c[::step]
    # A summed area table supplies three local scales without filtering the raster.
    integral = np.pad(p, ((1, 0), (1, 0))).cumsum(0, dtype="i8").cumsum(1)
    for start in range(0, len(r), 400000):
        i, j = r[start:start+400000], c[start:start+400000]
        b, d = i+8, j+8
        center = y[i, j]
        def mean(k):
            n = (2*k+1)**2
            return ((integral[b+k+1, d+k+1]-integral[b-k, d+k+1]-integral[b+k+1, d-k]
                     + integral[b-k, d-k]+n//2)//n).astype("i2")
        dx = p[b-1, d+1] + 2*p[b, d+1] + p[b+1, d+1] - p[b-1, d-1] - 2*p[b, d-1] - p[b+1, d-1]
        dy = p[b+1, d-1] + 2*p[b+1, d] + p[b+1, d+1] - p[b-1, d-1] - 2*p[b-1, d] - p[b-1, d+1]
        horizontal = abs(dx) >= abs(dy)
        sx, sy = np.where(dx < 0, -1, 1), np.where(dy < 0, -1, 1)
        def delta(u, v):
            return p[b+sy*np.where(horizontal, v, u), d+sx*np.where(horizontal, u, v)]-center
        curve = center-mean(2)
        group = 3*(center//512)+(curve > 10).astype("i2")-(curve < -10)+1
        cols = [delta(u, v) for u in range(-2, 3) for v in range(-2, 3) if u or v]
        cols.extend(delta(u, 0).clip(-32, 32) for u in (-3, -2, -1, 1, 2, 3))
        cols.extend([curve.clip(-24, 24), np.full_like(center, 32), (center-512)//8])
        for plane in uv:
            chroma = np.pad(plane, 2, mode="edge")
            u, v = i//2+2, j//2+2
            f, g = u+2*(i%2)-1, v+2*(j%2)-1
            sample = (9*chroma[u, v]+3*(chroma[f, v]+chroma[u, g])+chroma[f, g]+8)//16
            local = (chroma[u-2, v]+chroma[u+2, v]+chroma[u, v-2]+chroma[u, v+2]+2)//4
            cols.extend([(sample-512)//8, sample-local])
        phase = np.where(horizontal, (2*(j%2)-1)*np.sign(dx), (2*(i%2)-1)*np.sign(dy))
        mag = abs(cols[14]-cols[9])
        cols.extend([phase*32, phase*mag, mag, center-mean(4), center-mean(8),
                     (cols[14]+cols[9]).clip(-20, 20), cols[14].clip(-90, 90), cols[9].clip(-90, 90),
                     cols[12].clip(-64, 64), cols[11].clip(-64, 64)])
        yield i, j, group, np.stack(cols, axis=1).astype("i2"), center


def fit(pixels, source, line):
    y = np.frombuffer(source, "<i2", 3840*2160).reshape(2160, 3840)
    weights = np.zeros((6, 47), "i1")
    for r, c, group, x, center in _features(pixels, source):
        target = (y[r, c]-center).astype("f")
        for k in range(6):
            m = group == k
            if not m.any():
                continue
            a, b = x[m].astype("f"), target[m]
            priority = .01 + .99*line[r[m], c[m]].astype("f")
            robust = priority
            for _ in range(5):
                mat = a.T*robust
                gram = mat@a + np.eye(47)*max(1500, len(a)*2)
                rhs = mat@b
                pred = np.linalg.solve(gram, rhs)
                robust = priority/np.maximum(1, abs(a@pred-b)/2)
            v = np.rint(pred*128).clip(-127, 127)
            for _ in range(4):
                for j in range(len(v)):
                    v[j] = np.clip(v[j]+round((128*rhs[j]-gram[j]@v)/gram[j, j]), -127, 127)
            weights[k] = v
    return TAG + zlib.compress(weights.tobytes(), 9)


def apply(pixels, side):
    decoder = zlib.decompressobj()
    try:
        raw = decoder.decompress(side[1:], SIZE+1)
    except zlib.error as exc:
        raise ValueError("Invalid contour coefficients") from exc
    if side[:1] != TAG or len(raw) != SIZE or not decoder.eof or decoder.unused_data:
        raise ValueError("Invalid contour coefficients")
    weights = np.frombuffer(raw, "i1").reshape(6, 47).astype("i4")
    out = bytearray(pixels)
    y = np.frombuffer(out, "<i2", 3840*2160).reshape(2160, 3840)
    for r, c, group, x, center in _features(pixels):
        delta = (x * weights[group]).sum(1, dtype="i4")
        y[r, c] = (center+np.rint(delta/128).clip(-48, 48)).clip(0, 1023)
    return bytes(out)
