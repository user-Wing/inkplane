"""240-byte phase and cross-component correction for 10-bit UHD residuals."""
import numpy as np

N = 3840 * 2160
SIZE = 240


def planes(x):
    return x[:N].reshape(2160, 3840), x[N:N+N//4].reshape(1080, 1920), x[N+N//4:].reshape(1080, 1920)


def blur(src):
    # Separable 5x5 average. The largest intermediate for ten bits is 25575.
    cols = np.pad(src, ((0, 0), (2, 2)), mode="reflect")
    t = sum(cols[:, i:i+src.shape[1]] for i in range(5))
    rows = np.pad(t, ((2, 2), (0, 0)), mode="reflect")
    return (sum(rows[i:i+src.shape[0]] for i in range(5)) + 12) // 25


def features(base, dec):
    y,u,v = planes(dec)
    small = ((y.reshape(1080,2,1920,2).sum((1,3), dtype='i')+2)//4).astype('<i2')
    for i, (a,b) in enumerate(zip((y,u,v), planes(base))):
        # Already decoded residual and high-pass base. Chroma also sees the other color and luma.
        f = [(a,5), (b-blur(b),3)]
        if i:
            f += [(small,3), (v if i == 1 else u,3)]
        yield f


def train(base, dec, src):
    rng = np.random.default_rng(42)
    stream = []
    for i,(fields,e) in enumerate(zip(features(base, dec), planes(src-base-dec))):
        for phase in range(4 if not i else 1):
            stride = 2 if not i else 1
            j = rng.integers(0, e.shape[0]//stride, 60000)*stride + phase//2
            k = rng.integers(0, e.shape[1]//stride, 60000)*stride + phase%2
            cols = []
            for a,w in fields:
                padded = np.pad(a, w//2, mode='reflect')
                cols.extend(padded[j+dy,k+dx] for dy in range(w) for dx in range(w))
            x = np.array(cols,dtype='d')
            weights = np.linalg.solve(x@x.T+np.eye(len(x))*30000, x@e[j,k])
            stream.append(np.rint(weights*256).clip(-127,127).astype('i1').tobytes())
    return b''.join(stream)


def restore(base, dec, stream):
    if len(stream) != SIZE:
        raise ValueError("Invalid correction length")
    out = base + dec
    pos = 0
    for i, (fields, dst) in enumerate(zip(features(base, dec), planes(out))):
        patches = [(np.pad(a, w//2, mode="reflect"), w) for a, w in fields]
        step = 1 if i else 2
        for phase in range(step*step):
            y, x = divmod(phase, step)
            view = dst[y::step, x::step]
            acc = np.zeros(view.shape, "i4")
            for a, w in patches:
                for j in range(w*w):
                    coeff = stream[pos]
                    pos += 1
                    if coeff:
                        sy, sx = y+j//w, x+j%w
                        values = a[sy:sy+dst.shape[0]:step, sx:sx+dst.shape[1]:step]
                        acc += values.astype("i4") * (coeff if coeff < 128 else coeff-256)
            view += ((acc+128)//256).astype("<i2")
    return out.clip(0, 1023).tobytes()


MAGIC = b"IPH1"
_FRAME_SAMPLES = N * 3 // 2


def wrap(packet, weights):
    """Outer phase envelope for non-IPJ packets (e.g. compact fstrong wire)."""
    if len(weights) != SIZE:
        raise ValueError("Invalid correction length")
    if packet[:4] == MAGIC:
        raise ValueError("Already phase-wrapped")
    return MAGIC + weights + packet


def unwrap(packet):
    """Return (weights, inner_packet) for IPH1, or None for legacy packets."""
    if packet[:4] != MAGIC:
        return None
    if len(packet) < len(MAGIC) + SIZE:
        raise ValueError("Truncated phase envelope")
    return packet[len(MAGIC):len(MAGIC) + SIZE], packet[len(MAGIC) + SIZE:]


def apply(base, weights):
    """Apply a 240-byte phase table after reconstruction (zero residual)."""
    if len(weights) != SIZE:
        raise ValueError("Invalid correction length")
    a = base if isinstance(base, np.ndarray) else np.frombuffer(base, "<i2")
    if a.size != _FRAME_SAMPLES:
        raise ValueError("Invalid frame length")
    return restore(a, np.zeros_like(a), weights)
