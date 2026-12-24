"""Small post-R5 offsets for dark luma regions and global chroma levels."""
import zlib

import numpy as np

N = 3840*2160
Y_BINS = 120*68*16
SIZE = Y_BINS + 2*128


def _indices(rec):
    # Fixed bins avoid shifting every subsequent offset if another backend
    # rounds one reconstruction across a threshold.
    idx, = np.nonzero(rec[:N] < 128)
    cell = (idx//(3840*32))*120 + idx%3840//32
    yield idx, cell*16 + rec[idx]//8, Y_BINS, 16
    for start in (N, N+N//4):
        plane = slice(start, start+N//4)
        yield plane, rec[plane]//8, 128, 4


def fit(src, rec):
    tables = []
    for where, index, size, limit in _indices(rec):
        count = np.bincount(index, minlength=size)
        total = np.bincount(index, weights=src[where]-rec[where], minlength=size)
        tables.append(np.rint(total/count.clip(1)).clip(-limit, limit).astype("i1").tobytes())
    return zlib.compress(b"".join(tables), 9)


def apply(rec, data):
    stream = zlib.decompressobj()
    try:
        raw = stream.decompress(data, SIZE+1)
    except zlib.error as exc:
        raise ValueError("Invalid R5 bias table") from exc
    if len(raw) != SIZE or not stream.eof or stream.unused_data:
        raise ValueError("Invalid R5 bias length")
    coeff = np.frombuffer(raw, "i1")
    out = rec.copy()
    for where, index, size, limit in _indices(rec):
        table, coeff = coeff[:size], coeff[size:]
        if table.min() < -limit or table.max() > limit:
            raise ValueError("Invalid R5 bias range")
        out[where] = (rec[where] + table[index]).clip(0, 1023)
    return out
