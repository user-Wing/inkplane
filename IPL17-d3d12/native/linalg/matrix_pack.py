"""Offline N17L packing. Keep native FP32 fallback weights in their original order."""
from pathlib import Path
import numpy as np


def pack(source, destination):
    with Path(source).open('rb') as f:
        head = np.fromfile(f, '<u4', 6)
        magic, version, slots, count, size, words = map(int, head)
        assert (magic, version, words) == (0x58544349, 1, 22)
        sizes = np.fromfile(f, '<u4', slots)
        ops = np.fromfile(f, '<u4', count*words).reshape(count, words)
        data = f.read()
        assert len(data) == size

    # Match matrixPass. A weight can have both a matrix dispatch and a short tail.
    matrix = ((ops[:, 0] == 0) & (ops[:, 12] == 0) & (ops[:, 10] % 16 == 0) &
              (ops[:, 11] % 64 == 0) & (ops[:, 15] % 64 == 0))
    refs = [(i, 17) for i in range(count)]
    refs += [(i, 18) for i in range(count) if ops[i, 0] == 3]  # scale thresholds
    refs += [(i, 20) for i in range(count) if ops[i, 0] == 2]  # second permutation
    points = sorted({int(ops[i, j]) for i, j in refs} | {size})
    original = {int(ops[i, j]) for i, j in refs if j != 17 or not matrix[i]}
    shapes = {int(r[17]): (int(r[10]), int(r[11])) for r in ops[matrix]}
    buf = bytearray()
    plain, tiled = {}, {}
    for start, end in zip(points, points[1:]):
        if start in original:
            plain[start] = len(buf)
            buf.extend(data[start:end])
        if start in shapes:
            k, c = shapes[start]
            assert start + 2*(k+1)*c <= end
            buf.extend(bytes(-len(buf) % 256))
            tiled[start] = len(buf)
            # Four consecutive row-major 16x16 matrices per 64 output channels.
            w = np.frombuffer(data, '<u2', k*c, start)
            buf.extend(w.reshape(k//16, 16, c//64, 4, 16).transpose(2, 0, 3, 4, 1).tobytes())
            buf.extend(data[start+2*k*c:start+2*(k+1)*c])
    for i, j in refs:
        offsets = tiled if j == 17 and matrix[i] else plain
        ops[i, j] = offsets[int(ops[i, j])]
    head[1], head[4] = 2, len(buf)
    with Path(destination).open('wb') as f:
        head.tofile(f)
        sizes.tofile(f)
        ops.tofile(f)
        f.write(buf)


if __name__ == '__main__':
    pack('teacher.pack', 'matrix.pack')
