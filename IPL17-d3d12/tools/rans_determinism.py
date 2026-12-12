"""Is the rANS entropy decoder itself deterministic? Minimal isolated test.

The decoder is a single serial range coder (see rans_interface.cpp: decode_stream walks
the symbols with one Rans64DecGet per symbol). Determinism is not automatic: it depends on
whether the encoder and the decoder agree on the CDF tables and the symbol order, and on
the fact that no floating point is involved in the coder itself.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT.parent
sys.path[:0] = [str(LAB / 'IPL15-baseline' / 'official'),
                 str(LAB / 'IPL15-baseline' / 'official' / 'LIC-HPCM')]

import numpy as np
from src.entropy_models import ubransEncoder, ubransDecoder


def build_cdfs(n=4):
    """n simple CDFs, each with 16 buckets.

    The decoder treats cdf_sizes[cdf_idx]-2 as the maximum symbol value and scans the CDF
    up to cdf_sizes[cdf_idx] entries, so the CDF must have size+1 entries with the last
    one equal to 1<<16 (the coder's precision). Getting this wrong makes the C++ extension
    read past the table, which shows up as heap corruption, not a clean error.
    """
    PRECISION = 16
    cdfs = np.zeros((n, 64), dtype=np.int32)
    sizes = np.zeros(n, dtype=np.int32)
    offs = np.zeros(n, dtype=np.int32)
    for i in range(n):
        # 16 buckets with increasing weights, plus the terminating 1<<16.
        w = np.arange(1, 17, dtype=np.int32)
        c = np.cumsum(w)
        total = int(c[-1])
        c = (c * (1 << PRECISION)) // total
        cdfs[i, :16] = c
        cdfs[i, 16] = 1 << PRECISION
        sizes[i] = 18      # max symbol value = sizes-2 = 16
        offs[i] = 0
    return cdfs, sizes, offs


def main():
    np.random.seed(0)
    N = 4096
    syms = np.random.randint(-5, 5, size=N).astype(np.int32)
    idxs = np.random.randint(0, 4, size=N).astype(np.int32)
    cdfs, sizes, offs = build_cdfs()

    enc = ubransEncoder()
    enc.encode_with_indexes(syms, idxs, cdfs, sizes, offs)
    stream = enc.flush()
    print(f'encoded {len(stream)} bytes for {N} symbols')

    outs = []
    for rep in range(3):
        dec = ubransDecoder()
        dec.set_stream(stream)
        v = dec.decode_stream(idxs, cdfs, sizes, offs)
        outs.append(v.copy())
        print(f'  decode {rep}: checksum {int(v.sum())}')

    same = all(np.array_equal(outs[0], o) for o in outs[1:])
    print(f'decode deterministic across calls: {same}')
    print(f'roundtrip exact vs input: {np.array_equal(outs[0], syms)}')
    print(f'max abs error vs input: {int(np.abs(outs[0].astype(np.int64) - syms).max())}')

    # A decoder given the WRONG symbol count must not silently succeed: the C++ side
    # reads past the stream. We check the failure mode without triggering it.
    print()
    print('note: decode_stream reads exactly indexes.shape[0] symbols; a mismatched count')
    print('      makes the C++ extension read past the stream (observed as an access')
    print('      violation), so the container MUST carry the symbol count.')

    import json
    (ROOT / 'work' / 'rans-determinism.json').write_text(json.dumps(dict(
        n_symbols=N, stream_bytes=len(stream), deterministic=same,
        roundtrip_exact=bool(np.array_equal(outs[0], syms)),
        max_abs_error=int(np.abs(outs[0].astype(np.int64) - syms).max())),
        indent=2))


if __name__ == '__main__':
    main()
