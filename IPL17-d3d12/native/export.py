"""Export the fixed q=1 HPCM-Large profiles on CPU into native/build."""
import argparse
import hashlib
import math
from pathlib import Path
import struct
import sys

import torch

from export_graph import Graph
from linalg.matrix_pack import pack

NATIVE = Path(__file__).resolve().parent
CHECKPOINT_SHA256 = '3ca8fbdf3413176307f40b4029cdd731c20447f2d8e08ab327be87b814068a00'


def write_tables(model, path):
    with path.open('wb') as f:
        for suffix in ('z', 'y'):
            cdf, lengths, offsets = [
                getattr(model, f'{key}_{suffix}').numpy().astype('<i4')
                for key in ('quantized_cdf', 'cdf_length', 'offset')
            ]
            f.write(struct.pack('<II', *cdf.shape))
            for values in (cdf, lengths, offsets):
                f.write(values.tobytes())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path, help='hpcm-large-0.013.pth')
    checkpoint = parser.parse_args().checkpoint
    with checkpoint.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != CHECKPOINT_SHA256:
            parser.error(f'expected hpcm-large-0.013.pth with SHA-256 {CHECKPOINT_SHA256}')

    sys.path.insert(0, str(NATIVE.parents[1] / 'IPL15-baseline/official/LIC-HPCM'))
    from src.models.HPCM_Large import HPCM

    torch.set_num_threads(4)
    model = HPCM(M=320, N=256)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    model.update(torch.exp(torch.linspace(math.log(.12), math.log(64), 60)))

    out = NATIVE / 'build'
    out.mkdir(exist_ok=True)
    write_tables(model, out / 'tables.bin')
    for name, fast in (('teacher.pack', False), ('fast.pack', True)):
        graph = Graph(model)
        graph.make(hyper_s3=fast)
        graph.write(out / name)
    pack(out / 'teacher.pack', out / 'matrix.pack')
    print(f'Exported N17B, N17F and N17L to {out}')


if __name__ == '__main__':
    main()
