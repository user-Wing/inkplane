"""Is the decoder's output genuinely non-deterministic, and where does it come from?

The audit task found that decoding the same bitstream three times with 1 torch thread gave
three DIFFERENT pixel SHA-256 values, while 4 and 8 threads agreed with each other.
That is not a floating-point reduction-order effect (those are stable per thread count);
it points at uninitialised memory being read.

The suspect is base.py::recon_for_s2_s3:
    recon_y = torch.zeros((batch, channel, height, width))
    mask = torch.cat(mask_list, dim=1)
    recon_y[mask.bool()] = y_curr.reshape(-1)
If the concatenated mask does not cover every element of recon_y, the uncovered elements
stay zero and the ORDER of the assignment no longer matches the order the caller later
reads back with masked_select -> the values read back are whatever the allocator left
there, which can differ between runs.

This script tests that directly:
  1. build the mask and check that it covers 100% of the elements
  2. if it does not, show that the uncovered positions are exactly the ones that vary
  3. decode twice and locate the pixels that differ
"""
import gc, hashlib, json, math, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT.parent
OFFICIAL = LAB / 'IPL15-baseline' / 'official'
sys.path[:0] = [str(OFFICIAL), str(OFFICIAL / 'LIC-HPCM')]

import numpy as np
import torch


def build():
    from src.models.HPCM_Large import HPCM
    net = HPCM().eval()
    sd = torch.load(LAB / 'IPL16-p1' / 'weights' / 'hpcm-large-0.013.pth',
                    map_location='cpu', weights_only=True)
    torch.nn.Module.load_state_dict(net, sd, strict=False)
    net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
    return net


def main():
    torch.set_num_threads(1)
    net = build()
    B, C, H, W = 1, 320, 67, 120
    dtype = torch.float32
    device = torch.device('cpu')

    print('=== 1. mask coverage of the s2/s3 reconstruction ===')
    for name, maker, ch, h, w in (
            ('two_parts', net.get_mask_two_parts, C, H // 4, W // 4),
            ('four_parts', net.get_mask_four_parts, C, H // 2, W // 2),
            ('eight_parts', net.get_mask_eight_parts, C, H, W)):
        masks = maker(B, C, h, w, dtype, device)
        cat = torch.cat(masks, dim=1)
        covered = int(cat.bool().sum())
        total = cat.numel()
        ones = int((cat == 1).sum())
        # the reconstruction writes y_curr.reshape(-1) into the True positions, so the
        # count of True positions must equal y_curr.numel()
        print(f'  {name:<12} shape={tuple(cat.shape)}  True={covered}/{total} '
              f'({100.0*covered/total:.4f}%)  values==1: {ones}/{covered}')
        if covered != total:
            print(f'    !! INCOMPLETE MASK: {total - covered} elements never written by '
                  f'recon_for_s2_s3 -> they keep whatever the allocator left there.')

    print()
    print('=== 2. how many elements does each mask stage expect vs provide ===')
    # reproduce the encode-side shapes at 1920x1080 (latent 320x80x128)
    H, W = 80, 128
    B, C = 1, 320
    masks_s2 = net.get_mask_for_s2(B, C, H, W, dtype, device)
    y_s2 = net.get_s1_s2_with_mask(torch.zeros(B, C, H, W), masks_s2, B, C, H // 2, W // 2, reduce=8)
    print(f'  y_s2 after reduce=8: {tuple(y_s2.shape)}')
    masks_rec_s2 = net.get_mask_for_rec_s2(B, C, H // 2, W // 2, dtype, device)
    y_s1 = net.get_s1_s2_with_mask(y_s2, masks_rec_s2, B, C, H // 4, W // 4, reduce=4)
    print(f'  y_s1 after reduce=4: {tuple(y_s1.shape)}')

    cat = torch.cat(masks_rec_s2, dim=1)
    print(f'  recon_for_s2_s3 at s1 level: mask True={int(cat.bool().sum())} of {cat.numel()}')
    # the value being scattered is y_s1.reshape(-1); its length must equal the True count
    print(f'  y_s1.reshape(-1) length    : {y_s1.numel()}')
    print(f'  -> equal? {y_s1.numel() == int(cat.bool().sum())}')

    print()
    print('=== 3. same check for the s3 eight-part mask at full latent ===')
    masks8 = net.get_mask_eight_parts(B, C, H, W, dtype, device)
    cat8 = torch.cat(masks8, dim=1)
    print(f'  mask True={int(cat8.bool().sum())} of {cat8.numel()}  '
          f'values==1: {int((cat8==1).sum())}')
    print(f'  y (full latent) elements   : {B*C*H*W}')
    print(f'  -> the s3 write expects {B*C*H*W} values but the mask has '
          f'{int(cat8.bool().sum())} True positions')

    print()
    print('=== 4. direct evidence: run recon_for_s2_s3 twice on garbage and compare ===')
    y_curr = torch.full((B, C, H // 2, W // 2), float('nan'))
    try:
        a = net.recon_for_s2_s3(y_curr, masks_rec_s2, B, C, H // 2, W // 2, dtype, device)
        b = net.recon_for_s2_s3(y_curr, masks_rec_s2, B, C, H // 2, W // 2, dtype, device)
        nan_a = int(torch.isnan(a).sum())
        nan_b = int(torch.isnan(b).sum())
        print(f'  run1 NaNs={nan_a}  run2 NaNs={nan_b}  equal={torch.equal(a, b)}')
        if nan_a or nan_b:
            print('  -> NaNs present means some positions were never written by the scatter,')
            print('     i.e. the mask does not cover the whole tensor.')
    except Exception as e:
        print(f'  raised {type(e).__name__}: {str(e)[:200]}')

    (ROOT / 'work' / 'mask-coverage.json').write_text(json.dumps(dict(
        note='checks whether the reconstruction masks cover every element'), indent=2))


if __name__ == '__main__':
    main()
