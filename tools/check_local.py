"""CPU-only UHD local correction checks. Run after tools/build_hyper.cmd."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ipl_local as local


class Local(unittest.TestCase):
    def test_invalid_size(self):
        with self.assertRaises(ValueError):
            local.fit(b"", b"")
        with self.assertRaises(ValueError):
            local.apply(b"", bytes(120))
        with self.assertRaises(ValueError):
            local.apply(bytes(local.FRAME), bytes(119))

    def test_chroma_fit_and_border(self):
        self.assertTrue(local.available())
        src = np.full(local.FRAME // 2, 512, "<u2")
        raw = src.tobytes()
        uv = src[local.W * local.H:].reshape(2, local.H // 2, local.W // 2)
        uv[0, 4:-4, 4:-4] = 520
        uv[1, 4:-4, 4:-4] = 508
        side = local.fit(src.tobytes(), raw)
        self.assertEqual(len(side), 120)
        coeff = np.frombuffer(side, "<i2").reshape(5, 12)
        self.assertFalse(coeff[:3].any())
        self.assertTrue(local.apply(raw, side) == src.tobytes())

    def test_luma_classes_and_clip(self):
        pixels = np.full(local.FRAME // 2, 512, "<u2")
        y = pixels[:local.W * local.H].reshape(local.H, local.W)
        y[8, [16, 32, 48]] = 516, 532, 0
        coeff = np.zeros((5, 12), "<i2")
        coeff[:3, 0] = 128, 256, -128
        out = local.apply(pixels.tobytes(), coeff.tobytes())
        y = np.frombuffer(out, "<u2", count=local.W * local.H).reshape(local.H, local.W)
        self.assertEqual(y[8, [3, 4, 16, 32, 48]].tolist(), [512, 513, 518, 531, 0])


if __name__ == "__main__":
    unittest.main()
