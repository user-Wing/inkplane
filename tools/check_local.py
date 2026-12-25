"""CPU-only UHD local correction checks. Run after tools/build_hyper.cmd."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ipl_local as local
import fusion
import ipl_adaptive


class Local(unittest.TestCase):
    def test_grid_roundtrip(self):
        rec = np.full(local.FRAME // 2, 512, "<i2")
        src = rec.copy()
        y = src[:local.W * local.H].reshape(local.H, local.W)
        y[:, :64] -= 8
        y[-48:, 128:] += 12
        grid = local.fit_grid(src, rec, 64)
        raw = rec.tobytes()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "packet"
            net = b"N17R" + bytes(512)
            fusion.pack(path, local.W, local.H, net, bytes(120), grid)
            wire = ipl_adaptive.wrap(0, path.read_bytes())
            path.write_bytes(ipl_adaptive.unwrap(wire)[1])
            self.assertEqual(fusion.unpack(path)[2:], (net, bytes(120), grid))
        out = np.frombuffer(local.apply_grid(raw, grid), "<i2")
        self.assertEqual(out[0], 504)
        self.assertEqual(out[63:65].tolist(), [508, 508])
        self.assertEqual(out[local.W * local.H-1], 524)
        self.assertTrue(np.array_equal(out[local.W * local.H:], rec[local.W * local.H:]))
        for bad in (b"", b"\x00"+grid[1:], grid[:-1], grid+b"x"):
            with self.assertRaises(ValueError):
                local.apply_grid(raw, bad)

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
