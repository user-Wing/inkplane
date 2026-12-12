"""Round-trip each native grid/depth through a built Windows image bridge."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ipl_image
import ipl_frame
import fusion
from ipl_color import GRIDS, DEPTHS, dtype, from_rgb, shapes, to_rgb
from ipl_planes import PRESETS


class NativeImages(unittest.TestCase):
    def test_color(self):
        rgb = np.array([[[65535, 0, 0], [65535, 65535, 65535], [0, 0, 0]]], "<u2")
        for space in ("ipt", "yuv"):
            planes = from_rgb(rgb, "yuv444", 16, space)
            restored = to_rgb(planes, "yuv444", 16, space)
            self.assertLess(abs(restored.astype(int)-rgb).max(), 25)
            for grid in GRIDS:
                for depth in DEPTHS:
                    a = from_rgb(rgb, grid, depth, space)
                    self.assertEqual([p.shape for p in a], shapes(3, 1, grid))
                    self.assertTrue(all(p.dtype == dtype(depth) and p.max() < 1 << depth for p in a))

    def check_mode(self, mode):
        w, h = 97, 65
        session = fusion.Session("d3d12-linalg")
        session.devices = set()
        self.addCleanup(session.close)
        with TemporaryDirectory() as folder:
            src, out, dst = [Path(folder)/n for n in ("src", "out.ipl", "dst")]
            for grid in GRIDS:
                for bits in DEPTHS:
                    with self.subTest(grid=grid, bits=bits):
                        opt = SimpleNamespace(mode=mode, preset=PRESETS[mode][0], crf=None if mode == "lossless" else 36,
                                              pix_fmt=grid, depth=bits, colorspace="ipt", progressive=False)
                        with src.open("wb") as f:
                            for i, (rows, cols) in enumerate(shapes(w, h, grid)):
                                values = np.linspace(.17 + .07*i, .82, rows*cols)
                                (values * ((1 << bits)-1)).astype(dtype(bits)).tofile(f)
                        ipl_frame.encode(src, out, w, h, opt, True, session)
                        info = ipl_frame.decode(out, dst, True, False, session)
                        self.assertEqual((info["pix_fmt"],info["depth"]), (grid,bits))
                        actual = np.fromfile(dst, dtype(bits))
                        expected = np.fromfile(src, dtype(bits))
                        self.assertEqual(len(actual), len(expected))
                        self.assertLess(actual.max(), 1 << bits)
                        if mode == "lossless":
                            self.assertTrue(np.array_equal(actual, expected))
                        else:
                            self.assertLess(abs(expected.astype(int)-actual).mean()/(1 << bits), .08)

    def test_lossless(self):
        self.check_mode("lossless")

    def test_traditional(self):
        self.check_mode("traditional")

    def test_neural(self):
        self.check_mode("neural")

    def test_fusion(self):
        self.check_mode("fusion")

    def test_seams(self):
        for w, h, grid in [(3843, 3, "yuv422"), (3, 2163, "yuv420")]:
            planes = [np.full(d, 128, "u1") for d in shapes(w, h, grid)]
            planes[1].flat[:] = np.arange(planes[1].size) % 223
            out = np.empty((h, w, 4), "<u2")
            ipl_frame.render(planes, out, grid, 8, "yuv")
            self.assertTrue(np.array_equal(out[..., :3], to_rgb(planes, grid, 8, "yuv")))

    def test_high_crf(self):
        with TemporaryDirectory() as folder:
            src, out, dst = [str(Path(folder)/n) for n in ("src", "out.ipl", "dst")]
            np.arange(33*19, dtype="<u2").tofile(src)
            ipl_image.main(["-f", "rawvideo", "-s", "33x19", "-i", src, "-pix_fmt", "gray16le",
                            "-mode", "fusion", "-crf", "63", "-device", "d3d12-linalg", out])
            result = ipl_image.main(["-i", out, "-device", "d3d12-linalg", "-f", "rawvideo", dst])
            self.assertEqual((result["depth"], result["bytes"]), (16, 33*19*2))


if __name__ == "__main__":
    unittest.main()
