"""Round-trip each native grid/depth through a built Windows image bridge."""
import sys
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ipl_image
import ipl_frame
import fusion
import image_io
from ipl_color import GRIDS, DEPTHS, dtype, from_rgb, shapes, to_rgb
from ipl_planes import PRESETS


class NativeImages(unittest.TestCase):
    def test_source_depth(self):
        with TemporaryDirectory() as folder:
            raw, src, frame, dst = [Path(folder)/name for name in ("raw", "in.png", "out.ipl", "out.png")]
            pixels = np.random.default_rng(19).integers(0, 256, (13, 3841, 4), dtype="<u2") * 257
            pixels[0, 0, 3] = 0
            pixels.tofile(raw)
            for depth in (8, 16):
                with self.subTest(depth=depth):
                    image_io.write_image(raw, src, 3841, 13, True, depth)
                    ipl_image.main(["-y", "-i", str(src), "-mode", "lossless", "-device", "cpu", str(frame)])
                    self.assertEqual(ipl_image.inspect(frame)["bits"], depth)
                    ipl_image.main(["-y", "-i", str(frame), str(dst)])
                    self.assertEqual(image_io.read_image(dst, raw, with_depth=True), (3841, 13, depth))
                    self.assertEqual(raw.read_bytes(), pixels.tobytes())

    def test_jxl_zero_probe(self):
        # FFprobe can exit successfully after its frame allocation failed.
        with TemporaryDirectory() as folder:
            raw, jxl, restored = [Path(folder)/n for n in ("in.rgba", "原图.jxl", "out.rgba")]
            np.random.default_rng(12).integers(0, 65536, (39, 67, 4), dtype="<u2").tofile(raw)
            image_io.write_image(raw, jxl, 67, 39, True)
            original = image_io._run

            def failed_probe(tool, *args):
                if Path(tool).name.lower() == "ffprobe.exe":
                    return b'{"streams":[{"width":0,"height":0,"pix_fmt":"rgb24"}]}'
                return original(tool, *args)

            with patch.object(image_io, "_run", failed_probe):
                self.assertEqual(image_io.read_image(jxl, restored), (67, 39))
            self.assertEqual(restored.read_bytes(), raw.read_bytes())

    def test_separate_thumbnail(self):
        with TemporaryDirectory() as folder:
            raw, src, frame, full, thumb = [Path(folder)/name for name in
                                             ("raster", "input.png", "frame.ipl", "full.png", "preview.png")]
            pixels = np.random.default_rng(9).integers(0, 65536, (33, 1681, 4), dtype="<u2")
            pixels.tofile(raw)
            image_io.write_image(raw, src, 1681, 33, True)
            ipl_image.main(["-i", str(src), "-mode", "lossless", "-device", "cpu", str(frame)])
            ipl_image.main(["-i", str(frame), "-thumbnail", str(thumb), str(full)])
            self.assertEqual(image_io.read_image(thumb, raw), (1680, 33))
            self.assertEqual(image_io.read_image(full, raw), (1681, 33))
            self.assertEqual(raw.read_bytes(), pixels.tobytes())

    def test_direct_rgba(self):
        with TemporaryDirectory() as folder:
            raw, src, frame, dst, thumb = [Path(folder)/name for name in
                                          ("src", "src.png", "frame.ipl", "out.raw", "preview.rgba")]
            rgba = np.random.default_rng(7).integers(0, 65536, (17, 23, 4), dtype="<u2")
            rgba[0, 0, 3] = 0
            rgba.tofile(raw)
            image_io.write_image(raw, src, 23, 17, True)
            ipl_image.main(["-i", str(src), "-mode", "lossless", "-device", "cpu", str(frame)])
            with patch.object(ipl_image, "write_image", side_effect=AssertionError):
                meta = ipl_image.main(["-i", str(frame), "-f", "rgba64le", "-thumbnail", str(thumb), str(dst)])
            self.assertEqual((meta["thumbnail_width"], meta["thumbnail_height"]), (23, 17))
            self.assertEqual(dst.read_bytes(), rgba.tobytes())
            self.assertEqual(thumb.read_bytes(), (rgba >> 8).astype("u1").tobytes())
            self.assertEqual(meta["png_depth"], 16)
            self.assertEqual(meta["source_bytes"], frame.stat().st_size)
            pipe = io.BytesIO()
            with patch.object(sys, "stdout", SimpleNamespace(buffer=pipe)):
                result = ipl_image.main(["-i", str(frame), "-f", "rgba64le", "-"])
            self.assertTrue(result["pipe"])
            self.assertEqual(pipe.getvalue(), rgba.tobytes())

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

    def test_odd_420(self):
        for w, h in [(67, 39), (66, 39), (67, 38), (1, 1)]:
            rgb = np.random.default_rng(7).integers(0, 65536, (h, w, 3), dtype="<u2")
            padded = np.pad(rgb, ((0, h % 2), (0, w % 2), (0, 0)), mode="edge")
            for space in ("ipt", "yuv"):
                for depth in DEPTHS:
                    original = from_rgb(rgb, "yuv420", depth, space)
                    even = from_rgb(padded, "yuv420", depth, space)
                    for a, b in zip(original, even):
                        np.testing.assert_array_equal(a, b[:a.shape[0], :a.shape[1]])
                    np.testing.assert_array_equal(to_rgb(original, "yuv420", depth, space),
                                                  to_rgb(even, "yuv420", depth, space)[:h, :w])

    def test_odd_yuv_fusion(self):
        w, h = 67, 39
        rgba = np.random.default_rng(9).integers(0, 65536, (h, w, 4), dtype="<u2")
        session = fusion.Session("d3d12-linalg")
        session.devices = set()
        self.addCleanup(session.close)
        opt = SimpleNamespace(mode="fusion", preset="p1", crf=36, pix_fmt="yuv420",
                              depth=10, colorspace="yuv", progressive=False)
        with TemporaryDirectory() as folder:
            src, out, dst = [Path(folder)/n for n in ("src", "out.ipl", "dst")]

            def roundtrip(frame):
                height, width = frame.shape[:2]
                frame.tofile(src)
                ipl_frame.encode(src, out, width, height, opt, False, session)
                info = ipl_frame.decode(out, dst, False, False, session)
                self.assertEqual((info["width"], info["height"]), (width, height))
                return np.fromfile(dst, "<u2").reshape(frame.shape)

            rec = roundtrip(rgba)
            even = roundtrip(np.pad(rgba, ((0, 1), (0, 1), (0, 0)), mode="edge"))
            np.testing.assert_array_equal(rec, even[:h, :w])
            np.testing.assert_array_equal(rec[..., 3], rgba[..., 3])

    def test_traditional(self):
        self.check_mode("traditional")

    def test_neural(self):
        self.check_mode("neural")

    def test_neural_preview_after_long_strip(self):
        # Reuse the worker so stale context values cannot hide behind a fresh allocation.
        session = fusion.Session("d3d12-linalg")
        session.devices = set()
        self.addCleanup(session.close)
        opt = SimpleNamespace(mode="neural", preset="n17", crf=36, pix_fmt="yuv420",
                              depth=10, colorspace="ipt", progressive=True)
        with TemporaryDirectory() as folder:
            src, out, dst = [Path(folder)/n for n in ("src", "out.ipl", "dst")]
            w, h = 262144, 3
            rgb = np.empty((h, w, 4), "<u2")
            rgb[..., 0] = np.linspace(4000, 58000, w, dtype="<u2")
            rgb[..., 1] = np.linspace(5000, 54000, h, dtype="<u2")[:, None]
            rgb[..., 2] = 33000
            rgb[..., 3] = np.arange(w, dtype="<u2")
            rgb.tofile(src)
            meta = ipl_frame.encode(src, out, w, h, opt, False, session)
            preview = out.with_name("preview.ipl")
            preview.write_bytes(out.read_bytes()[:meta["preview_bytes"]])
            info = ipl_frame.decode(preview, dst, True, True, session)
            self.assertEqual((info["width"], info["height"], info["dynamic"]), (512, 1, True))
            ipl_frame.decode(out, dst, False, False, session)
            restored = np.fromfile(dst, "<u2").reshape(rgb.shape)
            np.testing.assert_array_equal(rgb[..., 3], restored[..., 3])
            ref = to_rgb(from_rgb(rgb[..., :3], "yuv420", 10, "ipt"), "yuv420", 10, "ipt")
            self.assertLess(np.abs(restored[..., :3].astype(float)-ref).mean()/65535, .03)

    def test_fusion(self):
        self.check_mode("fusion")

    def test_i2_compact_edge(self):
        # A wide partial tile uses a compact P2 residual inside IPJ2.
        w, h = 1920, 1080
        session = fusion.Session("d3d12-linalg")
        session.devices = set()
        self.addCleanup(session.close)
        opt = SimpleNamespace(mode="fusion", preset="i2", crf=36, pix_fmt="yuv420",
                              depth=10, colorspace="yuv", progressive=False)
        with TemporaryDirectory() as folder:
            src, out, dst = [Path(folder)/n for n in ("src", "out.ipl", "dst")]
            np.linspace(0, 1023, w*h*3//2, dtype="<u2").tofile(src)
            ipl_frame.encode(src, out, w, h, opt, True, session)
            packet = out.read_bytes()[ipl_frame.HEADER.size + ipl_frame.RECORD.size:]
            self.assertEqual(packet[:4], b"IPJ2")
            tile = Path(folder)/"tile"
            tile.write_bytes(packet)
            self.assertIn(fusion.unpack(tile)[-1][:4], (b"ICR5", b"ICR8", b"ICR9"))
            ipl_frame.decode(out, dst, True, False, session)
            self.assertEqual(src.stat().st_size, dst.stat().st_size)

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
