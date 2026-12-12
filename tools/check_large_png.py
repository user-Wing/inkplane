"""Validate the streaming PNG writer against the external image decoder."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from image_io import _large_frame, read_image
from large_png import write_png


class LargePNG(unittest.TestCase):
    def test_signed_buffer_limit(self):
        self.assertFalse(_large_frame(21120, 12505))
        self.assertTrue(_large_frame(21120, 12506))
        self.assertTrue(_large_frame(21120, 29880))
        self.assertFalse(_large_frame(262144, 1))

    def test_rgb_and_rgba(self):
        with TemporaryDirectory() as folder:
            src, png, out = [Path(folder)/name for name in ("src", "image.png", "out")]
            for w, h in [(1, 1), (1031, 523)]:
                samples = np.random.default_rng(7).integers(0, 65536, (h, w, 4), dtype="<u2")
                samples[0, 0, 3] = 0
                samples.tofile(src)
                for alpha in (False, True):
                    with self.subTest(width=w, height=h, alpha=alpha):
                        write_png(src, png, w, h, alpha)
                        with png.open("rb") as f:
                            f.seek(8)
                            count = 0
                            while head := f.read(8):
                                count += head[4:] == b"IDAT"
                                f.seek(int.from_bytes(head[:4], "big") + 4, 1)
                        if w > 1:
                            self.assertGreater(count, 1)
                        self.assertEqual(read_image(png, out), (w, h))
                        expected = samples.copy()
                        if not alpha:
                            expected[..., 3] = 65535
                        np.testing.assert_array_equal(np.fromfile(out, "<u2").reshape(h, w, 4), expected)


if __name__ == "__main__":
    unittest.main()
