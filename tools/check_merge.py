"""End-to-end LinAlg regression tests. All fixtures are generated in a temporary directory."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]


class MergedFrames(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def cli(self, *args, reject=False):
        proc = subprocess.run([sys.executable, ROOT / "inkplane.py", *map(str, args)],
                              cwd=self.folder, capture_output=True)
        if reject:
            self.assertNotEqual(proc.returncode, 0)
            return
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout)

    def check_image(self, name, width, height, opts, lossless=False):
        size = width * height
        rgb = name != "p2"
        count = size + 2 * ((width + 1) // 2) * ((height + 1) // 2)
        samples = b"\x00\x01\x00\x02\x00\x03" * size if rgb else b"\x00\x02" * count
        alpha = (bytes(range(256)) * (size // 128 + 1))[:size*2]
        p = self.folder
        (p/"src").write_bytes(samples)
        (p/"a").write_bytes(alpha)
        output = p/"out.ipl"
        meta = self.cli("enc", name, "src", output, "--alpha", "a", "--width", width,
                        "--height", height, "--device", "d3d12-linalg", "--progressive", *opts)
        self.assertEqual(meta["device"], "d3d12-linalg")
        prefix = p/"preview.ipl"
        prefix.write_bytes(output.read_bytes()[:meta["preview_bytes"]])
        self.cli("dec", prefix, "preview", "--preview", "--device", "d3d12-linalg")
        self.cli("dec", prefix, "incomplete", "--device", "d3d12-linalg", reject=True)
        self.assertFalse((p/"incomplete").exists())
        self.cli("dec", output, "raw", "--device", "d3d12-linalg", "--alpha", "restored")
        self.assertEqual((p/"restored").read_bytes(), alpha)
        self.assertEqual((p/"raw").stat().st_size, size * 6 if name in ("l1", "n17") else count * 2)
        if lossless:
            self.assertEqual((p/"raw").read_bytes(), samples)

    def test_lossless(self):
        self.check_image("l1", 3851, 3, ["--bits", 16], True)

    def test_native_gpu_dimensions(self):
        for w, h in [(2, 14), (66, 38), (67, 39), (1922, 1082)]:
            samples = os.urandom(w*h*6)
            (self.folder/"src").write_bytes(samples)
            for device in ("d3d12-linalg", "d3d12"):
                with self.subTest(width=w, height=h, device=device):
                    meta = self.cli("enc", "l1", "src", "frame.ipl", "--width", w, "--height", h,
                                    "--bits", 16, "--device", device)
                    self.assertEqual(meta["device"], device)
                    with (self.folder/"frame.ipl").open("rb") as f:
                        tag, width, height = struct.unpack("<4sHH", f.read(8))
                    self.assertTrue(tag.startswith(b"IL"))
                    self.assertEqual((width, height), (w, h))
                    self.cli("dec", "frame.ipl", "dst")
                    self.assertEqual((self.folder/"dst").read_bytes(), samples)

    def test_traditional(self):
        self.check_image("p2", 3851, 3, ["--q", 52])

    def test_neural(self):
        self.check_image("n17", 3851, 39, ["--q", 125])

    def test_fused(self):
        self.check_image("p1", 67, 39, ["--rgb", "--q", 100])

    def test_residual(self):
        self.check_image("p1", 64, 48, ["--rgb", "--q", 18])

    def test_invalid_size(self):
        for w in (0, 262145):
            self.cli("enc", "p1", "src", "out", "--width", w, reject=True)


if __name__ == "__main__":
    unittest.main()
