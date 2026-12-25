"""Offline curve and I1 payload tests without neural weights."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ipl_adaptive as adaptive
import ipl_texture as texture
from ipl_select import at93, select93, warning


def pair(name, size):
    common = dict(id="src", route=name, rmse_y=1., u=1., v=1., line=1., glint=1.,
                  p99=1., dark=1., seam=1., rim=1., cambi=0.)
    return [dict(common, file=size, v1=91), dict(common, file=4*size, v1=95)]


class Adaptive(unittest.TestCase):
    def test_rate(self):
        a, b = pair("a", 80)
        self.assertAlmostEqual(at93((a, b))["file"], 160)
        for change in (dict(route="b"), dict(id="new"), dict(v1=95.1), dict(v1=92), dict(file=50)):
            with self.assertRaises(ValueError):
                at93((a, {**b, **change}))

    def test_guard(self):
        ref, target, unsafe = pair("ref", 200), pair("t", 190), pair("x", 50)
        unsafe[1]["v"] *= 1.02
        win, real, smallest, flags = select93(ref, [target, unsafe])
        self.assertEqual((win, real, smallest), (target, target[1], unsafe))
        self.assertEqual(flags["x"], ([], ["v"]))
        self.assertEqual(warning({**ref[0], "cambi": .031, "line": 1.1}, ref[0]), ["line", "cambi"])
        del target[1]["rim"]
        self.assertEqual(select93(ref, [target])[0], ref)

    def test_detail_tags(self):
        base = np.full(adaptive.N*3//2, 512, dtype="<i2")
        raw = b"IPJ3" + bytes(range(32))
        path = unittest.mock.Mock()
        with patch.object(adaptive.np, "fromfile", return_value=base):
            for tag in (2, 3):
                _, restored, combine = adaptive.unwrap(adaptive.wrap(tag, raw))
                self.assertEqual(restored, raw)
                self.assertEqual(combine(path, base.tobytes()), base.tobytes())
            payload = adaptive.wrap(0, raw)
            wire = bytes([32]) + bytes(240) + payload[1:]
            _, restored, combine = adaptive.unwrap(wire)
            self.assertEqual(restored, raw)
            self.assertEqual(combine(path, base.tobytes()), base.tobytes())

    def test_color_fields_before_native_skip(self):
        uhd = adaptive.uhd
        masks = []

        def emit(work, engine, command, *args, options=None):
            self.assertEqual(engine, "pipe")
            if command == "enc-fine-d3d12":
                self.assertEqual(args[3:5], (1, 1))
                self.assertEqual((options["INK_X_SURFACE"], options["INK_FIELD_LIMIT"]), ("3", "256"))
                self.assertNotIn("INK_X_REVERSE_QUANT", options)
                masks.append(options["INK_FIELD_MASK"])
            if command == "compact-header":
                size = 20 if masks[-1] == "31" else 17
                (work / "short").write_bytes(b"ICRE" + bytes(size))

        with TemporaryDirectory() as tmp, patch.object(uhd, "_run", emit):
            self.assertEqual(uhd._color(Path(tmp), 63, "auto")[0], b"ICRH" + bytes(20))
            self.assertEqual(masks, ["31"])
            self.assertEqual(uhd._color(Path(tmp), 64, "d3d12")[0], b"ICRH" + bytes(17))
            self.assertEqual(masks, ["31", "31", "0"])
            with self.assertRaises(ValueError):
                uhd._color(Path(tmp), 38, "cpu")

    def test_pure_uses_regional_search(self):
        uhd = adaptive.uhd
        with TemporaryDirectory() as tmp, patch.object(uhd, "_ties", return_value=(b"", {})) as ties:
            src = Path(tmp) / "frame"
            with src.open("wb") as fp:
                fp.truncate(uhd.FRAME)
            for preset in ("p1-ties", "p1-pure"):
                uhd.encode(src, 49, preset, "d3d12")
                self.assertEqual(ties.call_args.kwargs["pure"], preset == "p1-pure")

    def test_selection_without_worker(self):
        with patch.object(texture, "worker", return_value=Path("missing.exe")):
            for tag, sig in enumerate((b"IPJ1", b"ICRJ", b"IPJ3", b"IPJ3")):
                raw = sig + bytes(range(32))
                packet = adaptive.wrap(tag, raw)
                kind, out, turn = adaptive.unwrap(packet)
                self.assertEqual((out, len(packet)), (raw, len(raw)+1))
                self.assertEqual(kind == "traditional", tag == 1)
                self.assertEqual(bool(turn), tag >= 2)
        for bad in (b"", bytes([7])*32, bytes([32])*32, bytes(40)):
            with self.assertRaises(ValueError):
                adaptive.unwrap(bad)


if __name__ == "__main__":
    unittest.main()
