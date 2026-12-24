"""Offline curve and I1 payload tests without neural weights."""
from hashlib import sha256
import struct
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

    def test_multiple_file_trials_can_skip_oversized_base(self):
        fusion = adaptive.fusion
        session = fusion.Session("cpu")
        jobs = []

        def run(job, src, dst):
            self.assertFalse(dst.exists())
            jobs.append(job)
            dst.write_bytes(b"N17B" + bytes(500))

        session.run = run
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            for step in (150, 95):
                (work / "full.rgb16").touch()
                accepted = fusion.encode(session, work/"source.rgb16", work/"out", work,
                                         fusion.W, fusion.H, 90, True, True, None,
                                         neural_step=step, admit_base=lambda data: len(data) < 500)
                self.assertFalse(accepted)
                self.assertFalse((work / "full.rgb16").exists())
            self.assertEqual(jobs, ["encode:150", "encode:95"])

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

    def test_compact_ipj_crc(self):
        fusion, hyper = adaptive.fusion, adaptive.ipl_hyper
        z, y, packed = bytes(64), bytes(8), bytes(40)
        net = struct.pack("<4sII", b"N17R", len(z), len(y)) + sha256(z+y).digest() + bytes(384) + z + y
        side = bytes(468)

        def transcode(data, capacity, unpack):
            self.assertEqual(data, packed if unpack else z)
            return z if unpack else packed

        with TemporaryDirectory() as tmp, patch.object(hyper, "_transcode", transcode):
            path = Path(tmp)/"tile.ipl"
            compact = hyper.squeeze(net)
            self.assertEqual(compact[:4], b"IZP1")
            for magic, detail in ((b"IPJ1", b""), (b"IPJ3", b"IPR5"+bytes(16))):
                fusion.pack(path, fusion.W, fusion.H, net, side, detail, uhd_detail=bool(detail))
                raw = path.read_bytes()
                self.assertEqual(raw[:4], magic)
                wire = adaptive.wrap(0, raw, compact)
                self.assertEqual(len(wire), 1 + len(raw) - len(net) + len(compact))
                _, restored, _ = adaptive.unwrap(wire)
                self.assertEqual(restored, raw)
                path.write_bytes(restored)
                self.assertEqual(fusion.unpack(path), (fusion.W, fusion.H, net, side, detail))
                # I1 carries the original IPJ checksum directly after the selector.
                damaged = wire[:1] + bytes([wire[1] ^ 1]) + wire[2:]
                path.write_bytes(adaptive.unwrap(damaged)[1])
                with self.assertRaisesRegex(ValueError, "CRC"):
                    fusion.unpack(path)

    def test_color_fields_before_native_skip(self):
        uhd = adaptive.uhd
        masks = []

        def emit(work, engine, command, *args, options=None):
            self.assertEqual(engine, "pipe")
            if command in ("enc-fine-d3d12", "enc-fine"):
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
            self.assertEqual(uhd._color(Path(tmp), 38, "cpu")[1]["device"], "cpu")
            self.assertEqual(masks[-1], "31")

    def test_fine_r5_keeps_copy_tools_and_screen_phase(self):
        uhd = adaptive.uhd
        def emit(work, engine, command, *args, options, stdin):
            self.assertEqual(int(options["INK_X_MASK"]) & 0xe000, 0xe000)
            self.assertEqual(options["INK_P2_ENTROPY"], "1")
            self.assertNotIn("INK_P2_FAST", options)
            (work / "packet").write_bytes(b"ICRT" + bytes(20))
            return b'{"period":1}' if screen else b'{}'

        with TemporaryDirectory() as tmp, patch.object(uhd, "_run", emit):
            for screen, q, magic in ((False, 9, b"IPR5"), (False, 8, b"ICRT"), (True, 90, b"ICRT")):
                pkt, _ = uhd._pipe(Path(tmp), q, "fine-r5", "cpu")
                self.assertEqual(pkt[:4], magic)
        self.assertEqual(int(uhd._pipe_options("preset2")["INK_X_MASK"]) & 0xe000, 0)

    def test_p1_r5_bypasses_native_finish(self):
        uhd = adaptive.uhd
        def run(work, name, command, *args):
            data = (work / args[-2]).read_bytes()
            if command == "dec":
                self.assertEqual((name, data), ("ties" if prefix else "pipe", prefix + raw + b"body"))
                (work / args[-1]).write_bytes(b"\x01\0")
            else:
                self.assertEqual((name, command, data), ("pipe", "finish-r5", b"\x02\0"))
                (work / args[-1]).write_bytes(b"\x03\0")

        with patch.object(uhd, "FRAME", 2), patch.object(uhd, "_run", run):
            for prefix in (b"IMH3", b""):
                for tag, raw in ((b"ICRH", b"ICRE"), (b"ICRP", b"ICRM")):
                    packet = b"IRP5" + (49).to_bytes(2, "little") + prefix + tag + b"body"
                    with patch("uhd.r5.restore", return_value=b"\x02\0") as restore:
                        self.assertEqual(uhd.decode(packet, cpu=True), b"\x03\0")
                        restore.assert_called_once_with(b"\x01\0", 49, True, None)
        for q in (0, 8, 513):
            with self.assertRaises(ValueError):
                uhd.decode(b"IRP5"+q.to_bytes(2, "little")+b"ICRH", cpu=True)

    def test_pure_uses_regional_search(self):
        uhd = adaptive.uhd
        with TemporaryDirectory() as tmp, patch.object(uhd, "_ties", return_value=(b"", {})) as ties:
            src = Path(tmp) / "frame"
            with src.open("wb") as fp:
                fp.truncate(uhd.FRAME)
            for preset in ("p1-ties", "p1-pure", "p1-direct"):
                uhd.encode(src, 49, preset, "d3d12")
                self.assertEqual(ties.call_args.kwargs["pure"], preset == "p1-pure")
                self.assertEqual(ties.call_args.kwargs["direct"], preset == "p1-direct")

    def test_dark_offsets_keep_fixed_bins(self):
        uhd = adaptive.uhd
        rec = np.full(adaptive.N*3//2, 512, "<i2")
        rec[0] = rec[32] = rec[adaptive.N-1] = 120
        src = rec.copy()
        src[0], src[32], src[adaptive.N-1] = 117, 123, 112
        src[adaptive.N:] += 2
        table = uhd.bias.fit(src, rec)
        self.assertTrue(np.array_equal(uhd.bias.apply(rec, table), src))
        rec[0] = src[0] = 128
        self.assertTrue(np.array_equal(uhd.bias.apply(rec, table), src))
        for damaged in (table[:-1], table + b"!", bytes(20)):
            with self.assertRaises(ValueError):
                uhd.bias.apply(rec, damaged)
        with self.assertRaises(ValueError):
            uhd.decode(b"IDB1" + bytes(4) + b"IDB1" + bytes(4))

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
