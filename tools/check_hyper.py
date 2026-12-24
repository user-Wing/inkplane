"""CPU-only N17R hyperprior checks. Run after tools/build_hyper.cmd."""
from hashlib import sha256
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ipl_hyper as hyper
import ipl_adaptive
import fusion


class Hyper(unittest.TestCase):
    def test_passthrough(self):
        for raw in (b"N17C" + bytes(512), b"N17R", b"unknown"):
            self.assertEqual(hyper.squeeze(raw), raw)
            self.assertEqual(hyper.restore(raw), raw)

    def test_bad_extent(self):
        for raw in (b"IZP1", b"IZP1" + bytes(512)):
            with self.assertRaises(ValueError):
                hyper.restore(raw)

    def test_zero_channels(self):
        # All channels inactive, empty rANS payload at its terminal state.
        self.check_roundtrip(bytes(32) + struct.pack("<Q", 1 << 31))

    def test_one_channel(self):
        # IZP1 known answer for Z[0,35,59] = 1 and zeros everywhere else.
        self.check_roundtrip(b"\x01" + bytes(31) + bytes.fromhex("731a0c4b24a60c00"))

    def check_roundtrip(self, packed):
        z = hyper._transcode(packed, 1 << 20, True)
        self.assertGreater(len(z), len(packed) + 8)
        payload = z + bytes(8)
        header = struct.pack("<4sII", b"N17R", (95 << 22) | len(z), 8)
        header += sha256(payload).digest() + bytes(384)
        raw = header + payload
        wire = b"IZP1" + struct.pack("<I", len(packed)) + header + packed + bytes(8)
        self.assertEqual(hyper.squeeze(raw), wire)
        self.assertEqual(hyper.restore(wire), raw)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "tile"
            for side, detail in ((120, b""), (468, b""), (468, b"ICRT"+bytes(48))):
                fusion.pack(path, fusion.W, fusion.H, raw, bytes(side), detail, uhd_detail=bool(detail))
                packet = path.read_bytes()
                encoded = ipl_adaptive.wrap(0, packet, wire)
                self.assertEqual(len(encoded), len(packet)+1-len(raw)+len(wire))
                recovered = ipl_adaptive.unwrap(encoded)[1]
                self.assertEqual(recovered, packet)
                path.write_bytes(recovered)
                self.assertEqual(fusion.unpack(path)[2:], (raw, bytes(side), detail))
        for bad in (wire[:-1], wire + b"!", wire[:-1] + b"!", wire[:-16] + bytes(16)):
            with self.assertRaises(ValueError):
                hyper.restore(bad)
        with patch.object(hyper, "_codec", side_effect=OSError()):
            self.assertEqual(hyper.squeeze(raw), raw)
            with self.assertRaises(RuntimeError):
                hyper.restore(wire)


if __name__ == "__main__":
    unittest.main()
