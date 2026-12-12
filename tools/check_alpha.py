"""Round-trip generated straight RGBA16 through /mini and the native frame decoder."""
from hashlib import sha256
from pathlib import Path
from struct import pack
import subprocess
import sys
from tempfile import TemporaryDirectory
import zlib

root = Path(__file__).resolve().parents[1]
mini = root / "build/ipl.exe"
cli = [sys.executable, root / "inkplane.py"]
w, h = 129, 67


def chunk(name, data):
    return pack(">I", len(data)) + name + data + pack(">I", zlib.crc32(name + data))


with TemporaryDirectory() as tmp:
    folder = Path(tmp)
    src = folder / "source.png"
    decoded = folder / "decoded.rgba"
    for bits, sample in [(16, lambda i: 17), (1, lambda i: 65535 * (i % 2)),
                         (8, lambda i: 257 * (i % 256)), (16, lambda i: i * 97 % 65536)]:
        pixels = [(i + 1, 65535 - i, i ^ 521, sample(i)) for i in range(w * h)]
        expected = b"".join(pack("<4H", *p) for p in pixels)
        raster = b"".join((b"\x00" if i % w == 0 else b"") + pack(">4H", *p)
                          for i, p in enumerate(pixels))
        src.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", pack(">IIBBBBB", w, h, 16, 6, 0, 0, 0))
                        + chunk(b"IDAT", zlib.compress(raster)) + chunk(b"IEND", b""))
        for preset in ("l1", "l2", "l3", "mmax"):
            packet = folder / (preset + ".ipl")
            subprocess.run([mini, "-p", preset, "--backend", "cpu", src, packet], check=True)
            data = packet.read_bytes()
            if data[:4] != b"ILA1" or data[8] != bits:
                raise ValueError("Unexpected alpha representation")
            subprocess.run([*cli, "dec", packet, decoded], check=True)
            if sha256(expected).digest() != sha256(decoded.read_bytes()).digest():
                raise ValueError("RGBA mismatch")
            packet.unlink()
    broken = bytearray(data)
    broken[-1] ^= 1
    packet.write_bytes(broken)
    dest = folder / "corrupt.png"
    if not subprocess.run([mini, "-d", packet, dest]).returncode or dest.exists():
        raise ValueError("Bad CRC accepted")
print("RGBA16 checks passed")
