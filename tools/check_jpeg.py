"""Verify /mini JPEG prediction against Pillow RGB8 (requires Pillow)."""
from pathlib import Path
from random import Random
from subprocess import DEVNULL, run
from tempfile import TemporaryDirectory

from PIL import Image

exe = Path(__file__).resolve().parents[1] / "build/ipl.exe"


def roundtrip(src, preset):
    packet, dest = src.with_suffix(".ipl"), src.with_suffix(".decoded.png")
    packet.unlink(missing_ok=True)
    dest.unlink(missing_ok=True)
    run([exe, "-p", preset, "--backend", "cpu", src, packet], check=True, stdout=DEVNULL)
    run([exe, "-d", packet, dest], check=True, stdout=DEVNULL)
    with Image.open(src) as original, Image.open(dest) as actual:
        expected = original.convert("RGB") if src.suffix == ".jpg" else original
        if (actual.size != expected.size or actual.mode != expected.mode or
                actual.tobytes() != expected.tobytes()):
            raise AssertionError((src, preset))
    return packet.read_bytes()


with TemporaryDirectory() as tmp:
    rng = Random(17)
    src = Path(tmp) / "input.jpg"
    for w, h, sampling in [(1, 1, 2), (319, 201, 0), (173, 89, 1), (3843, 77, 2), (65, 2161, 2)]:
        image = Image.frombytes("RGB", (w, h), rng.randbytes(w*h*3))
        image.save(src, quality=94, subsampling=sampling, progressive=sampling == 1)
        normal = roundtrip(src, "l1")
        maximum = roundtrip(src, "mmax")
        if len(maximum) > len(normal):
            raise AssertionError("mmax exceeded l1")
        if (w, h) == (319, 201):
            if normal[:4] != b"ILJ1" or normal[11] != 0x81 or maximum[11] != 0x84:
                raise AssertionError("Expected two-stripe JPEG coding")
        for preset in ("l2", "l3"):
            fast = roundtrip(src, preset)
            if fast[:4] == b"ILJ1" and fast[11] & 128:
                raise AssertionError("Unexpected change to fast JPEG layout")
        for bad in (normal[:-1], normal + b"x", normal[:-1] + bytes([normal[-1] ^ 1])):
            packet = src.with_suffix(".ipl")
            packet.write_bytes(bad)
            if not run([exe, "-d", packet, Path(tmp) / "bad.png"], stderr=DEVNULL).returncode:
                raise AssertionError("Damaged packet accepted")
    # Correlated colors, odd edges and a partial final row of blocks.
    w, h = 743, 483
    pixels = bytes(v & 255 for y in range(h) for x in range(w)
                   for v in (3*x+y, x+2*y, y-x))
    for sampling in range(3):
        Image.frombytes("RGB", (w, h), pixels).save(src, quality=96, subsampling=sampling, progressive=True)
        maximum = roundtrip(src, "mmax")
        normal = roundtrip(src, "l1")
        if normal[:4] != b"ILJ2" or normal[11] != 0x81:
            raise AssertionError("Expected fast full-frame JPEG coding")
        if maximum[:4] != b"ILJ2" or len(maximum) > len(normal):
            raise AssertionError("Expected mixed JPEG coding")
        for bad in (normal[:-1], normal[:400] + b'\x00' + normal[401:], maximum[:400], maximum[:-1], maximum[:11] + b"\x04" + maximum[12:],
                    maximum[:400] + b"\x03" + maximum[401:],
                    maximum[:-1] + bytes([maximum[-1] ^ 1])):
            packet = src.with_suffix(".ipl")
            packet.write_bytes(bad)
            if not run([exe, "-d", packet, Path(tmp) / "bad.png"], stderr=DEVNULL).returncode:
                raise AssertionError("Damaged mixed packet accepted")
    Image.new("L", (123, 43), 127).save(src)
    roundtrip(src, "l1")
    src = Path(tmp) / "boundary.png"
    for size in [(262144, 1), (1, 262144)]:
        Image.new("RGBA", size, (12, 23, 34, 0)).save(src)
        roundtrip(src, "l1")
print("JPEG and IPG2 round trips passed")
