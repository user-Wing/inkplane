"""Exercise the native block stream without external images or Python packages."""
from hashlib import sha256
from pathlib import Path
from random import Random
import subprocess
from tempfile import TemporaryDirectory

root = Path(__file__).resolve().parents[1]
exe = root / "build/ink-d3d.exe"


def check(w, h, bits, pixels, expected=None):
    src.write_bytes(pixels)
    subprocess.run([exe, "enc-lossless", str(w), str(h), str(bits), "l1-cpu", src, packet], check=True)
    data = packet.read_bytes()
    if expected and data[:4] != expected:
        raise ValueError(f"Expected {expected}, got {data[:4]}")
    if data[8] != bits or len(data) > 14 + (3*w*h*bits + 7)//8:
        raise ValueError("Wrong bit depth or larger than packed RGB")
    subprocess.run([exe, "dec", "2", packet, decoded], check=True)
    if sha256(decoded.read_bytes()).digest() != sha256(pixels).digest():
        raise ValueError("Pixel mismatch")
    if data[:4] == b"ILR1":
        packet.write_bytes(data[:-1])
        if not subprocess.run([exe, "dec", "2", packet, decoded], stderr=subprocess.DEVNULL).returncode:
            raise ValueError("Accepted truncated raster")


with TemporaryDirectory() as directory:
    src, packet, decoded = [Path(directory) / name for name in ("input.rgb", "test.ipl", "output.rgb")]
    rng = Random(42)
    for depth in (8, 10, 16):
        for w, h in [(1, 1), (15, 13), (257, 193)]:
            samples = b"".join(rng.getrandbits(depth).to_bytes(2, "little") for _ in range(3*w*h))
            check(w, h, depth, samples, b"ILR1")
    colors = [b"".join(bytes((v, 0)) for v in rng.randbytes(3)) for _ in range(256)]
    raster = b"".join(colors[v] for v in rng.randbytes(1024*1024))
    for height in (1023, 1024):
        check(1024, height, 8, raster[:1024*height*6], b"ILP1")
    replicated = rng.randbytes(3*97*109)
    rgb = bytearray(len(replicated)*2)
    rgb[::2] = rgb[1::2] = replicated
    check(97, 109, 16, rgb)
    rgb[0] ^= 1
    check(97, 109, 16, rgb)
print("Lossless depth checks passed")
