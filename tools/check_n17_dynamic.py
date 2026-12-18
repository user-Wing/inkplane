"""Exercise the shipped image worker across canvas boundaries."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

root = Path(__file__).resolve().parents[1]
exe = root / "build/ipl-image.exe"
with TemporaryDirectory() as tmp:
    raw, code, rec = [Path(tmp)/name for name in ("src.raw", "out.ipl", "rec.raw")]
    for w, h, fmt, bits in [(1, 1, 400, 8), (257, 259, 420, 10), (513, 177, 444, 16),
                             (3842, 2162, 422, 12), (168, 4800, 420, 14),
                             (1, 262144, 420, 10), (262144, 3, 444, 8)]:
        n = w*h + (0 if fmt == 400 else 2 * (w if fmt == 444 else (w+1)//2)
                   * ((h+1)//2 if fmt == 420 else h))
        sample = (1 << (bits-1)).to_bytes(1 if bits == 8 else 2, "little")
        raw.write_bytes(sample*n)
        subprocess.run([exe, "-y", "-f", "rawvideo", "-s", f"{w}x{h}", "-i", raw,
                        "-mode", "neural", "-device", "d3d12-linalg", "-pix_fmt", f"yuv{fmt}",
                        "-depth", str(bits), "-crf", "36", code], check=True)
        assert code.read_bytes()[24] & 4, "fixed canvas used"
        subprocess.run([exe, "-y", "-i", code, "-f", "rawvideo", rec], check=True)
        assert rec.read_bytes() == raw.read_bytes()
