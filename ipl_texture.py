"""Byte-exact entropy selection for the final ICRJ layer of a picture."""
from pathlib import Path
import subprocess
import sys
import tempfile
from zlib import crc32


def worker():
    if getattr(sys, "frozen", False):
        path = Path(sys.executable).with_name("ipl-texture.exe")
        return path if path.is_file() else path.parent / "residual/entropy6/entropy.exe"
    return Path(__file__).resolve().parent / "build/residual/entropy6/entropy.exe"


def suffix(blob):
    start = None
    pos = blob.find(b"ICRJ")
    while pos >= 0:
        if (pos + 14 <= len(blob) and int.from_bytes(blob[pos+4:pos+8], "little") == len(blob)-pos-12
                and int.from_bytes(blob[pos+8:pos+12], "little") == crc32(blob[pos+12:])):
            if start is not None:
                return None
            start = pos
            for magic in (b"IPF1", b"IPW2"):
                if start >= 5 and blob[start-5:start-1] == magic:
                    start -= 5
        pos = blob.find(b"ICRJ", pos+1)
    return start


def transcode(data, mode):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path / "in").write_bytes(data)
        subprocess.run([worker(), "transcode", str(mode), "in", "-", "out", "-"],
                       cwd=path, check=True, capture_output=True, timeout=90)
        return (path / "out").read_bytes()


def restore(data):
    if not data or data[0] not in (0, 2, 4, 5, 6):
        raise ValueError("Invalid texture selector")
    if not data[0]:
        return data[1:]
    off = suffix(data[1:])
    if off is None:
        raise ValueError("Missing texture payload")
    if not worker().is_file():
        raise ValueError("This I1 picture requires ipl-texture.exe")
    body = transcode(data[:1]+data[1+off:], 0)
    return data[1:1+off]+body


def choose(raw, *, thorough=False):
    """Count the selector even when the original stream wins."""
    off = suffix(raw)
    fallback = bytes(1)+raw
    if off is None or len(raw)-off < 384 or not worker().is_file():
        return fallback
    size = len(raw)-off
    modes = (2, 4, 5, 6) if thorough else ((2, 5) if size >= 60000 else (2,))
    best = fallback
    for mode in modes:
        try:
            coded = transcode(raw[off:], mode)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            continue
        if coded[:1] != bytes([mode]) or len(coded)+off >= len(best):
            continue
        proposal = coded[:1]+raw[:off]+coded[1:]
        if suffix(proposal[1:]) == off:
            best = proposal
    if best[0]:
        try:
            if restore(best) != raw:
                return fallback
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            return fallback
    return best
