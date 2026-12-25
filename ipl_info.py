"""Inspect the decoded raster layout without decoding or reading image payloads."""
import subprocess
from pathlib import Path
from struct import Struct

import fusion
import progressive


def inspect(path: Path) -> dict:
    """Read the first tile's headers. The decoder verifies payloads and CRCs."""
    with Path(path).open("rb") as f:
        pos, end = 0, f.seek(0, 2)

        def read(offset, fmt):
            header = Struct("<" + fmt)
            if offset + header.size > end:
                raise ValueError("Truncated IPL header")
            f.seek(offset)
            data = f.read(header.size)
            if len(data) != header.size:
                raise ValueError("Truncated IPL header")
            return header.unpack(data)

        outer = None
        tag, = read(pos, "4s")
        if tag == progressive.MAGIC:
            outer = progressive._info(*read(4, "III"))
            size, = read(progressive.HEADER.size, "I")
            pos = progressive.HEADER.size + progressive.RECORD.size
            if not 0 < size <= min(end - pos, 256 << 20):
                raise ValueError("Invalid IPG2 first record")
            end = pos + size
            tag, = read(pos, "4s")

        alpha = tag == b"ILA1"
        if alpha:
            aw, ah, depth, mode, size = read(pos + 4, "HHBBI")
            pos += 14
            if depth not in (1, 8, 16) or mode > 2 or pos + size + 4 >= end:
                raise ValueError("Invalid ILA1 header")
            end = pos + size
            tag, = read(pos, "4s")

        if tag in fusion.MAGICS:
            rgb = tag not in (b"IPJ1", b"IPJ2", b"IPJ3", b"IPJ4", b"IPJ5")
            kind = "neural" if rgb else "fusion"
            bits = 16 if rgb else 10
            w, h, size = fusion.W, fusion.H, end - pos
            if tag not in fusion.PROFILES:
                w, h, size = read(pos + 4, "HHI")
                pos += 12
                extra = end - pos - size - 4 - (fusion.LOCAL_SIZE if tag in (b"IPJ4", b"IPJ5") else 0 if rgb else 468)
                if w > fusion.W or h > fusion.H or (extra <= 0 if tag in (b"IPJ2", b"IPJ3", b"IPJ5") else extra != 0):
                    raise ValueError("Invalid neural envelope")
            profile, z, y = read(pos, "4sII")
            step = z >> 22
            z &= (1 << 22) - 1
            if (profile not in (*fusion.PROFILES, *fusion.COLOR_PROFILES) or (step and not 25 <= step <= 800)
                    or min(z, y) < 8 or (76 if profile == b"N17S" else 428) + z + y != size or size > 128 << 20):
                raise ValueError("Invalid N17 header")
        elif tag in (b"ILL1", b"ILB1", b"ILB2", b"ILM1", b"ILP1", b"ILG1", b"ILR1", b"ILJ1", b"ILJ2", b"ILS1", b"ILS2", b"ILS3"):
            kind = "lossless"
            w, h, bits = read(pos + 4, "HHB")
            rgb = True
            if tag in (b"ILS1", b"ILS2", b"ILS3") and bits != 8:
                raise ValueError("Invalid spatial depth")
            if tag == b"ILG1":
                bits = 16  # The grid layout stores a checksum at byte 8.
                if w % 2 or h % 2:
                    raise ValueError("Invalid ILG1 dimensions")
            if (end - pos < (15 if tag == b"ILR1" else 18) or bits not in (8, 10, 16)
                    or (tag == b"ILB2" and bits != 16) or (tag == b"ILL1" and bits == 8)):
                raise ValueError("Invalid RGB header")
        elif tag in (b"ICR5", b"ICR8", b"ICR9"):
            kind, rgb, bits = "traditional", False, 10
            size, n = read(pos + 4, "I4xH")
            if size != end - pos - 12 or not 0 < n <= 1024 or 14 + n >= end - pos:
                raise ValueError("Invalid compact IPL header length")
            header, = read(pos, f"{14 + n}s")
            try:
                dims = subprocess.check_output([fusion.BUILD / "ink-d3d.exe", "compact-info"],
                                               input=header, stderr=subprocess.PIPE)
                w, h = map(int, dims.split())
            except (subprocess.CalledProcessError, ValueError) as error:
                raise ValueError("Invalid compact IPL header") from error
        elif tag == b"ICL1":
            kind = "legacy"
            w, h, raw, icc, n = read(pos + 8, "HHII5xB")
            fmt, = read(pos + 26, f"{n}s")
            if fmt not in (b"rgb48le", b"yuv420p10le") or pos + 26 + n + icc >= end:
                raise ValueError("Unsupported ICL1 raster")
            rgb = fmt == b"rgb48le"
            bits = 16 if rgb else 10
            if raw != progressive._size(w, h, progressive.RGB if rgb else progressive.YUV):
                raise ValueError("Invalid ICL1 dimensions")
        else:
            # Follow the optional headers in decodeFrame order, never scan entropy data.
            kind = "traditional"
            if tag in (b"ICR1", b"ICR3", b"ICR4"):
                if read(pos + 4, "I")[0] != end - pos - 12:
                    raise ValueError("Invalid restoration length")
                pos += 12 + (192 if tag == b"ICR1" else 448)
            if read(pos, "4s")[0] in (b"IXR1", b"IXR7", b"IXR8"):
                pos += 8
            for prefix in (b"IRU1", b"ISF", b"IPG1"):
                if read(pos, "4s")[0].startswith(prefix):
                    pos += 8 + read(pos + 4, "I")[0]
            if read(pos, "4s")[0] == b"ICF1":
                pos += 16 + read(pos + 8, "I")[0]
            core, bits, w, h, y, u, v = read(pos, "4sxB2xHHIII")
            if core not in (b"IC3S", b"IC3L") or bits != 10 or min(y, u, v) == 0 or pos + 28 + y + u + v != end:
                raise ValueError("Unsupported IPL frame or invalid IC3 header")
            rgb = False

        limit = 1 << 29 if tag == b"ICL1" else 50_000_000
        if tag == b"ILJ2":
            limit = 64 << 20
        if not w or not h or w * h > limit:
            raise ValueError("Invalid IPL dimensions")
        if alpha and (aw, ah) != (w, h):
            raise ValueError("ILA1 color dimensions differ")
        pw = ph = 0
        if outer:
            _, _, tw, th, _ = next(progressive._tiles(outer))
            padded = max(12, (tw + 3) & ~3), max(12, (th + 3) & ~3)
            if ((rgb, alpha) != (outer["rgb"], outer["alpha"]) or
                    ((w, h) != (tw, th) and not (tag.startswith(b"IL") and (w, h) == padded))):
                raise ValueError("IPG2 first tile layout differs")
            w, h = outer["width"], outer["height"]
            pw, ph = outer["preview_width"], outer["preview_height"]
        return dict(width=w, height=h, rgb=rgb, alpha=alpha, bits=bits, kind=kind,
                    preview_width=pw, preview_height=ph)
