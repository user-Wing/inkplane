"""Check dynamic GPU profiles, cross-decoding and standalone preview prefixes."""
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fusion
import ipl_frame
from ipl_color import shapes

PORTABLE = ("vulkan", "d3d12", "d3d11")
CASES = (("neural", "yuv420", 36), ("fusion", "yuv420", 36),
         ("fusion", "yuv420", 12), ("fusion", "yuv444", 36))


def check(folder):
    w, h = 129, 71
    src, dst = folder/"src", folder/"dst"
    references = {}
    for device in (*PORTABLE, "d3d12-linalg"):
        session = fusion.Session(device)
        session.devices = set()
        try:
            for mode, fmt, crf in CASES:
                opt = SimpleNamespace(mode=mode, preset="p1" if mode == "fusion" else "n17",
                                      pix_fmt=fmt, colorspace="ipt", depth=10, crf=crf, progressive=True)
                with src.open("wb") as out:
                    for i, (rows, cols) in enumerate(shapes(w, h, fmt)):
                        y, x = np.indices((rows, cols))
                        (100+((x*5+y*3+i*97) % 800)).astype("<u2").tofile(out)
                name = f"{mode}-{fmt}-{crf}"
                code = folder/f"{device}-{name}.ipl"
                meta = ipl_frame.encode(src, code, w, h, opt, True, session)
                assert session.backend == device and opt.dynamic
                data = code.read_bytes()
                color = mode == "fusion" and fmt == "yuv420"
                profiles = fusion.COLOR_PROFILES if color else fusion.GRAY_PROFILES
                assert profiles[int(device in PORTABLE)] in data
                if color:
                    assert (b"IPJ2" if crf == 12 else b"IPJ1") in data
                prefix = code.with_suffix(".prefix")
                prefix.write_bytes(data[:meta["preview_bytes"]])
                for preview in (True, False):
                    packet = prefix if preview else code
                    info = ipl_frame.decode(packet, dst, True, preview, session)
                    assert (info["width"], info["height"]) == ((65, 36) if preview else (w, h))
                    if not preview:
                        error = np.fromfile(dst, "<u2").astype(float)-np.fromfile(src, "<u2")
                        assert np.abs(error).mean() < 85
                    references[packet] = dst.read_bytes()
                print(device, name, len(data), hashlib.sha256(data).hexdigest()[:16], flush=True)
        finally:
            session.close()
    for device in PORTABLE:
        session = fusion.Session(device)
        try:
            for packet, expected in references.items():
                if packet.name.startswith(("d3d12-linalg-", device+"-")):
                    continue
                ipl_frame.decode(packet, dst, True, packet.suffix == ".prefix", session)
                assert session.backend == device and dst.read_bytes() == expected, (device, packet)
        finally:
            session.close()
    print("Cross-decode passed")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        check(Path(tmp))
