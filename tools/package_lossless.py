"""Package the Windows /mini build and its notices from the same SDKs used to compile it."""
import os
from pathlib import Path
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile

root = Path(__file__).resolve().parents[1]
build = root / "build"
exe = build / "ipl.exe"
jxl = Path(os.environ["JXL_DIR"]) / "licenses"
help_text = subprocess.check_output([exe, "--help"])
linalg = b"|d3d12-linalg" in help_text
licenses = [root / "LICENSE", root / "zlib/LICENSE", *sorted(jxl.glob("LICENSE*"))]
if b"image.jpg" in help_text:
    licenses.extend([build / "README.ijg", build / "jpeg-LICENSE.md"])
if not (jxl / "LICENSE.libjxl").is_file():
    raise SystemExit("Expected libjxl notices in JXL_DIR/licenses")
if linalg:
    sdk = Path(os.environ["INK_AGILITY"]).parents[1]
    licenses.extend([sdk / "LICENSE.txt", sdk / "LICENSE-CODE.txt"])

notices = []
for path in licenses:
    label = "InkPlane" if path.parent == root else path.parent.name
    notices.append(f"=== {label}/{path.name} ===\n\n" + path.read_text(encoding="utf-8-sig"))
name = "IPL-Lossless-Windows-x64" + ("-LinAlg" if linalg else "")
output = build / (name + ".zip")
with ZipFile(output, "w", ZIP_DEFLATED, compresslevel=9) as package:
    package.write(exe, "ipl.exe")
    if linalg:
        package.write(build / "agility/D3D12Core.dll", "agility/D3D12Core.dll")
        package.write(root / "docs/LinAlg.zh.md", "LinAlg.zh.md")
    package.writestr("使用说明.txt", (root / "docs/ipl.zh.txt").read_text(encoding="utf-8").encode("utf-8-sig"))
    package.writestr("LICENSES.txt", "\n\n".join(notices).encode("utf-8-sig"))
print(output)
