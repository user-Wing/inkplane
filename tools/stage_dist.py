"""Publish a self-contained GUI directory and its matching ZIP under dist/."""
from datetime import datetime
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

root = Path(__file__).resolve().parents[1]
build = root / "build"
dist = root / "dist"
label = os.environ.get("IPL_DIST_LABEL", "GUI")
if not re.fullmatch(r"[A-Za-z0-9_-]+", label):
    raise ValueError("IPL_DIST_LABEL must use letters, digits, underscores or hyphens")
release = f"InkPlane-{datetime.now():%Y%m%d-%H%M%S}-{label}-win64"
dist.mkdir(exist_ok=True)

with TemporaryDirectory(dir=build) as work:
    out = Path(work) / release
    out.mkdir()
    for name in ("InkPlane.exe", "ipl-image.exe", "ink-d3d.exe", "ipl-plane.exe"):
        shutil.copy2(build / name, out)
    for name in ("ipl-ties.exe", "ipl-edge.exe", "ipl-pipe.exe"):
        shutil.copy2(build / name, out)
    texture = build / "residual/entropy6/entropy.exe"
    if texture.is_file():
        shutil.copy2(texture, out / "ipl-texture.exe")
    if (build / "ipl-pipe.cubin").is_file():
        shutil.copy2(build / "ipl-pipe.cubin", out)
    if (build / "ipl-r5.dll").is_file():
        shutil.copy2(build / "ipl-r5.dll", out)
    if (build / "ipl-hyper.dll").is_file():
        shutil.copy2(build / "ipl-hyper.dll", out)
    for name in ("image-runtime", "neural"):
        shutil.copytree(build / name, out / name)
    for name in ("LICENSE", "THIRD-PARTY-NOTICES.md", "src/AVM-LICENSE", "src/AVM-PATENTS",
                 "docs/image.zh.md", "docs/LinAlg.zh.md"):
        shutil.copy2(root / name, out)
    shutil.copy2(root / "zlib/LICENSE", out / "zlib-LICENSE")
    shutil.copy2(root / "docs/ipl.zh.txt", out / "使用说明.txt")

    if os.environ.get("VULKAN_SDK"):
        shutil.copy2(build / "ink-vk.exe", out)
    if os.environ.get("JXL_DIR"):
        for name in ("ipl.exe", "ipl-jxl.exe"):
            shutil.copy2(build / name, out)
        shutil.copytree(Path(os.environ["JXL_DIR"]) / "licenses", out / "jxl-licenses")
        if (build / "README.ijg").is_file():
            for name in ("README.ijg", "jpeg-LICENSE.md"):
                shutil.copy2(build / name, out)
    if os.environ.get("INK_AGILITY"):
        shutil.copytree(build / "agility", out / "agility")
        for name in ("LICENSE.txt", "LICENSE-CODE.txt"):
            shutil.copy2(Path(os.environ["INK_AGILITY"]).parents[1] / name, out / "agility")
    if os.environ.get("IPL_LICENSES"):
        for name in ("HPCM-LICENSE", "ryg_rans-LICENSE"):
            shutil.copy2(Path(os.environ["IPL_LICENSES"]) / name, out)

    archive = Path(work) / (release + ".zip")
    with ZipFile(archive, "x", ZIP_DEFLATED, compresslevel=5) as package:
        for path in sorted(out.rglob("*")):
            if path.is_file():
                package.write(path, path.relative_to(work))
    with ZipFile(archive) as package:
        bad = package.testzip()
        if bad:
            raise ValueError(f"ZIP integrity check failed: {bad}")
    archive.rename(out / archive.name)
    out.rename(dist / release)
print(dist / release / "InkPlane.exe")
print(dist / release / archive.name)
