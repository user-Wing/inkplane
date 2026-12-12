"""Build the standalone x64 Vulkan lossless codec with glslc and the Vulkan SDK."""
import os
import sys
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[1]
src = root / "src"
out = root / "build"
out.mkdir(exist_ok=True)
sdk = Path(os.environ.get("VULKAN_SDK", ""))
windows = os.name == "nt"
glslc = os.environ.get("GLSLC", str(sdk / "Bin/glslc.exe") if windows else "glslc")
names = "lift classify gather reweight gram reduceGram emit waveAvg activityMap tokens"
training = "mmForward mmLoss mmBackward mmAdam".split()
header = ["#define SPV(name) {#name, name##Code, sizeof(name##Code)}"]
for name in names.split() + training + ["activity", "fine"]:
    traditional = name in ("activity", "fine")
    shader = f"{name}.hlsl" if traditional else "mmax.hlsl" if name in training else "lossless.hlsl"
    entry = "main" if traditional else name
    code = subprocess.check_output([
        glslc, "-x", "hlsl", "-fshader-stage=compute", f"-fentry-point={entry}", f"-D{name}_ENTRY", "-DIPL_VK_BACKEND",
        "-fresource-set-binding", "t0", "0", "0", "t1", "0", "1", "u0", "0", "2", "b0", "0", "3",
        "-O", "-mfmt=c", src / shader, "-o", "-",
    ], text=True)
    header.append(f"static constexpr uint32_t {name}Code[] = {code};")
(out / "lossless_spv.hpp").write_text("\n".join(header))
if sys.argv[1:] == ["--shaders-only"]:
    raise SystemExit(0)
if windows:
    zlib = Path(os.environ.get("ZLIB_DIR", root / "zlib"))
    sources = "adler32 crc32 deflate trees zutil compress inflate inftrees inffast uncompr".split()
    subprocess.run(["cl", "/nologo", "/O2", "/MT", "/c", *(zlib / f"{s}.c" for s in sources)],
                   cwd=out, check=True)
    cmd = ["cl", "/nologo", "/O2", "/Ob3", "/fp:precise", "/EHsc", "/std:c++17", "/MT", "/utf-8",
           "/arch:AVX2", f"/I{out}", f"/I{zlib}", f"/I{sdk / 'Include'}", src / "lossless_vulkan.cpp",
           *(f"{s}.obj" for s in sources), os.environ.get("VULKAN_LIB", sdk / "Lib/vulkan-1.lib"), "/Fe:ink-vk.exe"]
else:
    cmd = [os.environ.get("CXX", "c++"), "-O3", "-mavx2", "-mfma", "-mf16c", "-msse4.2", "-ffp-contract=off",
           "-std=c++20", "-pthread", f"-I{out}", f"-I{sdk / 'include'}", src / "lossless_vulkan.cpp",
           "-lz", "-lvulkan", "-o", "ink-vk"]
subprocess.run(cmd, cwd=out, check=True)
