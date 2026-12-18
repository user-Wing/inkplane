import os, subprocess
from pathlib import Path
src = Path.cwd()
glslc = os.environ["GLSLC"]
for name in ("activity","fine"):
    shader,entry = name+".hlsl","main"
    code = subprocess.check_output([
        glslc, "-x", "hlsl", "-fshader-stage=compute", f"-fentry-point={entry}", f"-D{name}_ENTRY", "-DIPL_VK_BACKEND",
        "-fresource-set-binding", "t0", "0", "0", "t1", "0", "1", "u0", "0", "2", "b0", "0", "3",
        "-O", "-mfmt=c", src / shader, "-o", "-",
    ], text=True)
    (src / (name+".spv.h")).write_text(f"static constexpr uint32_t {name}Code[] = {code};")
