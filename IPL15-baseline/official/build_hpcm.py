"""Build the two upstream HPCM entropy extensions and select CPU model allocation."""
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent / "LIC-HPCM"
model = root / "src/models/HPCM_Large.py"
revision = "6d88b8a98f92683600ae695eb65504bd19324192"
code = subprocess.check_output(["git", "show", f"{revision}:src/models/HPCM_Large.py"], cwd=root)
cuda = b"torch.ones((1, M*3, 1, 1), device='cuda')"
cpu = b"torch.ones((1, M*3, 1, 1), device='cpu')"
if code.count(cuda) == 1:
    model.write_bytes(code.replace(cuda, cpu))
elif code.count(cpu) != 1:
    raise ValueError("Unexpected HPCM model revision")

entropy = root / "src/entropy_models"
build = entropy / "entropy_coders/unbounded_rans"
env = os.environ.copy()
if os.name == "nt":
    setup = build / "setup.py"
    source = setup.read_bytes()
    setup.write_bytes(source.replace(b"[str(s) for s in", b"[str(s.relative_to(cwd)) for s in"))
    env["CL"] = "/std:c++17 /O2 /utf-8"
subprocess.run([sys.executable, "setup.py", "build_ext", "--build-lib", str(entropy)], cwd=build, check=True, env=env)
