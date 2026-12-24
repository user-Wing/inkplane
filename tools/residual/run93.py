"""Run the workstation's 4K V1 benchmark from the integration checkout."""
from pathlib import Path
import os
import runpy
import sys

if not __debug__:
    raise SystemExit("Run with assertions enabled")
root = Path(__file__).resolve().parents[2]
lab = root.parent / "Lab/Reports"
wave = lab / "p2-wave-1218-1759"
r8 = lab / "p2-r8-1220"
sys.path[:0] = list(map(str, (r8, root, root/"build/image-env/Lib/site-packages",
                             wave/".train/Lib/site-packages", wave/"teacher/numbered/exp")))
os.chdir(r8)
os.environ.update(IPL_R8_CACHE="1", IPL93_HOME=str(root), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
ffmpeg = Path(os.environ.get("IPL_FFMPEG", r"C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\ffmpeg.exe"))
os.environ["PATH"] = str(ffmpeg.parent) + os.pathsep + os.environ["PATH"]
stages = ("inventory", "fresh", "full", "texture", "candidates", "report", "verify", "page", "decode", "refine")
if len(sys.argv) < 2 or sys.argv[1] not in stages:
    raise SystemExit("Expected stage " + ", ".join(stages))
stage = sys.argv.pop(1)
runpy.run_module("merge93." + stage, run_name="__main__")
