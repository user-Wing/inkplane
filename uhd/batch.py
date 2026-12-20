"""Encode a CSV list of 3840x2160 yuv420p10le frames on persistent P2 lanes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import local

import numpy as np

from . import BUILD, FRAME, _pipe_options


def batch(rows, preset, lanes, workers):
    """Yield one profile per (source, Q, output) row, in input order."""
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("INK_", "INKPLANE_", "IPC1_"))}
    env.update(_pipe_options(preset), INK_PIPE="2", INK_D3D12_LINALG="1", INK_X_MATRIX_MRL="1")
    state, active = local(), []

    def encode(row):
        source, q, output = row
        if not 1 <= q <= 512 or source.stat().st_size != FRAME or np.memmap(source, "<u2", "r").max() > 1023:
            raise ValueError(f"Invalid UHD input or quantizer: {source}")
        if output.exists():
            raise FileExistsError(output)
        if not hasattr(state, "proc"):
            state.proc = subprocess.Popen([BUILD / "ipl-pipe.exe", "batch-fine", "d3d12", "-"],
                                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env,
                                          text=True, encoding="mbcs")
            active.append(state.proc)
        # Publish a complete packet only. Windows rename also rejects a racing writer.
        with TemporaryDirectory(dir=output.parent) as tmp:
            packet = Path(tmp) / "packet"
            fields = (3840, 2160, q, workers, 2, "p2", source, packet, "-")
            proc = state.proc
            proc.stdin.write(" ".join(json.dumps(str(x), ensure_ascii=False) for x in fields) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError(f"Encoder failed for {source}")
            profile = json.loads(line)
            profile["output"] = str(output)
            profile["bytes"] = packet.stat().st_size
            packet.rename(output)
            return profile

    try:
        with ThreadPoolExecutor(lanes) as pool:
            yield from pool.map(encode, rows)
    finally:
        for proc in active:
            proc.stdin.close()
            proc.wait()
            proc.stdout.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preset", choices=("p2-fast", "p2-vote", "p2-fine"))
    parser.add_argument("manifest", type=Path, help="CSV with input,q,output relative to the manifest")
    parser.add_argument("--lanes", type=int, default=12)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    root = args.manifest.resolve().parent
    with args.manifest.open(encoding="utf-8-sig", newline="") as file:
        entries = [(root / r["input"], int(r["q"]), root / r["output"]) for r in csv.DictReader(file)]
    for info in batch(entries, args.preset, args.lanes, args.workers):
        print(json.dumps(info), flush=True)
