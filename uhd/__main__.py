"""Encode or decode a full-range, centered 3840x2160 yuv420p10le frame."""
import argparse
import hashlib
import json
from pathlib import Path

from . import PRESETS, encode, decode

parser = argparse.ArgumentParser(description=__doc__)
ops = parser.add_subparsers(dest="op", required=True)
enc = ops.add_parser("enc")
enc.add_argument("preset", choices=PRESETS)
enc.add_argument("--q", type=int, required=True)
enc.add_argument("--device", choices=("auto", "cpu", "d3d12", "d3d12-linalg", "vulkan", "d3d11"), default="auto")
dec = ops.add_parser("dec")
for cmd in (enc, dec):
    cmd.add_argument("input", type=Path)
    cmd.add_argument("output", type=Path)
args = parser.parse_args()
if args.output.exists():
    parser.error("Output already exists")
if args.op == "enc":
    data, info = encode(args.input, args.q, args.preset, args.device)
else:
    data, info = decode(args.input.read_bytes()), {}
with args.output.open("xb") as f:
    f.write(data)
print(json.dumps(dict(info, size=len(data), sha256=hashlib.sha256(data).hexdigest())))
