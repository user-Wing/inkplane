"""CPU adapters for the frozen BT.709 full-range yuv420p10le input."""
from argparse import ArgumentParser
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "weights"
# Width, height and model ID travel with each file. HPCM also frames its two entropy streams.
HEAD = struct.Struct(">4sBHH")
HPCM_Q = {1:"0.025", 2:"0.0483", 3:"0.0035"}
FFMPEG = "ffmpeg"
SCALE = "scale=flags=bicubic+accurate_rnd+bitexact:in_range=pc:out_range=pc:in_color_matrix=bt709:out_color_matrix=bt709:in_chroma_loc=center:out_chroma_loc=center"


def rgb_convert(data, w, h, input_fmt, output_fmt):
    args = [FFMPEG, "-v", "error", "-threads", "1", "-filter_threads", "1",
            "-f", "rawvideo", "-video_size", f"{w}x{h}", "-pixel_format", input_fmt,
            "-color_range", "pc", "-colorspace", "bt709", "-chroma_sample_location", "center",
            "-i", "pipe:0", "-vf", SCALE+",format="+output_fmt, "-frames:v", "1",
            "-threads", "1", "-pix_fmt", "+"+output_fmt, "-f", "rawvideo", "pipe:1"]
    return subprocess.run(args, input=data, capture_output=True, check=True).stdout


def load_model(magic, q):
    if magic == b"HPL1":
        sys.path.insert(0, str(ROOT / "LIC-HPCM"))
        from src.models.HPCM_Large import HPCM
        net = HPCM().eval()
        net.load_state_dict(torch.load(WEIGHTS/f"hpcm-large-{HPCM_Q[q]}.pth", map_location="cpu", weights_only=True), strict=True)
        net.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
        return net
    if magic != b"FRP1":
        raise ValueError("Unknown codec")
    sys.path.insert(0, str(ROOT / "compressors-wheel"))
    from compressors.frappe.model import load_progressive_model
    from safetensors.torch import load_file
    config = SimpleNamespace(**json.loads((WEIGHTS/"frappe-config.json").read_bytes()))
    return load_progressive_model(load_file(WEIGHTS/f"frappe-{q}.safetensors"), config, q, "cpu").eval()


def encode(net, magic, q, raw, w, h):
    rgb = rgb_convert(raw, w, h, "yuv420p10le", "rgb48le")
    x = torch.from_numpy(np.frombuffer(rgb, dtype="<u2").astype(np.float32)).reshape(h, w, 3).permute(2,0,1)[None] / 65535
    if magic == b"HPL1":
        dy, dx = -h % 256, -w % 256
        padded = F.pad(x, (dx//2,dx-dx//2,dy//2,dy-dy//2))
        encoded = net.compress(padded)
        y, z = encoded["strings"]
        payload = struct.pack(">HHI", *encoded["shape"], len(y)) + y + z
    else:
        from compressors.frappe import entropy_coding_hybrid as ent
        padded = F.pad(x * 2 - 1, (0,-w%32,0,-h%32), mode="replicate")
        latents = [z.round().clamp(-127,127).to(torch.int8) for z in net.encode(padded)]
        payload = ent.encode_latents(ent.arrange_latents(latents))
    return HEAD.pack(magic, q, w, h) + payload


def decode(net, magic, payload, w, h):
    if magic == b"HPL1":
        zh, zw, ny = struct.unpack_from(">HHI", payload)
        x = net.decompress([payload[8:8+ny], payload[8+ny:]], (zh,zw))["x_hat"]
        top, left = (x.shape[2]-h)//2, (x.shape[3]-w)//2
        x = x[:, :, top:top+h, left:left+w]
    else:
        from compressors.frappe import entropy_coding_hybrid as ent
        latents = ent.unarrange_latents(ent.decode_latents(payload), net.scale_groups)
        x = (net.decode(latents)[:, :, :h, :w].clamp(-1,1) + 1)/2
    rgb = (x[0].permute(1,2,0).clamp(0,1) * 65535).round().numpy().astype("<u2").tobytes()
    return rgb_convert(rgb, w, h, "rgb48le", "yuv420p10le")


def main():
    parser = ArgumentParser()
    parser.add_argument("action", choices=["encode","decode"])
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=["hpcm","frappe"])
    parser.add_argument("--quality")
    parser.add_argument("--size", type=int, nargs=2)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.action == "encode":
        magic = {"hpcm":b"HPL1","frappe":b"FRP1"}[args.model]
        q = int(args.quality) if args.model == "frappe" else {v:k for k,v in HPCM_Q.items()}[args.quality]
        w, h = args.size
    else:
        with args.input.open("rb") as inp:
            magic, q, w, h = HEAD.unpack(inp.read(HEAD.size))
    start = perf_counter()
    net = load_model(magic, q)
    load_s = perf_counter()-start
    start, cpu = perf_counter(), process_time()
    with torch.inference_mode():
        data = args.input.read_bytes()
        if args.action == "encode":
            if len(data) != w*h*3 or (w%2 or h%2):
                raise ValueError("Expected one even-size 10-bit 4:2:0 frame")
            result = encode(net, magic, q, data, w, h)
        else:
            result = decode(net, magic, data[HEAD.size:], w, h)
        args.output.write_bytes(result)
    print(json.dumps(dict(load_s=load_s, ready_wall_s=perf_counter()-start,
                          python_cpu_s=process_time()-cpu, threads=args.threads, torch=torch.__version__)))

if __name__ == "__main__":
    main()
