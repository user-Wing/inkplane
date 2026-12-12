"""Download published HPCM checkpoints or the selected FRAPPE tensor groups."""
import argparse
import concurrent.futures
import hashlib
import json
import struct
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent / "weights"
HF = "https://huggingface.co/danjacobellis/FRAPPE/resolve/4a7b809ec413f1d35e3ffe1f3b8c6c9cd92bbd92/FRAPPE/"
GDRIVE = {"0.0035":"15yDUVvEBn-7dMA9SBIQ2w28LJXBGntQo", "0.0483":"1VWLPQeDzBZgb1D2mZ9jLzLppXL8gUanH", "0.025":"1oh8OwCLc8PEVMW1fc9LoC7G4385kHU5D"}
BLOCK = 4 << 20
HASHES = {
    "hpcm-large-0.0035.pth": "eb7308ab6e2de2b5d4e6b047b53fd49296289354e42bce0a9c5cbb2419994f67",
    "hpcm-large-0.025.pth": "4607f7d8010490a42b5e320b8fbcceee6bacdf8f6b5ec422403ba670a7bb75c7",
    "hpcm-large-0.0483.pth": "ca6ebaf6cc607146ea88b53746ac6ca0fbc594907c6171d2c13a2403330701a9",
    "frappe-18.safetensors": "9521607d9bb7c66cfd4937066c8ae14889ee3454f28c2bbefaed5ae11b6b0bc2",
    "frappe-21.safetensors": "f11aba24c464cdf290320117da02ec7da6f97ccc6aaaadba02f0a056333ab79f",
}


def get_range(url, start, end):
    join = "&" if "?" in url else "?"
    for attempt in range(5):
        try:
            response = requests.get(f"{url}{join}range={start}-{end}", headers={"Range":f"bytes={start}-{end}"}, timeout=(12, 50))
            response.raise_for_status()
            if not response.headers.get("Content-Range", "").startswith(f"bytes {start}-{end}/") or len(response.content) != end-start+1:
                raise ValueError(f"Unexpected range {response.headers}")
            return response.content, int(response.headers["Content-Range"].split("/")[-1])
        except (requests.RequestException, ValueError):
            if attempt == 4:
                raise
            time.sleep(1 + attempt)


def fetch(url, target, start, length, prefix=b""):
    # Cache chunks separately so an interrupted HTTP request can be retried.
    cache = ROOT / ".partial" / target.name
    cache.mkdir(parents=True, exist_ok=True)
    def chunk(i):
        size = min(BLOCK, length-i)
        path = cache / str(i)
        if not path.exists() or path.stat().st_size != size:
            data, _ = get_range(url, start+i, start+i+size-1)
            path.write_bytes(data)
        return path
    with concurrent.futures.ThreadPoolExecutor(12) as pool:
        parts = list(pool.map(chunk, range(0, length, BLOCK)))
    with target.with_suffix(".tmp").open("wb") as file:
        file.write(prefix)
        for part in parts:
            file.write(part.read_bytes())
    temp = target.with_suffix(".tmp")
    with temp.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != HASHES[target.name]:
        raise ValueError(f"Unexpected checksum for {target.name}: {digest}")
    temp.replace(target)
    print(target.name, target.stat().st_size, digest, flush=True)
    for part in parts:
        part.unlink()
    cache.rmdir()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["hpcm", "frappe"])
    parser.add_argument("quality")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    if args.model == "hpcm":
        url = "https://drive.usercontent.google.com/download?export=download&confirm=t&id=" + GDRIVE[args.quality]
        _, size = get_range(url, 0, 7)
        fetch(url, ROOT / f"hpcm-large-{args.quality}.pth", 0, size)
        return
    config = requests.get(HF+"config.json",timeout=20)
    config.raise_for_status()
    (ROOT/"frappe-config.json").write_bytes(config.content)
    url = HF + "FRAPPE_pytorch_model.safetensors"
    b, _ = get_range(url, 0, 7)
    head_size, = struct.unpack("<Q", b)
    head, _ = get_range(url, 8, 7+head_size)
    group = {k:v for k,v in json.loads(head).items() if k.startswith(f"merged.{int(args.quality)}.")}
    spans = sorted(v["data_offsets"] for v in group.values())
    first, last = spans[0][0], spans[-1][1]
    if any(a[1] != b[0] for a,b in zip(spans,spans[1:])):
        raise ValueError("Model tensors are not contiguous")
    for v in group.values():
        v["data_offsets"] = [n-first for n in v["data_offsets"]]
    header = json.dumps(group, separators=(",",":")).encode()
    header += b" " * (-len(header) % 8)
    fetch(url, ROOT / f"frappe-{args.quality}.safetensors", 8+head_size+first, last-first, struct.pack("<Q",len(header))+header)

if __name__ == "__main__":
    main()
