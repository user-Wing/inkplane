"""Fetch the author-distributed FRAPPE package at the benchmarked version."""
import hashlib
import io
from pathlib import Path
import zipfile

import requests

repo = Path(__file__).resolve().parent
metadata = requests.get("https://pypi.org/pypi/compressors/0.0.13/json", timeout=30)
metadata.raise_for_status()
wheel, = [x for x in metadata.json()["urls"] if x["filename"].endswith(".whl")]
response = requests.get(wheel["url"], timeout=60)
response.raise_for_status()
if hashlib.sha256(response.content).hexdigest() != "fd8113da7f0d303bc5c47bc463b4b64d28085b156c0dd4adf2ff27c997a80886":
    raise ValueError("Unexpected compressors wheel hash")
with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
    for name in archive.namelist():
        if name.startswith("compressors/frappe/"):
            archive.extract(name, repo / "compressors-wheel")
