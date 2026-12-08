"""Download HPCM-Base checkpoints (smaller than Large: 8 vs 12 PConvRB blocks)."""
import hashlib, json, os, sys, tempfile, concurrent.futures
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / 'IPL15-baseline' / 'official'))
from fetch_weights import get_range, BLOCK

DEST = Path(__file__).resolve().parent.parent / 'weights'
DEST.mkdir(parents=True, exist_ok=True)
FILES = {
    '0.0018': '1nIoANbXzBNE0S_VoLo9ZDHU50lPMmeBP',
    '0.0035': '15J_nl33_5R_qyTIzLAaT60ICn9BMGHlB',
    '0.0067': '1HIzsEqAPztaMh0Frqec4TtRwoc7uxO97',
    '0.013':  '1Snq7vkWQdApzCe-gK_V-WuRyMHQRL443',
    '0.025':  '1NFZD87BkfU28YnDqpzfphG0xDZDZpUA5',
}
lock = DEST / 'manifest.json'
man = json.loads(lock.read_text()) if lock.exists() else {}
for q, fid in FILES.items():
    dest = DEST / f'hpcm-base-{q}.pth'
    if dest.exists() and q in man:
        with dest.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() == man[q]['sha256']:
                print(f'{q}: cached', flush=True)
                continue
    url = f'https://drive.usercontent.google.com/download?export=download&confirm=t&id={fid}'
    _, size = get_range(url, 0, 7)
    print(f'{q}: {size/1e6:.0f} MB', flush=True)
    with tempfile.TemporaryDirectory(dir=DEST) as t:
        temp = Path(t)
        def part(start):
            data, total = get_range(url, start, min(start + BLOCK, size) - 1)
            if total != size:
                raise ValueError('checkpoint changed during download')
            p = temp / str(start)
            p.write_bytes(data)
            return p
        digest = hashlib.sha256()
        assembled = temp / 'ckpt.pth'
        with concurrent.futures.ThreadPoolExecutor(12) as pool, assembled.open('wb') as out:
            for p in pool.map(part, range(0, size, BLOCK)):
                data = p.read_bytes()
                digest.update(data)
                out.write(data)
        actual = digest.hexdigest()
        os.replace(assembled, dest)
        man[q] = dict(bytes=size, sha256=actual)
        lock.write_text(json.dumps(man, indent=2))
        print(f'{q}: {size} {actual}', flush=True)
