"""Build the IPL17 workers and stage the exported model packs in build/neural."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
native = root / 'IPL17-d3d12/native'
build = native / 'build'
out = root / 'build/neural'
models = Path(os.environ.get('IPL_NEURAL_MODELS', build))
targets = ['d12', 'd11', 'vk', 'cpu']
files = [f'ipl17-{name}.exe' for name in targets]
weights = ['teacher.pack', 'fast.pack', 'tables.bin']
if os.environ.get('IPL_LINALG_DXC') and os.environ.get('IPL_AGILITY_SDK'):
    targets.append('linalg')
    files.extend(['linalg_codec.exe', 'D3D12/D3D12Core.dll'])
    weights.append('matrix.pack')
else:
    print('Skipping LinAlg. Set IPL_LINALG_DXC and IPL_AGILITY_SDK to enable it.')

subprocess.run([sys.executable, native / 'build.py', *targets], check=True)
out.mkdir(parents=True, exist_ok=True)
for name in files:
    (out / name).parent.mkdir(exist_ok=True)
    shutil.copy2(build / name, out / name)
if 'linalg' in targets:
    shutil.copy2(Path(os.environ['IPL_AGILITY_SDK']) / 'LICENSE.txt', out / 'D3D12')
for name in weights:
    src, dst = models / name, out / name
    if src.is_file() and src.resolve() != dst.resolve():
        shutil.copy2(src, dst)
    if not dst.is_file():
        print(f'Missing {name}. Run native/export.py or set IPL_NEURAL_MODELS before use.')
