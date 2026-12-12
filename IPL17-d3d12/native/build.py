"""Build the standalone Windows codec and embed its compute shaders."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

here = Path(__file__).resolve().parent
root = here.parent
sys.path.insert(0, str(root / 'tools'))
import build_native as ms

out = here / 'build'
portable = here / 'portable'
rans = root.parent / 'IPL15-baseline/official/LIC-HPCM/src/entropy_models/entropy_coders/unbounded_rans/third_party/ryg_rans'


def dxil(backend):
    matrix = backend == 'linalg'
    compiler = os.environ['IPL_LINALG_DXC'] if matrix else os.getenv('DXC', 'dxc.exe')
    target = out / backend
    target.mkdir(parents=True, exist_ok=True)

    def shader(source, entry, name=None, *defines):
        name = name or entry
        flags = ['-T', 'cs_6_0']
        if not matrix:
            flags += ['-Qstrip_debug', '-Qstrip_reflect']
        elif entry != 'windowed':
            flags = ['-T', 'cs_6_10', '-HV', '2021', '-enable-16bit-types', '-DIPL_LINALG=1']
        subprocess.run([compiler, *flags, '-E', entry, '-O3', *defines, '-Fh', target / (name + '.h'),
                        '-Vn', 'g_' + name, here / (source + '.hlsl')], check=True)

    if matrix:
        src = 'linalg/matrix_pass'
        shader(src, 'repack')
        shader(src, 'project')
        for name, flags in {'expand': 1796, 'contract': 784, 'analysis_expand': 326,
                            'analysis_contract': 296, 'synthesis_expand': 70,
                            'synthesis_contract': 40, 'context_project': 256}.items():
            shader(src, 'project', name, f'-DFIXED_FLAGS={flags}')
        shader(src, 'context_dw', 'depthwise')
        shader('linalg/partial', 'partial3', 'spatial')
    else:
        for entry in ('matmul', 'depthwise', 'permute', 'entropy_state', 'restore_y', 'restore_z',
                      'attention_weights', 'attention_value', 'present_rgb16'):
            shader('context', entry)
        for name, p, c, k in [('project64', 64, 64, 32), ('project32p', 32, 64, 16), ('project32c', 64, 32, 32)]:
            shader('vector', 'projection', name, f'-DBLOCK_P={p}', f'-DBLOCK_C={c}', f'-DBLOCK_K={k}')
        shader('vector', 'projection', 'packed64', '-DPACKED_TILE=1')
        for entry in ('quant_z', 'quant_y', 'spatial'):
            shader('neural', entry)
    shader('neural', 'wide')
    shader('vector', 'last_rgb')
    shader('window_attention', 'windowed', 'fused_attention')
    shader('resample', 'resample', 'down')
    shader('resample', 'resample', 'up', '-DUPSAMPLE=1')


def build(backend, env):
    target = out / backend
    target.mkdir(parents=True, exist_ok=True)
    cl = [ms.shutil_which('cl', env), '/nologo', '/std:c++17', '/O2', '/EHsc', '/MT', f'/Fo{target}/']
    if backend == 'launcher':
        subprocess.run([*cl, f'/Fe{out}/ipl17.exe', portable / 'launcher.cpp'], env=env, check=True)
        return

    inc = [target, out, root / 'src', rans]
    source = here / 'main.cpp'
    exe = out / f'ipl17-{backend}.exe'
    flags = ['/DIPL_PORTABLE_OPT']
    if backend == 'vk':
        subprocess.run([sys.executable, portable / 'shaders.py', 'vk', 'address'], env=env, check=True)
        inc.append(root / 'vulkan/include')
        names = sorted(set(re.findall(r'\b(vk[A-Z]\w+)\(', (portable / 'vk.h').read_text())))
        (target / 'vk.def').write_text('LIBRARY vulkan-1.dll\nEXPORTS\n' + '\n'.join(names) + '\n')
        subprocess.run([ms.shutil_which('lib', env), '/nologo', '/machine:x64', '/def:vk.def',
                        '/out:vk.lib'], env=env, cwd=target, check=True)
        flags += ['/DIPL_VULKAN', target / 'vk.lib']
    elif backend in ('d11', 'cpu'):
        inc[0] = out / 'd11'
        flags += ['/DIPL_D3D11', 'd3d11.lib']
        if backend == 'cpu':
            flags.append('/DIPL_WARP')
    elif backend == 'linalg':
        dxil('linalg')
        sdk = Path(os.environ['IPL_AGILITY_SDK']) / 'build/native'
        inc = [sdk / 'include', target, out / 'd12', root / 'src', rans]
        source = here / 'linalg/linalg_codec.cpp'
        exe = out / 'linalg_codec.exe'
        flags = ['d3d12.lib']
        (out / 'D3D12').mkdir(exist_ok=True)
        shutil.copy2(sdk / 'bin/x64/D3D12Core.dll', out / 'D3D12')
    else:
        flags += ['d3d12.lib']
    subprocess.run([*cl, '/wd4996', *(f'/I{p}' for p in inc), f'/Fe{exe}', source, *flags,
                    'dxgi.lib', 'bcrypt.lib', 'windowscodecs.lib', 'ole32.lib'], env=env, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('targets', nargs='*', choices=['d12', 'd11', 'vk', 'launcher', 'linalg', 'cpu'])
    targets = parser.parse_args(sys.argv[1:] or ['d12', 'd11', 'vk', 'launcher', 'cpu']).targets
    ms.BUILD = out
    env = ms.base_env(ms.vs_env(ms.find_vs()))
    if 'd11' in targets or 'cpu' in targets:
        if 'FXC' not in os.environ:
            env['FXC'] = ms.shutil_which('fxc', env) or 'fxc.exe'
        subprocess.run([sys.executable, portable / 'shaders.py', 'd11'], env=env, check=True)
    if 'd12' in targets or 'linalg' in targets:
        dxil('d12')
    for backend in targets:
        build(backend, env)
