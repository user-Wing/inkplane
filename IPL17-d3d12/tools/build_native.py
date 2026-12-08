"""Build IPL17 native tools with MSVC + fxc, using the same SDK discovery as the repo's
existing D3D build. Kept intentionally small: it shells to vcvars and links d3d12/dxgi.
"""
import argparse, json, os, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
SRC = ROOT / 'src'
BUILD = ROOT / 'build'
VSWHERE = Path(r'C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe')


def shutil_which(name, env):
    p = next((v for k, v in env.items() if k.upper() == 'PATH'), None)
    if not p:
        return None
    for d in p.split(os.pathsep):
        for ext in ('.exe', '.EXE', ''):
            cand = Path(d) / (name + ext)
            if cand.is_file():
                return str(cand)
    return None


def find_vs():
    if VSWHERE.exists():
        out = subprocess.run([str(VSWHERE), '-latest', '-products', '*',
                              '-requires', 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64',
                              '-property', 'installationPath'],
                             capture_output=True, text=True).stdout.strip()
        if out:
            return Path(out)
    for p in (Path(r'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools'),
              Path(r'C:\Program Files\Microsoft Visual Studio\2022\Community')):
        if p.exists():
            return p
    raise SystemExit('Visual Studio with C++ tools not found')


def find_sdk():
    base = Path(r'C:\Program Files (x86)\Windows Kits\10\Include')
    versions = sorted((p.name for p in base.iterdir() if p.is_dir() and p.name.startswith('10.')),
                      key=lambda s: [int(x) for x in s.split('.') if x.isdigit()])
    if not versions:
        raise SystemExit('Windows SDK include dir not found')
    return versions[-1]


def vs_env(vs):
    vcvars = vs / 'VC' / 'Auxiliary' / 'Build' / 'vcvars64.bat'
    if not vcvars.exists():
        raise SystemExit(f'vcvars64.bat missing: {vcvars}')
    # Call vcvars through a temporary .bat so quoting never mangles the path.
    tmp = BUILD / '_env.bat'
    BUILD.mkdir(parents=True, exist_ok=True)
    tmp.write_text(f'@echo off\r\ncall "{vcvars}" >nul 2>&1\r\nset\r\n', encoding='mbcs')
    p = subprocess.run(f'cmd /c "{tmp}"', shell=True, capture_output=True)
    out = p.stdout.decode('mbcs', errors='replace')
    env = {}
    for line in out.splitlines():
        if '=' in line:
            k, v = line.split('=', 1)
            env[k] = v
    if not any(k.upper() == 'PATH' for k in env):
        raise SystemExit(f'vcvars did not set PATH (rc={p.returncode})\n'
                         f'{p.stderr.decode("mbcs", errors="replace")[:2000]}')
    return env


def base_env(env):
    # vcvars output already includes the inherited environment; fill any gaps from ours.
    e = dict(env)
    have = {k.upper() for k in e}
    for k, v in os.environ.items():
        if k.upper() not in have:
            e[k] = v
    return e


def run_tool(cmd, env, text=False):
    """Run a tool with an explicit env. Output is captured as bytes for robust decoding."""
    clean = {str(k): str(v) for k, v in env.items() if isinstance(k, str) and isinstance(v, str)}
    return subprocess.run(cmd, env=clean, capture_output=True, text=False)


def compile_cpp(env, srcs, exe, libs, extra=None, defines=None):
    BUILD.mkdir(parents=True, exist_ok=True)
    obj_dir = BUILD / 'obj'
    obj_dir.mkdir(exist_ok=True)
    objs = []
    cl = shutil_which('cl', env)
    link = shutil_which('link', env)
    if not cl or not link:
        raise SystemExit(f'cl/link not found in env PATH: cl={cl} link={link}')
    for s in srcs:
        obj = obj_dir / (s.stem + '.obj')
        cmd = [cl, '/nologo', '/std:c++17', '/O2', '/EHsc', '/W3', '/MT', '/c',
               f'/Fo{obj}', str(s)]
        if defines:
            cmd += [f'/D{d}' for d in defines]
        if extra:
            cmd += extra
        r = run_tool(cmd, env)
        if r.returncode:
            print(r.stdout, r.stderr, sep='\n')
            raise SystemExit(f'compile failed: {s}')
        objs.append(str(obj))
    cmd = [link, '/nologo', '/OUT:' + str(exe), *objs, *libs]
    r = run_tool(cmd, env)
    if r.returncode:
        print(r.stdout, r.stderr, sep='\n')
        raise SystemExit('link failed')
    return exe


def compile_hlsl(env, hlsl, entry, target, out_h, namespace=''):
    fxc = None
    for cand in sorted(Path(r'C:\Program Files (x86)\Windows Kits\10\bin').iterdir()):
        f = cand / 'x64' / 'fxc.exe'
        if f.exists():
            fxc = f
    if not fxc:
        raise SystemExit('fxc.exe not found in any Windows SDK')
    BUILD.mkdir(parents=True, exist_ok=True)
    cmd = [str(fxc), '/nologo', '/T', target, '/E', entry, '/O3',
           '/Fh', str(out_h), '/Vn', 'g_' + entry, str(hlsl)]
    r = run_tool(cmd, env)
    if r.returncode:
        # run_tool(text=True) already decoded stdout/stderr to str.
        sys.stdout.write(r.stdout if isinstance(r.stdout, str)
                         else r.stdout.decode('utf-8', errors='replace'))
        sys.stdout.write(r.stderr if isinstance(r.stderr, str)
                         else r.stderr.decode('utf-8', errors='replace'))
        raise SystemExit(f'fxc failed: {hlsl}')
    return out_h


def build_shaders(env):
    shader_src = SRC / 'shaders'
    gen = SRC / 'shaders' / 'kernels.h'
    entries = [('smoke.hlsl', 'filter_vertical', 'cs_5_0'),
               ('gemm.hlsl', 'gemm_naive', 'cs_5_0'),
               ('gemm.hlsl', 'gemm_tiled', 'cs_5_0'),
               ('gemm_reg.hlsl', 'gemm_reg4', 'cs_5_0'),
               ('convt.hlsl', 'conv_transpose2d', 'cs_5_0'),
               ('convt_gemm.hlsl', 'conv_transpose2d_gemm', 'cs_5_0'),
               ('convt_gemm2.hlsl', 'conv_transpose2d_gemm2', 'cs_5_0'),
               ('convt_dbg.hlsl', 'conv_transpose2d_debug', 'cs_5_0')]
    import re
    with gen.open('w', encoding='utf-8') as out:
        out.write('// Generated by tools/build_native.py -- do not edit.\n#pragma once\n')
        out.write('#include <cstddef>\n')
        out.write('typedef unsigned char BYTE;\n')
        for fname, entry, target in entries:
            tmp = BUILD / f'_{entry}.h'
            compile_hlsl(env, shader_src / fname, entry, target, tmp)
            body = tmp.read_text(encoding='utf-8', errors='replace')
            # fxc wraps its output in "#if 0 ... #endif"; take only the byte array.
            # Values are decimal, 16 per line; the array may be empty for a trivial shader
            # but a compute shader always carries DXBC.
            start = body.find('const BYTE g_' + entry + '[]')
            if start < 0:
                raise SystemExit(f'no bytecode array for {entry} in {tmp}')
            open_brace = body.index('{', start)
            close_brace = body.index('};', open_brace)
            decl = body[start:close_brace + 2]
            count = len(re.findall(r'\b\d+\b', decl[decl.index('{'):]))
            if count < 16:
                raise SystemExit(f'bytecode for {entry} looks empty ({count} bytes)')
            out.write('// entry: ' + entry + f' ({count} bytes)\n')
            out.write(decl + '\n')
    print('shaders ->', gen)
    return gen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', default='smoke')
    a = ap.parse_args()
    vs = find_vs()
    env = base_env(vs_env(vs))
    print('VS:', vs)
    print('SDK:', find_sdk())
    build_shaders(env)
    if a.target in ('smoke', 'all'):
        exe = compile_cpp(env, [SRC / 'smoke_d3d12.cpp'], BUILD / 'smoke_d3d12.exe',
                          ['d3d12.lib', 'dxgi.lib', 'dxguid.lib'])
        print('built', exe)
    if a.target in ('gemm', 'all'):
        exe = compile_cpp(env, [SRC / 'bench_gemm.cpp'], BUILD / 'bench_gemm.exe',
                          ['d3d12.lib', 'dxgi.lib', 'dxguid.lib'], extra=['/I' + str(SRC)])
        print('built', exe)
    if a.target in ('convt', 'all'):
        exe = compile_cpp(env, [SRC / 'bench_convt.cpp'], BUILD / 'bench_convt.exe',
                          ['d3d12.lib', 'dxgi.lib', 'dxguid.lib'], extra=['/I' + str(SRC)])
        print('built', exe)
    if a.target in ('convtgemm', 'all'):
        exe = compile_cpp(env, [SRC / 'bench_convt_gemm.cpp'], BUILD / 'bench_convt_gemm.exe',
                          ['d3d12.lib', 'dxgi.lib', 'dxguid.lib'], extra=['/I' + str(SRC)])
        print('built', exe)
    if a.target in ('convtdbg', 'all'):
        exe = compile_cpp(env, [SRC / 'debug_convt.cpp'], BUILD / 'debug_convt.exe',
                          ['d3d12.lib', 'dxgi.lib', 'dxguid.lib'], extra=['/I' + str(SRC)])
        print('built', exe)


if __name__ == '__main__':
    main()
