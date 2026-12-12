"""Build the patched rANS extension and verify it against the upstream one.

The patch adds a sentinel tail and a bytes_used/overran report to the decoder, so a
desynchronised decode is detected instead of reading past the heap.

We build it as a SEPARATE module (unbounded_ans_patched) so the upstream extension stays
untouched and we can compare byte-for-byte.
"""
import os, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT.parent
UPSTREAM = (LAB / 'IPL15-baseline' / 'official' / 'LIC-HPCM' / 'src' / 'entropy_models' /
            'entropy_coders' / 'unbounded_rans' / 'cpp_exts')
PATCH = ROOT / 'patch'
VENV = LAB / 'IPL15-baseline' / 'official' / '.venv'
PY = VENV / 'Scripts' / 'python.exe'

# The upstream extension is built from these files (see upstream setup.py).
SOURCES = ['rans_interface.cpp', 'ops.cpp']
UNBOUNDED = LAB / 'IPL15-baseline' / 'official' / 'LIC-HPCM' / 'src' / 'entropy_models' / \
    'entropy_coders' / 'unbounded_rans'
RANS_DIR = UNBOUNDED / 'third_party' / 'ryg_rans'
RYG = RANS_DIR


def find_pybind11():
    inc = VENV / 'Lib' / 'site-packages' / 'pybind11' / 'include'
    if not (inc / 'pybind11' / 'pybind11.h').exists():
        raise SystemExit(f'pybind11 include not found at {inc}')
    return inc


def find_python_include():
    # The venv is a thin wrapper around the base interpreter; Python.h lives in the base.
    import sysconfig
    for base in (VENV / 'include',
                 Path(sysconfig.get_paths()['include'])):
        if (base / 'Python.h').exists():
            return base
    raise SystemExit('Python.h not found')


def find_numpy_include():
    for cand in (VENV / 'Lib' / 'site-packages' / 'numpy' / '_core' / 'include',
                 VENV / 'Lib' / 'site-packages' / 'numpy' / 'core' / 'include'):
        if (cand / 'numpy' / 'arrayobject.h').exists():
            return cand
    import numpy
    return Path(numpy.get_include())


def build(out_pyd):
    import build_native  # reuse the MSVC/vcvars environment discovery

    vs = build_native.find_vs()
    env = build_native.base_env(build_native.vs_env(vs))
    pyinc = find_python_include()
    pbi = find_pybind11()
    npinc = find_numpy_include()

    outdir = ROOT / 'build' / 'rans'
    outdir.mkdir(parents=True, exist_ok=True)
    cl = build_native.shutil_which('cl', env)
    link_exe = build_native.shutil_which('link', env)
    if not cl or not link_exe:
        raise SystemExit(f'cl/link not found (cl={cl}, link={link_exe})')
    objs = []
    for src in (PATCH / 'rans_interface_patched.cpp', UPSTREAM / 'ops' / 'ops.cpp'):
        obj = outdir / (src.stem + '.obj')
        cmd = [cl, '/nologo', '/std:c++17', '/O2', '/EHsc', '/MT', '/c',
               f'/Fo{obj}', f'/I{PATCH}', f'/I{RANS_DIR}', f'/I{RYG}', f'/I{pyinc}',
               f'/I{pbi}', f'/I{npinc}', str(src)]
        r = build_native.run_tool(cmd, env)
        if r.returncode:
            sys.stdout.write(r.stdout.decode('utf-8', errors='replace'))
            sys.stdout.write(r.stderr.decode('utf-8', errors='replace'))
            raise SystemExit(f'compile failed: {src.name}')
        objs.append(str(obj))

    # Python library for linking (the venv is a thin wrapper; the import lib lives in the
    # base interpreter's libs directory).
    pylib = None
    libdirs = [VENV / 'libs', Path(r'C:\Program Files\Python311\libs')]
    for d in libdirs:
        for cand in (d / f'python{sys.version_info.major}{sys.version_info.minor}.lib',
                     d / 'python3.lib'):
            if cand.exists():
                pylib = cand
                break
        if pylib:
            break
    if not pylib:
        raise SystemExit('python import library not found')
    link = [link_exe, '/nologo', '/DLL', f'/OUT:{out_pyd}', *objs]
    link.append(str(pylib))
    for d in libdirs:
        if d.exists():
            link.append('/LIBPATH:' + str(d))
    r = build_native.run_tool(link, env)
    if r.returncode:
        sys.stdout.write(r.stdout.decode('utf-8', errors='replace'))
        sys.stdout.write(r.stderr.decode('utf-8', errors='replace'))
        raise SystemExit('link failed')
    print(f'built {out_pyd}')
    return out_pyd


def main():
    out = ROOT / 'build' / 'unbounded_ans_patched.pyd'
    build(out)
    print(f'\nNow import it with: sys.path.insert(0, {str(out.parent)!r})')


if __name__ == '__main__':
    main()
