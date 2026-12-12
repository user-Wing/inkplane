"""CPU-compatible wrapper for the upstream HPCM_Base model.

The author's HPCM_Base.py hardcodes device='cuda' when creating adaptive_params_list
(line 190), so it cannot be instantiated on this CPU-only machine. Rather than edit the
upstream source (which other experiment directories share), we import the module source,
rewrite that one literal, and exec it under a private module name. Nothing upstream changes.
"""
import sys
import types
from pathlib import Path

OFFICIAL = Path(__file__).resolve().parent.parent.parent / 'IPL15-baseline' / 'official'
MODELS = OFFICIAL / 'LIC-HPCM' / 'src' / 'models'
sys.path[:0] = [str(OFFICIAL), str(OFFICIAL / 'LIC-HPCM')]

_CACHE = {}


def _patched_module(name, filename, replacement=None):
    if name in _CACHE:
        return _CACHE[name]
    src = (MODELS / filename).read_text(encoding='utf-8')
    if replacement is not None:
        old, new = replacement
        if old not in src:
            raise RuntimeError(f'{filename}: expected {old!r} to patch, not found')
        src = src.replace(old, new)
    mod = types.ModuleType(name)
    mod.__file__ = str(MODELS / filename)
    mod.__package__ = 'src.models'
    code = compile(src, str(MODELS / filename), 'exec')
    exec(code, mod.__dict__)
    _CACHE[name] = mod
    return mod


def load_base_model():
    """HPCM_Base with the cuda literal patched to cpu."""
    mod = _patched_module('_ipl17_hpcm_base', 'HPCM_Base.py',
                          ("device='cuda'", "device='cpu'"))
    return mod.HPCM


def load_large_model():
    from src.models.HPCM_Large import HPCM
    return HPCM
