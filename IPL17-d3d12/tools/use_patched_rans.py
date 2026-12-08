"""Make the PATCHED rANS decoder the one the upstream code actually uses.

The upstream `src/entropy_models/__init__.py` does:
    from .unbounded_ans import ubransEncoder, ubransDecoder
so `base.py` and `HPCM_Large.py` call `ubransDecoder()` through that import.

To use the patched decoder WITHOUT touching the upstream tree, we:
  1. import the patched module,
  2. replace the attributes in `src.entropy_models` and in the modules that did
     `from src.entropy_models import ubransDecoder`.

The patched class has the same API (set_stream / decode_stream) plus bytes_used/overran, so
the upstream code paths work unchanged.
"""
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent.parent
OFFICIAL = LAB / 'IPL15-baseline' / 'official'
BUILD = Path(__file__).resolve().parent.parent / 'build'


def install():
    """Point every module at the patched decoder. Returns the patched module."""
    if str(OFFICIAL) not in sys.path:
        sys.path.insert(0, str(OFFICIAL))
    if str(OFFICIAL / 'LIC-HPCM') not in sys.path:
        sys.path.insert(0, str(OFFICIAL / 'LIC-HPCM'))
    if str(BUILD) not in sys.path:
        sys.path.insert(0, str(BUILD))

    import unbounded_ans_patched as patched
    import src.entropy_models as em
    em.ubransDecoder = patched.ubransDecoder
    em.ubransEncoder = patched.ubransEncoder
    # the model modules imported the names directly
    for modname in ('src.models.base', 'src.models.HPCM_Large',
                    'src.models.HPCM_Base'):
        try:
            m = __import__(modname, fromlist=['*'])
        except Exception:
            continue
        if hasattr(m, 'ubransDecoder'):
            m.ubransDecoder = patched.ubransDecoder
        if hasattr(m, 'ubransEncoder'):
            m.ubransEncoder = patched.ubransEncoder
    return patched


if __name__ == '__main__':
    p = install()
    print('patched decoder installed:', p.ubransDecoder)
    d = p.ubransDecoder()
    print('has bytes_used:', hasattr(d, 'bytes_used'), ' has overrun:', hasattr(d, 'overran'))
