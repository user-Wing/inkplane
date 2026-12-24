"""在 integration 上对两端执行实码流重排。每包首字节高五位分派，低三位熵模式。"""
from .inventory import *
import sys,threading
sys.path.insert(0,str(HOME))
import ipl_texture as tex
E=Path(os.getenv('IPL93_SCRATCH',M/'entropy'))
E.mkdir(exist_ok=True)
def raw(r):
    p=(D.parents[1]/r['path']).read_bytes()
    assert sha(p)==r['packet']and len(p)==r['file']
    return p
def code(r):
    k=r['route'].split('.')[0]
    return ['old','ir','n17','lines','split','shape','plane','early','pair','rotate','cctx','focus','flat','wave','patch','window','wide','direct','halves','basis','trim'].index(k)
def pack(r):
    h=r['packet'];file=E/(h+'.bin')
    p=raw(r)
    if file.exists():
        b=file.read_bytes()
        return bytes([code(r)*8+(b[0]&7)])+b[1:]
    v=tex.choose(p,thorough=len(p)>190000)
    if v[0]:assert len(v)<=len(p)
    out=bytes([code(r)*8+v[0]])+v[1:]
    tmp=file.with_suffix(f'.{os.getpid()}.{threading.get_ident()}')
    tmp.write_bytes(out)
    try:
        tmp.rename(file)
    except (FileExistsError,PermissionError):
        if not file.exists()or file.read_bytes()[1:]!=out[1:]:raise
        tmp.unlink()
    return out
def unwrap(b):
    k=b[0]>>3
    return k,tex.restore(bytes([b[0]&7])+b[1:])
