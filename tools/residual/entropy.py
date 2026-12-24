"""Recode, then restore and compare canonical bytes and full YUV pixels."""
import csv
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
B = ROOT/"build/residual/entropy"
P = ROOT.parent/"Lab/Reports/p2-r8-1220/teacher21/rd23/av2intra93"
def sha(x):
    return hashlib.sha256(x).hexdigest()

def run(f, models):
    packet = f.read_bytes()
    meta = json.loads(f.with_suffix(".json").read_bytes())
    header = struct.Struct("<4sBHII")
    magic, kind, _, n, extra = header.unpack_from(packet)
    assert magic==b"IC93" and kind==1 and extra==1 and not packet[header.size+n]
    base = P/"nets"/(sha(packet[header.size:header.size+n])+".yuv")
    off = header.size+n+extra
    res = packet[off:]
    assert len(res)==meta["res"] and sha(packet)==meta["packet"]
    (B/"src.res").write_bytes(res)
    prefix=packet[:off]
    raw=np.fromfile(base,dtype="<i2")
    for model in models:
        name=f"{f.stem}-{model}"
        out=name+".res"
        def transcode(mode, src, dst):
            subprocess.run([B/"entropy.exe","transcode",str(mode),src,base,dst,"dec.yuv"],cwd=B,check=True)
            y=np.fromfile(B/"dec.yuv",dtype="<i2")
            reconstructed=(raw+y-512).clip(0,1023).tobytes()
            assert sha(reconstructed)==meta["sha"],name
        transcode(model,"src.res",out)
        transcode(0,out,"restored.res")
        assert (B/"restored.res").read_bytes()==res,name
        coded=(B/out).read_bytes()
        # Exactly one new byte selects the original stream (0) or the research model.
        selected=coded if len(coded)<1+len(res) else b"\0"+res
        (B/(name+".pkt")).write_bytes(prefix+selected)
        yield dict(frame=meta["frame"],source=f.name,model=model,original=len(res),
                   candidate=len(coded),routed=len(selected),saved=len(res)-len(selected),
                   packet=meta["packet"],pixels=meta["sha"],new=sha(prefix+selected))

if __name__=="__main__":
    names=sys.argv[1:] or ["H3","H7","H8","H9","H11"]
    with (B/"results.csv").open("w",newline="") as stream:
        writer=None
        for row in csv.DictReader((P/"compare.csv").open(encoding="utf-8-sig")):
            if row["frame"] not in names: continue
            for result in run(P/row["ipl_path"],[1,2,3]):
                if not writer:
                    writer=csv.DictWriter(stream,fieldnames=result)
                    writer.writeheader()
                writer.writerow(result)
                stream.flush()
                print(*list(result.values())[:7],flush=True)
