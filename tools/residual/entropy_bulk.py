"""Evaluate a reversible ICRJ/IPW2 suffix replacement, including 1 B per packet."""
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import time
from tempfile import TemporaryDirectory
from zlib import crc32

B = Path(__file__).resolve().parents[2] / "build/residual"
D = B / "entropy"


def transcode(work, model, src, dst):
    subprocess.run([D/"entropy.exe", "transcode", str(model), src, "-", dst, "-"], cwd=work, check=True)


def suffix(new):
    # In this experimental format a unique length- and CRC-checked tile envelope ends at EOF.
    pos = new.find(b"ICRJ", 1)
    found = []
    while pos > 0:
        if (int.from_bytes(new[pos+4:pos+8], "little") == len(new)-pos-12
                and int.from_bytes(new[pos+8:pos+12], "little") == crc32(new[pos+12:])):
            start = pos
            if start > 5 and new[start-5:start-1] == b"IPF1":
                start -= 5
            if start > 5 and new[start-5:start-1] == b"IPW2":
                start -= 5
            found.append(start)
        pos = new.find(b"ICRJ", pos+1)
    return found[0] if len(found) == 1 else None


def restore(work, new):
    if new[0] == 0:
        return new[1:]
    off = suffix(new)
    if off is None or new[0] != 2:
        raise ValueError("not a canonical texture entropy packet")
    (work/"incoming").write_bytes(new[:1]+new[off:])
    transcode(work, 0, "incoming", "restored")
    return new[1:off]+(work/"restored").read_bytes()


def evaluate(work, r):
    packet = Path(r["path"]).read_bytes()
    assert len(packet) == int(r["file"]) and sha256(packet).hexdigest() == r["packet"]
    n = int(r["res"])
    selected = b"\0"+packet
    if n:
        offset = len(packet)-n
        if packet[offset:offset+4] == b"IPR5":
            offset += 6
        data = packet[offset:]
        (work/"old").write_bytes(data)
        transcode(work, 2, "old", "coded")
        coded = (work/"coded").read_bytes()
        candidate = coded[:1]+packet[:offset]+coded[1:]
        # Old streams can carry a wider tile length field than the canonical writer.
        if len(candidate) < len(selected) and suffix(candidate) == offset+1 and restore(work, candidate) == packet:
            selected = candidate
    if not selected[0]:
        assert restore(work, selected) == packet
    (work/(r["frame"]+".pkt")).write_bytes(selected)
    return dict(frame=r["frame"], split=r["split"], res=n, file=len(packet), routed=len(selected),
                saved=len(packet)-len(selected), p4=r["p4"], packet=r["packet"], new=sha256(selected).hexdigest())


if __name__ == "__main__":
    if sys.argv[1] == "verify":
        work = D/(sys.argv[2]+"-2")
        with TemporaryDirectory(dir=D) as tmp, (work/"clean-proof.csv").open("w", newline="") as log:
            out = csv.writer(log)
            out.writerow(("frame", "wire", "restored"))
            with (work/"results.csv").open() as report:
                for row in csv.DictReader(report):
                    packet = (work/(row["frame"]+".pkt")).read_bytes()
                    old = restore(Path(tmp), packet)
                    assert sha256(packet).hexdigest() == row["new"]
                    assert sha256(old).hexdigest() == row["packet"]
                    out.writerow((row["frame"], row["new"], row["packet"]))
        raise SystemExit
    if sys.argv[1] == "restore":
        with TemporaryDirectory(dir=D) as tmp:
            raw = restore(Path(tmp), Path(sys.argv[2]).read_bytes())
            Path(sys.argv[3]).write_bytes(raw)
        raise SystemExit
    ledger, method, *names = sys.argv[1:]
    assert method == "2"
    work = D/(ledger+"-"+method+("-probe" if names else ""))
    work.mkdir(exist_ok=True)
    started = time.monotonic()
    rows = list(csv.DictReader((B/"ledger"/(ledger+".csv")).open(encoding="utf-8-sig")))
    if names:
        rows = [r for r in rows if r["frame"] in names]
    report = work/"results.csv"
    done = list(csv.DictReader(report.open())) if report.exists() and not names else []
    for r, prev in zip(rows, done):
        assert r["packet"] == prev["packet"]
        assert sha256((work/(r["frame"]+".pkt")).read_bytes()).hexdigest() == prev["new"]
    with report.open("a" if done else "w", newline="") as stream:
        writer = None
        for i in range(len(done), len(rows)):
            item = evaluate(work, rows[i])
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=item)
                if not done:
                    writer.writeheader()
            writer.writerow(item)
            stream.flush()
            if names or i%20 == 0:
                print(i, item["frame"], item["res"], item["saved"], round(time.monotonic()-started, 2), flush=True)
