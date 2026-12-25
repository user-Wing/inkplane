"""IPL17 workers and the P1 neural base + traditional joint restoration layer."""
import json
import mmap
import uuid
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import zlib

WORKERS = {
    "d3d12-linalg": "linalg_codec.exe", "vulkan": "ipl17-vk.exe",
    "d3d12": "ipl17-d12.exe", "d3d11": "ipl17-d11.exe", "cpu": "ipl17-cpu.exe",
}
BUILD = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent / "build"
FFMPEG = "ffmpeg"
PROFILES = (b"N17L", b"N17B", b"N17F")
GRAY_PROFILES = (b"N17D", b"N17G")
COLOR_PROFILES = (b"N17R", b"N17C", b"N17S")
MAGICS = (*PROFILES, b"IPJ1", b"IPJ2", b"IPJ3", b"IPJ4", b"IPJ5", b"IPN1")
LOCAL_SIZE = 120
# One-byte IPJ5 extension, distinct from the 16/32/64 luma grid pitches.
FUSED = b"\x80"
W, H = 3840, 2160
I2_STEP = 150
TRADITIONAL_RESIDUALS = (b"ICR1", b"ICR3", b"ICR4", b"ICR5", b"ICR8", b"ICR9")


class TensorWorkerError(RuntimeError):
    pass


class Session:
    def __init__(self, device=None, external=None, batch=None):
        # A batch may span many ipl-image processes. Only a failed LinAlg
        # attempt is sticky; Vulkan still has the usual fallback chain.
        self.batch = batch
        self.requested = None if batch and device == "d3d12-linalg" else device
        self.external = external
        self.process = self.backend = self.profile = None
        self.unavailable = set()
        self.convert = convert
        self.tensor_version = 0
        self.compact_header = False
        self.sparse_z = False
        self.mapping = None

    def choices(self):
        if self.requested:
            return [self.requested]
        if self.batch and (self.batch / "linalg-unavailable").is_file():
            self.unavailable.add("d3d12-linalg")
        return [d for d in WORKERS if d not in self.unavailable]

    def disable_linalg(self):
        self.unavailable.add("d3d12-linalg")
        if self.batch:
            (self.batch / "linalg-unavailable").touch()

    def drop_failed(self):
        if self.backend == "d3d12-linalg":
            self.disable_linalg()
        else:
            self.unavailable.add(self.backend)
        self.close()

    def close(self):
        if self.mapping is not None:
            self.mapping.close()
            self.mapping = None
        self.tensor_version = 0
        self.compact_header = False
        self.sparse_z = False
        if self.process:
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
            self.process.wait()
            self.process.stdout.close()
            self.process = None

    def start(self, profile):
        # N17L and N17B do not share entropy contexts.
        if self.process and (not profile or self.profile == profile):
            return
        choices = self.choices()
        errors = []
        for device in choices:
            if profile and (device == "d3d12-linalg") != (profile == b"N17L"):
                continue
            self.close()
            try:
                self.process = subprocess.Popen(
                    [BUILD / "neural" / WORKERS[device], "session-fast" if profile == b"N17F" else "session"],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
                line = self.process.stdout.readline()
                ready = json.loads(line) if line else {}
                if ready.get("backend") == device:
                    self.tensor_version = ready.get("tensor_version", 0)
                    self.compact_header = ready.get("compact_header", False)
                    self.sparse_z = ready.get("sparse_z", False)
                    self.backend = device
                    self.profile = profile or (b"N17L" if device == "d3d12-linalg" else b"N17B")
                    return
                errors.append(f"{device} failed to initialize")
            except (OSError, ValueError) as error:
                errors.append(f"{device}: {error}")
            self.close()
            if not profile and not self.requested and device == "d3d12-linalg":
                self.disable_linalg()
        raise RuntimeError("No compatible N17 worker: " + (", ".join(errors) or "device/profile mismatch"))

    def tensor(self, job, w, h, data, channels=1):
        profile = None
        if job == "decode":
            profiles = COLOR_PROFILES if channels == 3 else GRAY_PROFILES
            if data[:4] not in profiles:
                raise ValueError("Invalid dynamic N17 profile")
            profile = b"N17L" if data[:4] in (profiles[0], b"N17S") else b"N17B"
        self.start(profile)
        if job == "decode" and data[:4] == b"N17S" and not self.compact_header:
            raise ValueError("N17S requires an updated LinAlg worker")
        if self.tensor_version != 1:
            raise RuntimeError("Dynamic N17 requires an updated compatible GPU worker")
        if self.mapping is None:
            self.tag = "IPL17-" + uuid.uuid4().hex
            self.mapping = mmap.mmap(-1, 64 << 20, tagname=self.tag)
        n = len(data)
        if n > len(self.mapping):
            raise ValueError("Oversized tensor packet")
        self.mapping[:n] = data
        if job != "decode":
            n = (n+3) & ~3
        try:
            self.process.stdin.write(f"{job}\t@{w},{h},{n},{channels}\t{self.tag}\n")
            self.process.stdin.flush()
            line = self.process.stdout.readline()
        except BrokenPipeError:
            line = ""
        result = json.loads(line) if line else {}
        size = result.get("bytes", 0)
        if not 0 < size <= len(self.mapping) or job.split(":")[0] not in result:
            raise TensorWorkerError(f"N17 dynamic worker failed during {job}")
        return self.mapping[:size]

    def run(self, job, src, dst):
        if self.external:
            subprocess.run([self.external, job, src, dst], check=True, stdout=subprocess.DEVNULL)
            self.backend = "external"
            return
        profile = None
        if job == "decode":
            with src.open("rb") as f:
                profile = f.read(4)
        while True:
            self.start(profile)
            try:
                self.process.stdin.write(f"{job}\t{src}\t{dst}\n")
                self.process.stdin.flush()
                line = self.process.stdout.readline()
            except BrokenPipeError:
                line = ""
            if line and job.split(":")[0] in json.loads(line):
                return
            # Some drivers fail at first dispatch, after worker initialization.
            if profile or self.requested or dst.exists() or self.backend == "cpu":
                raise RuntimeError(f"N17 {self.backend} failed during {job}")
            self.drop_failed()


def convert(src, dst, w, h, to_rgb=False):
    if to_rgb:
        fmt, out = "yuv420p10le", "rgb48le"
        spec = "in_color_matrix=bt709:in_h_chr_pos=128:in_v_chr_pos=128"
    else:
        fmt, out = "rgb48le", "yuv420p10le"
        spec = "out_color_matrix=bt709:out_h_chr_pos=128:out_v_chr_pos=128"
    vf = f"scale={spec}:in_range=full:out_range=full:flags=bicubic+accurate_rnd+full_chroma_int,format={out}"
    subprocess.run([FFMPEG, "-nostdin", "-loglevel", "error", "-xerror", "-y", "-f", "rawvideo",
                    "-video_size", f"{w}x{h}", "-pixel_format", fmt, "-color_range", "pc", "-i", src,
                    "-vf", vf, "-frames:v", "1", "-threads:v", "1", "-pix_fmt", "+" + out,
                    "-f", "rawvideo", dst], check=True)


def raster(src, dst, w, h, pad):
    # The trained graph has a fixed canvas. Repeat the border, never rescale.
    if (w, h) == (W, H):
        try:
            dst.hardlink_to(src)
        except OSError:
            shutil.copyfile(src, dst)
        return
    with src.open("rb") as f, dst.open("wb") as out:
        for _ in range(h):
            row = f.read(6 * (w if pad else W))
            row = row + row[-6:] * (W - w) if pad else row[:6*w]
            out.write(row)
        if pad:
            for _ in range(H - h):
                out.write(row)


def blend(a, b, dst, w, h, add):
    raw = ["-f", "rawvideo", "-video_size", f"{w}x{h}", "-pixel_format", "yuv420p10le", "-i"]
    expr = "A+B-512" if add else "A-B+512"
    subprocess.run([FFMPEG, "-nostdin", "-y", "-v", "error", *raw, a, *raw, b, "-filter_complex",
                    f"blend=all_expr='clip({expr},0,1023)'", "-frames:v", "1", "-pix_fmt",
                    "+yuv420p10le", "-f", "rawvideo", dst], check=True)


def pack(dst, w, h, base, side=b"", residual=b"", *, uhd_detail=False):
    body = struct.pack("<HHI", w, h, len(base)) + base + side + residual
    tag = b"IPJ3" if uhd_detail else b"IPJ2" if residual else b"IPJ1" if side else b"IPN1"
    if len(side) == LOCAL_SIZE:
        tag = b"IPJ5" if residual else b"IPJ4"
    dst.write_bytes(tag + body + struct.pack("<I", zlib.crc32(body)))


def unpack(packet):
    if packet.stat().st_size > 256 << 20:
        raise ValueError("Oversized neural tile")
    buf = packet.read_bytes()
    if buf[:4] in PROFILES:
        return W, H, buf, b"", b""
    if len(buf) < 16 or buf[:4] not in MAGICS:
        raise ValueError("Invalid neural envelope")
    w, h, n = struct.unpack_from("<HHI", buf, 4)
    local = buf[:4] in (b"IPJ4", b"IPJ5")
    end = 12 + n + (LOCAL_SIZE if local else 0 if buf[:4] == b"IPN1" else 468)
    residual = buf[end:-4]
    header = 76 if buf[12:16] == b"N17S" else 428
    if not (1 <= w <= W and 1 <= h <= H and header <= n <= 128 << 20 and buf[12:16] in (*PROFILES, *COLOR_PROFILES)
            and (not local or (w, h) == (W, H))
            and len(buf) >= end + 4 and bool(residual) == (buf[:4] in (b"IPJ2", b"IPJ3", b"IPJ5"))
            and (buf[:4] != b"IPJ2" or residual[:4] in TRADITIONAL_RESIDUALS)
            and (buf[:4] != b"IPJ3" or ((w, h) == (W, H) and residual[:4] in
                 (b"IPR5", b"IPW2", b"IPE1", b"IPF1", b"IPP2", b"ICRJ", b"ICRK", b"ICRT")))
            and zlib.crc32(buf[4:-4]) == int.from_bytes(buf[-4:], "little")):
        raise ValueError("Invalid neural tile dimensions, length or CRC")
    return w, h, buf[12:12+n], buf[12+n:end], residual


def reconstruct(session, base, work, w, h):
    full = work / "full.rgb16"
    session.run("decode", base, full)
    if full.stat().st_size != W * H * 6:
        raise ValueError("Invalid N17 reconstruction")
    if (w, h) == (W, H):
        return full
    rgb = work / "cropped.rgb16"
    raster(full, rgb, w, h, False)
    return rgb


def encode(session, source, output, work, w, h, q, joint, rgb, encode_residual, *, dynamic=False, i2=False,
           neural_step=None, admit_base=None, sparse_z=False):
    ref = source
    if not rgb:
        source = work / "source.rgb16"
        session.convert(ref, source, w, h, True)
    step = neural_step if neural_step is not None else (I2_STEP if i2 else q if q >= 25 else 100)
    if dynamic and not session.external:
        session.start(None)
    if dynamic and session.tensor_version == 1:
        job = "encode-sparse" if sparse_z else "encode"
        data = session.tensor(f"{job}:{step}", w, h, source.read_bytes(), 3)
        if not joint:
            pack(output, w, h, data)
            return
        if admit_base and session.compact_header:
            from ipl_hyper import short_header
            data = short_header(data)
        if admit_base and not admit_base(data):
            return False
        rec = work / "reconstructed.rgb16"
        rec.write_bytes(session.tensor("decode", w, h, data, 3)[:6*w*h])
    else:
        packed = work / "input.rgb16"
        if (w, h) == (W, H) and source.suffix == ".rgb16":
            packed = source
        else:
            raster(source, packed, w, h, True)
        base = work / "base.n17"
        # File workers refuse to overwrite a previous trial in the same tile directory.
        if neural_step is not None:
            base.unlink(missing_ok=True)
            (work / "full.rgb16").unlink(missing_ok=True)
        session.run("encode" if step == 100 else f"encode:{step}", packed, base)
        if not joint:
            if (w, h) == (W, H):
                base.replace(output)
            else:
                pack(output, w, h, base.read_bytes())
            return
        data = base.read_bytes()
        if admit_base and not admit_base(data):
            return False
        rec = reconstruct(session, base, work, w, h)
    if rgb:
        ref = work / "source.yuv"
        session.convert(source, ref, w, h)
    yuv, side = work / "neural.yuv", work / "joint.bin"
    session.convert(rec, yuv, w, h)
    subprocess.run([BUILD / "ink-d3d.exe", "fit-joint", str(w), str(h), ref, yuv, side], check=True)
    residual = b""
    if i2 or q < 25:
        filtered, diff = work / "filtered.yuv", work / "diff.yuv"
        subprocess.run([BUILD / "ink-d3d.exe", "apply-joint", str(w), str(h), yuv, side, filtered], check=True)
        blend(ref, filtered, diff, w, h, False)
        residual = encode_residual(diff)
    pack(output, w, h, data, side.read_bytes(), residual, uhd_detail=i2 and (w, h) == (W, H))
    return True


def decode(session, packet, output, work, workers, *, restore_detail=None):
    w, h, data, side, residual = unpack(packet)
    if data[:4] in COLOR_PROFILES:
        rec = work / "reconstructed.rgb16"
        rec.write_bytes(session.tensor("decode", w, h, data, 3)[:6*w*h])
    else:
        base = work / "base.n17"
        base.write_bytes(data)
        rec = reconstruct(session, base, work, w, h)
    if not side:
        rec.replace(output)
        return True
    yuv, params = work / "neural.yuv", work / "joint.bin"
    session.convert(rec, yuv, w, h)
    if len(side) == LOCAL_SIZE:
        import ipl_local
        pixels = ipl_local.apply(yuv.read_bytes(), side)
        if residual == FUSED:
            from uhd.r5 import restore_fused
            pixels = restore_fused(pixels, getattr(session, "devices", None))
            if pixels is None:
                raise RuntimeError("IPJ5 fusion restoration requires DirectML and fused.onnx")
        elif residual[:1] == b"\x81":
            import ipl_contour
            pixels = ipl_contour.apply(pixels, residual)
        elif residual:
            pixels = ipl_local.apply_grid(pixels, residual)
        output.write_bytes(pixels)
        return False
    params.write_bytes(side)
    filtered = work / "filtered.yuv" if residual else output
    subprocess.run([BUILD / "ink-d3d.exe", "apply-joint", str(w), str(h), yuv, params, filtered], check=True)
    if residual:
        stream, diff = work / "residual.ink", work / "diff.yuv"
        if residual[:4] in TRADITIONAL_RESIDUALS:
            stream.write_bytes(residual)
            subprocess.run([BUILD / "ink-d3d.exe", "dec", str(workers), stream, diff], check=True)
        else:
            import uhd
            pixels = uhd.decode(residual, workers, cpu=session.requested == "cpu",
                                devices=getattr(session, "devices", None),
                                r5_fp16=getattr(session, "r5_fp16", False))
            if restore_detail:
                output.write_bytes(restore_detail(filtered, pixels))
                return False
            diff.write_bytes(pixels)
        if diff.stat().st_size != yuv.stat().st_size:
            raise ValueError("Residual frame size mismatch")
        blend(filtered, diff, output, w, h, True)
    return False
