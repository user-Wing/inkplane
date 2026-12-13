"""Single-frame image I/O. The interchange format is straight RGBA64LE."""

import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from ffmpeg_path import FFmpeg
from fusion import BUILD
from large_png import write_png

FFMPEG = FFmpeg()


def _run(tool, *args):
    tool = Path(tool)
    if not tool.is_file():
        raise FileNotFoundError(f"Missing {tool}. Set IPL_FFMPEG to ffmpeg.exe with ffprobe.exe alongside it")
    proc = subprocess.run([tool, "-v", "error", *args], capture_output=True,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if proc.returncode:
        raise RuntimeError(f"{tool.name}: {proc.stderr.decode('utf-8', errors='replace').strip()}")
    return proc.stdout


def _read_jxl(source, out, with_depth):
    helper = BUILD / "ipl-jxl.exe"
    if not helper.is_file():
        raise FileNotFoundError("FFmpeg cannot read this JPEG XL frame. Build ipl-jxl.exe with JXL_DIR set")
    result = subprocess.run([helper, source, out], capture_output=True,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode:
        details = result.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(f"JPEG XL decode failed ({result.returncode}): {details}")
    w, h, *bits = map(int, result.stdout.split())
    if out.stat().st_size != 8*w*h:
        raise ValueError(f"Incomplete JPEG XL raster for {w}x{h}")
    depth = bits[0] if bits and bits[0] in (8, 10) else 16
    return (w, h, depth) if with_depth else (w, h)


def _large_frame(w, h):
    # FFmpeg checks an aligned RGBA64 frame against signed 32-bit allocation limits.
    return (8*w + 1024) * (h + 128) >= 0x7fffffff


def read_image(source: Path, out: Path, *, with_depth=False):
    jxl = source.suffix.lower() == ".jxl"
    if with_depth and jxl and (BUILD / "ipl-jxl.exe").is_file():
        # FFmpeg may expose an integer JXL of any precision as RGB48.
        return _read_jxl(source, out, True)
    try:
        probe = _run(Path(FFMPEG).with_name("ffprobe.exe"), "-select_streams", "v", "-show_entries",
                     "stream=width,height,pix_fmt,alpha_mode", "-of", "json", source)
    except RuntimeError:
        if jxl:
            return _read_jxl(source, out, with_depth)
        raise
    streams = json.loads(probe).get("streams", [])
    if not streams or not streams[0].get("width") or not streams[0].get("height"):
        if jxl:
            return _read_jxl(source, out, with_depth)
        raise ValueError("FFprobe did not return valid image dimensions. Check the file and FFmpeg decoder")
    image = streams[0]
    w, h = image["width"], image["height"]
    if not (1 <= w <= 262144 and 1 <= h <= 262144):
        raise ValueError(f"Image dimensions {w}x{h} outside IPL range 1..262144")
    if jxl and _large_frame(w, h):
        return _read_jxl(source, out, with_depth)
    high = re.search(r"(?:9|10|12|14|16|48|64|f32)(?:be|le)$", image["pix_fmt"])
    filters = ["-vf", "unpremultiply=inplace=1"] if image.get("alpha_mode") == "premultiplied" else []
    args = ["-nostdin", "-y", "-noautorotate", "-i", source]
    with TemporaryDirectory(dir=out.parent) as tmp:
        raw = out if high else Path(tmp) / "rgba.raw"
        _run(FFMPEG, *args, "-map", "0:v:0", *filters, "-frames:v", "1",
             "-pix_fmt", "rgba64le" if high else "rgba", "-f", "rawvideo", raw)
        if not high:
            # Direct swscale promotion can change both 8-bit colors and alpha.
            with raw.open("rb") as src, out.open("wb") as dst:
                while chunk := src.read(1 << 20):
                    row = bytearray(2 * len(chunk))
                    row[::2] = row[1::2] = chunk
                    dst.write(row)
        if out.stat().st_size != w * h * 8:
            raise ValueError("Decoded image does not match its declared dimensions")
        if source.suffix.lower() == ".avif" and len(streams) > 1 and streams[1]["pix_fmt"].startswith("gray"):
            # AVIF carries opacity in a separate monochrome stream.
            a = Path(tmp) / "alpha.raw"
            _run(FFMPEG, *args, "-map", "0:v:1", "-frames:v", "1", "-pix_fmt", "gray16le", "-f", "rawvideo", a)
            if (streams[1]["width"], streams[1]["height"]) != (w, h) or a.stat().st_size != w * h * 2:
                raise ValueError("AVIF alpha dimensions differ from the image")
            with a.open("rb") as src, out.open("r+b") as dst:
                while chunk := src.read(1 << 20):
                    row = bytearray(dst.read(4 * len(chunk)))
                    row[6::8], row[7::8] = chunk[::2], chunk[1::2]
                    dst.seek(-len(row), 1)
                    dst.write(row)
    return (w, h, 16 if high else 8) if with_depth else (w, h)


def write_image(raw: Path, dest: Path, w: int, h: int, alpha: bool, depth=16):
    if raw.stat().st_size != 8 * w * h:
        raise ValueError("Expected one RGBA64LE frame")
    ext = dest.suffix.lower()
    if ext == ".png" and (depth == 8 or _large_frame(w, h)):
        return write_png(raw, dest, w, h, alpha, depth)
    fmt = "rgba64le"
    le = "rgba64le" if alpha else "rgb48le"
    if depth == 8 and ext in (".jxl", ".tif", ".tiff"):
        # Bypass swscale rounding on exact byte-replicated RGB and alpha.
        compact = raw.with_name("frame.rgba8")
        with raw.open("rb") as src, compact.open("xb") as dst:
            while chunk := src.read(1 << 20):
                dst.write(chunk[1::2])
        raw, fmt, le = compact, "rgba", "rgba" if alpha else "rgb24"
    options = ["-map", "0:v:0", "-frames:v", "1"]
    mux = ["-f", "image2", "-update", "1"]
    if ext == ".png":
        options += ["-c:v", "png", "-pix_fmt", "rgba64be" if alpha else "rgb48be"]
    elif ext == ".jxl":
        options += ["-c:v", "libjxl", "-distance", "0", "-effort", "5", "-pix_fmt", le]
    elif ext in (".tif", ".tiff"):
        options += ["-c:v", "tiff", "-compression_algo", "deflate", "-pix_fmt", le]
    elif ext in (".jpg", ".jpeg"):
        options += ["-c:v", "mjpeg", "-q:v", "2", "-pix_fmt", "yuvj444p"]
    elif ext == ".webp":
        # Quantize once to the nearest 8-bit sample before swscale takes the high byte.
        lut = ":".join(f"{c}=round(val/257)*256" for c in ("rgba" if alpha else "rgb"))
        options += ["-c:v", "libwebp", "-lossless", "1", "-pix_fmt", "bgra",
                    "-vf", "lutrgb=" + lut + ("" if alpha else ":a=65535")]
    elif ext == ".avif":
        mux = ["-f", "avif"]
        options += ["-c:v", "libaom-av1", "-still-picture", "1", "-cpu-used", "6",
                    "-crf:v:0", "12", "-pix_fmt:v:0", "yuv444p10le"]
        if alpha:
            options += ["-map", "0:v:0", "-filter:v:1", "alphaextract", "-pix_fmt:v:1", "gray10le", "-crf:v:1", "0"]
    else:
        raise ValueError(f"Unsupported output image extension: {ext}")
    _run(FFMPEG, "-nostdin", "-y", "-f", "rawvideo", "-pixel_format", fmt,
         "-video_size", f"{w}x{h}", "-i", raw, *options, *mux, dest)
