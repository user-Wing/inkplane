"""Locate an external FFmpeg/FFprobe pair for the Windows image bridge."""
from functools import cache
import os
from pathlib import Path
import subprocess


def candidates():
    if path := os.getenv("IPL_FFMPEG"):
        yield Path(path)
    home = Path.home()
    yield (home/"Documents/Open Source Projects/VS-Renderer-GUI/.deps/ffmpeg-enhanced"
           / "10-full-shared-svt420fix-20261115-release")
    for entry in os.get_exec_path():
        path = Path(entry.strip('"'))
        if path.is_absolute() and not path.drive.startswith("\\\\"):
            yield path
    yield Path(home.anchor)/"ffmpeg/bin"
    yield Path(os.getenv("ProgramFiles", r"C:\Program Files"))/"ffmpeg/bin"
    yield home/"scoop/apps/ffmpeg/current/bin"
    local = Path(os.getenv("LOCALAPPDATA", home/"AppData/Local"))
    yield local/"Programs/ffmpeg/bin"
    yield local/"Microsoft/WinGet/Links"
    yield from (local/"Microsoft/WinGet/Packages").glob("Gyan.FFmpeg*/ffmpeg-*/bin")


def _pair(path):
    exe = Path(path).absolute()
    if exe.is_dir():
        exe /= "ffmpeg.exe"
    if exe.name.lower() != "ffmpeg.exe":
        raise ValueError("Select ffmpeg.exe or its directory")
    probe = exe.with_name("ffprobe.exe")
    for tool in (exe, probe):
        if not tool.is_file():
            raise FileNotFoundError(f"Missing {tool}")
    return exe, probe


def _version(tool):
    try:
        proc = subprocess.run([tool, "-version"], cwd=tool.parent, timeout=3, capture_output=True,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f"{tool.name} timed out") from error
    fields = proc.stdout.decode("utf-8", "replace").split(maxsplit=3)
    if proc.returncode or len(fields) < 3 or fields[:2] != [tool.stem.lower(), "version"]:
        raise RuntimeError(f"Cannot verify {tool.name}. Check the executable and its DLLs")
    return fields[2]


def find_ffmpeg(path=None):
    for candidate in ([path] if path is not None else candidates()):
        try:
            exe, probe = _pair(candidate)
            version = _version(exe)
            _version(probe)
            return dict(ffmpeg=str(exe), ffprobe=str(probe), version=version)
        except (OSError, RuntimeError, ValueError):
            if path is not None:
                raise
    raise FileNotFoundError("No working ffmpeg.exe and ffprobe.exe pair found. Set IPL_FFMPEG")


class FFmpeg(os.PathLike):
    # Raw frames, device detection and help may never invoke FFmpeg. The GUI
    # validates once and passes IPL_FFMPEG to each child of the batch.
    @cache
    def __fspath__(self):
        if path := os.getenv("IPL_FFMPEG"):
            return str(_pair(path)[0])
        return find_ffmpeg()["ffmpeg"]
