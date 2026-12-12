"""Check image bridge discovery without a system FFmpeg dependency."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ffmpeg_path as ff


class Discover(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        self.good = self.home / "中文 目录"
        self.good.mkdir()
        for tool in ("ffmpeg.exe", "ffprobe.exe"):
            (self.good/tool).touch()

    @staticmethod
    def version(args, **kwargs):
        tool = Path(args[0]).stem
        return subprocess.CompletedProcess(args, 0, f"{tool} version 8.1 test".encode())

    def test_explicit(self):
        exe = self.good / "ffmpeg.exe"
        with patch.object(subprocess, "run", self.version):
            info = ff.find_ffmpeg(self.good)
            self.assertEqual(info, ff.find_ffmpeg(exe))
            self.assertEqual(info["ffmpeg"], str(exe))
            self.assertEqual(info["ffprobe"], str(self.good/"ffprobe.exe"))
            self.assertEqual(info["version"], "8.1")
            with self.assertRaisesRegex(ValueError, "ffmpeg.exe"):
                ff.find_ffmpeg(self.good/"ffprobe.exe")
            (self.good/"ffprobe.exe").unlink()
            with self.assertRaisesRegex(OSError, "ffprobe.exe"):
                ff.find_ffmpeg(exe)

    def test_fallback(self):
        for tool in ("ffmpeg.exe", "ffprobe.exe"):
            (self.home/tool).touch()
        def broken(args, **kwargs):
            if Path(args[0]).parent == self.home:
                raise OSError("Missing DLL")
            return self.version(args)
        env = dict(IPL_FFMPEG=str(self.home), PATH=str(self.good))
        with patch.dict(os.environ, env), patch.object(Path, "home", return_value=self.home), \
                patch.object(subprocess, "run", broken):
            self.assertEqual(ff.find_ffmpeg()["ffmpeg"], str(self.good/"ffmpeg.exe"))
            with self.assertRaises(OSError):
                ff.find_ffmpeg(self.home)

    def test_no_current_directory(self):
        env = {"PATH": os.pathsep.join(["", ".", "bin", str(self.good)]), "USERPROFILE": str(self.home)}
        with patch.dict(os.environ, env, clear=True):
            candidates = list(ff.candidates())
            self.assertIn(self.good, candidates)
            self.assertTrue(all(p.is_absolute() for p in candidates))

    def test_batch_uses_selected_pair(self):
        with patch.dict(os.environ, {"IPL_FFMPEG": str(self.good)}), patch.object(subprocess, "run") as run:
            tool = ff.FFmpeg()
            self.assertEqual(Path(tool), self.good/"ffmpeg.exe")
            run.assert_not_called()

    def test_no_working_pair(self):
        with patch.object(ff, "candidates", return_value=[self.home, self.good]), \
                patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, b"wrong tool")):
            with self.assertRaisesRegex(FileNotFoundError, "IPL_FFMPEG"):
                ff.find_ffmpeg()


if __name__ == "__main__":
    unittest.main()
