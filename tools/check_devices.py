"""Check routing without executing a different GPU backend."""
from io import StringIO
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fusion


class DeviceRouting(unittest.TestCase):
    def setUp(self):
        self.called = []
        self.fail = set()
        self.dispatch_failure = set()
        def worker(cmd, **kwargs):
            device = next(k for k,v in fusion.WORKERS.items() if v == cmd[0].name)
            self.called.append((device, cmd[1]))
            if device in self.fail:
                raise FileNotFoundError(device)
            lines = '{"backend":"' + device + '"}\n'
            if device not in self.dispatch_failure:
                lines += '{"encode":{}}\n'
            return SimpleNamespace(stdin=StringIO(), stdout=StringIO(lines), wait=lambda: 0)
        mock = patch.object(fusion.subprocess, "Popen", worker)
        mock.start()
        self.addCleanup(mock.stop)

    def session(self, device=None):
        session = fusion.Session(device)
        self.addCleanup(session.close)
        return session

    def test_priority(self):
        self.fail = {"d3d12-linalg", "vulkan", "d3d12", "d3d11"}
        self.session().start(None)
        self.assertEqual([x[0] for x in self.called], ["d3d12-linalg", "vulkan", "d3d12", "d3d11", "cpu"])

    def test_dispatch_fallback(self):
        self.dispatch_failure.add("d3d12-linalg")
        session = self.session()
        session.run("encode", Path("input.rgb16"), Path("unused-test-output.n17"))
        self.assertEqual(session.backend, "vulkan")
        self.assertEqual(session.profile, b"N17B")

    def test_pinned(self):
        self.fail.add("d3d12-linalg")
        with self.assertRaises(RuntimeError):
            self.session("d3d12-linalg").start(None)
        self.assertEqual(self.called, [("d3d12-linalg", "session")])

    def test_profiles(self):
        session = self.session()
        session.start(b"N17B")
        session.start(b"N17F")
        session.start(b"N17L")
        self.assertEqual(self.called, [("vulkan", "session"), ("vulkan", "session-fast"),
                                       ("d3d12-linalg", "session")])
        with self.assertRaises(RuntimeError):
            self.session("vulkan").start(b"N17L")


if __name__ == "__main__":
    unittest.main()
