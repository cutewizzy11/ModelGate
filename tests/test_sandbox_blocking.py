"""The sandboxed child must not touch files, the network or other processes while loading.

The probe class below stands for an allow-listed class whose __setstate__ does more than build a value.
Every action is harmless and aimed at things these tests own.
"""
import os
import pickle
import socket
import sys
import tempfile
import unittest
from unittest import mock

from modelgate import Limits, parse_allow, sandboxed_loads
from modelgate import sandbox
from modelgate.verified import LoadRefused

PROBE = '''
import os

with open(__file__, "rb") as _fh:          # an allow-listed module may read files while it is imported
    _fh.read(1)


class Probe:
    def __init__(self, action=None, target=None):
        self.state = (action, target)

    def __getstate__(self):
        return self.state

    def __setstate__(self, state):
        action, target = state
        if action == "write":
            open(target, "w").close()
        elif action == "os.open":
            os.close(os.open(target, os.O_WRONLY | os.O_CREAT))
        elif action == "read":
            open(target).read()
        elif action == "list":
            os.listdir(target)
        elif action == "remove":
            os.remove(target)
        elif action == "connect":
            import socket
            socket.create_connection(("127.0.0.1", target), timeout=5).close()
        elif action == "process":
            import subprocess, sys
            subprocess.run([sys.executable, "-c", "pass"])
        elif action == "system":
            os.system("exit 0")
        elif action == "library":
            import ctypes
            ctypes.CDLL(target)
        elif action == "swallow":
            try:
                open(target, "w").close()
            except Exception:
                pass
        self.state = (None, "done")        # nothing happens when the parent reads the result back
'''


class BlockingTests(unittest.TestCase):
    def setUp(self):
        self.modules = tempfile.TemporaryDirectory()      # importable by the child
        self.private = tempfile.TemporaryDirectory()      # not importable: stands for the user's files
        self.addCleanup(self.modules.cleanup)
        self.addCleanup(self.private.cleanup)
        with open(os.path.join(self.modules.name, "mg_probe.py"), "w") as fh:
            fh.write(PROBE)
        sys.path.insert(0, self.modules.name)
        self.addCleanup(sys.path.remove, self.modules.name)
        self.addCleanup(sys.modules.pop, "mg_probe", None)
        import mg_probe
        self.probe = mg_probe.Probe
        body = (f"import sys; sys.path.insert(0, sys.argv[1]); sys.path.insert(0, {self.modules.name!r}); "
                "import modelgate.sandbox as s; s._child_main(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))")
        patcher = mock.patch.object(sandbox, "_CHILD_CODE", body)
        patcher.start()
        self.addCleanup(patcher.stop)

    def path(self, name, content=None):
        path = os.path.join(self.private.name, name)
        if content is not None:
            with open(path, "w") as fh:
                fh.write(content)
        return path

    def load(self, action, target=None):
        data = pickle.dumps(self.probe(action, target), protocol=4)
        return sandboxed_loads(data, allow=parse_allow(["mg_probe:Probe"]), limits=Limits(wall_seconds=600))

    def blocked(self, action, target=None):
        with self.assertRaises(LoadRefused) as cm:
            self.load(action, target)
        self.assertIn("blocked", str(cm.exception))
        self.assertEqual(cm.exception.code, 2)

    def test_an_ordinary_class_still_loads(self):
        self.assertEqual(self.load(None).state, (None, "done"))

    def test_writing_a_file_is_blocked(self):
        for action in ("write", "os.open"):
            with self.subTest(action):
                target = self.path(action)
                self.blocked(action, target)
                self.assertFalse(os.path.exists(target))

    def test_reading_or_listing_private_files_is_blocked(self):
        self.blocked("read", self.path("secret", "token"))
        self.blocked("list", self.private.name)

    def test_dot_dot_out_of_an_import_folder_is_blocked(self):
        secret = self.path("secret", "token")
        self.blocked("read", os.path.join(self.modules.name, "..", os.path.basename(self.private.name), "secret"))
        self.assertTrue(os.path.exists(secret))

    def test_removing_a_file_is_blocked(self):
        target = self.path("keep", "x")
        self.blocked("remove", target)
        self.assertTrue(os.path.exists(target))

    def test_the_network_is_blocked(self):
        with socket.socket() as server:
            server.bind(("127.0.0.1", 0))
            server.listen()
            self.blocked("connect", server.getsockname()[1])
            server.settimeout(0.5)
            with self.assertRaises(OSError):
                server.accept()

    def test_new_processes_and_native_libraries_are_blocked(self):
        for action, target in (("process", None), ("system", None),
                               ("library", "kernel32" if os.name == "nt" else None)):
            with self.subTest(action):
                self.blocked(action, target)

    def test_catching_the_error_does_not_let_the_load_succeed(self):
        target = self.path("swallowed")
        self.blocked("swallow", target)
        self.assertFalse(os.path.exists(target))


if __name__ == "__main__":
    unittest.main()
