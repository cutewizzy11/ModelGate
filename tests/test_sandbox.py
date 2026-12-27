"""Tests for resource-limited loading (modelgate.sandbox).

Misbehaving children (sleeping, spinning, forging output) are simulated by swapping the child's code
(`sandbox._CHILD_CODE`), so the limit tests do not depend on how fast the machine is.

Every load starts a new Python process, which can take a minute on a busy machine. The wall-clock limit
is therefore stretched to PATIENCE for all tests but the one that checks that limit.
"""
import contextlib
import io
import json
import os
import pickle
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from modelgate import Limits, load_verified, parse_allow, sandboxed_loads
from modelgate import sandbox
from modelgate.__main__ import main
from modelgate.verified import LoadRefused

PREFIX = "import sys; sys.path.insert(0, sys.argv[1]); import modelgate.sandbox as s; "
PATIENCE = 600                                                 # seconds
EVIL = b"\x80\x02cposix\nsystem\nX\x04\x00\x00\x00echo\x85R."


def child(body):
    return mock.patch.object(sandbox, "_CHILD_CODE", PREFIX + body)


def alive(pid):
    if os.name == "nt":
        import ctypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.restype = ctypes.c_void_p
        h = k32.OpenProcess(0x1000, False, pid)             # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        k32.GetExitCodeProcess(ctypes.c_void_p(h), ctypes.byref(code))
        k32.CloseHandle(ctypes.c_void_p(h))
        return code.value == 259                              # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        real = subprocess.Popen.communicate

        def communicate(proc, input=None, timeout=None):
            return real(proc, input, None if timeout is None else max(timeout, PATIENCE))

        self.patience = mock.patch.object(subprocess.Popen, "communicate", communicate)
        self.patience.start()
        self.addCleanup(self.patience.stop)

    def p(self, name):
        return os.path.join(self.tmp.name, name)

    def cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = main(list(argv))
            except SystemExit as e:
                code = e.code
        return code, out.getvalue(), err.getvalue()


class RoundTripTests(Base):
    def test_plain_data_round_trips(self):
        obj = {"a": [1, 2, 3], "t": (1.5, "x", None, True), "b": b"bytes", "n": {"deep": [[], {}]}, "s": {1, 2}}
        self.assertEqual(sandboxed_loads(pickle.dumps(obj, protocol=4)), obj)

    def test_allow_list_is_applied_in_the_child(self):
        from decimal import Decimal
        data = pickle.dumps({"n": Decimal("1.50")}, protocol=4)
        with self.assertRaises(LoadRefused) as cm:
            sandboxed_loads(data)                               # default allow list: Decimal is not on it
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("blocked global", str(cm.exception))
        self.assertEqual(sandboxed_loads(data, allow=parse_allow(presets=["stdlib-data"])), {"n": Decimal("1.50")})

    def test_a_dangerous_pickle_is_refused_by_the_child_even_without_the_parent_scan(self):
        with self.assertRaises(LoadRefused) as cm:
            sandboxed_loads(EVIL)
        self.assertEqual(cm.exception.code, 2)

    def test_numpy_arrays(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")
        arr = {"w": np.arange(12, dtype="float32").reshape(3, 4), "i": np.array([1, 2, 3])}
        out = sandboxed_loads(pickle.dumps(arr, protocol=4), limits=Limits(memory_mb=2048))
        self.assertTrue((out["w"] == arr["w"]).all() and out["w"].dtype == arr["w"].dtype)
        self.assertTrue((out["i"] == arr["i"]).all())

    def test_load_verified_with_limits(self):
        path = self.p("m.pkl")
        with open(path, "wb") as fh:
            pickle.dump({"k": [1, 2]}, fh, protocol=4)
        obj, report = load_verified(path, limits=Limits())
        self.assertEqual(obj, {"k": [1, 2]})
        self.assertEqual(report.verdict, "no-issues-found")
        with open(path, "wb") as fh:
            fh.write(EVIL)
        with self.assertRaises(LoadRefused) as cm:           # refused by the scan, before any child starts
            load_verified(path, limits=Limits())
        self.assertEqual(cm.exception.code, 2)


class LimitTests(Base):
    def test_memory_limit_stops_a_child_that_allocates_too_much(self):
        body = ("s._apply_self_limits(int(sys.argv[2]), int(sys.argv[3])); "
                "x = bytearray(1024 * 1024 * 1024); print(len(x))")
        with child(body):
            with self.assertRaises(LoadRefused) as cm:
                sandboxed_loads(pickle.dumps(1, protocol=4), limits=Limits(memory_mb=256))
        self.assertRegex(str(cm.exception), r"memory")

    def test_memory_limit_on_real_data_and_a_working_control(self):
        # same limit, small data: loads fine, so it is the size of the data that is refused below
        small = pickle.dumps(list(range(1000)), protocol=4)
        self.assertEqual(sandboxed_loads(small, limits=Limits(memory_mb=128)), list(range(1000)))
        big = pickle.dumps([0] * 30_000_000, protocol=4)      # ~240 MB once loaded; refused before any re-scan
        with self.assertRaises(LoadRefused) as cm:
            sandboxed_loads(big, limits=Limits(memory_mb=128))
        self.assertRegex(str(cm.exception), r"memory")

    def test_output_limit(self):
        data = pickle.dumps(b"x" * (3 * 1024 * 1024), protocol=4)
        with self.assertRaises(LoadRefused) as cm:
            sandboxed_loads(data, limits=Limits(max_output_mb=1))
        self.assertIn("output limit", str(cm.exception))

    def test_wall_clock_limit_kills_the_child(self):
        self.patience.stop()                                  # the real limit is what is under test
        pidfile = self.p("pid")
        body = (f"import os, time; open({pidfile!r}, 'w').write(str(os.getpid())); time.sleep({PATIENCE})")
        with child(body):
            for wall in (2, 15, 120):                         # longer only if the child had not started yet
                with self.assertRaises(LoadRefused) as cm:
                    sandboxed_loads(pickle.dumps(1, protocol=4), limits=Limits(wall_seconds=wall))
                self.assertIn("wall-clock limit", str(cm.exception))
                if os.path.exists(pidfile) and os.path.getsize(pidfile):
                    break
        with open(pidfile) as fh:
            pid = int(fh.read())
        for _ in range(50):                                   # give the OS a moment to reap it
            if not alive(pid):
                break
            time.sleep(0.1)
        self.assertFalse(alive(pid), "the child must not outlive the limit")

    def test_cpu_limit_kills_a_spinning_child(self):
        body = ("s._apply_self_limits(int(sys.argv[2]), int(sys.argv[3])); "
                "x = 0\nwhile True:\n    x += 1")
        with child(body):
            with self.assertRaises(LoadRefused) as cm:
                sandboxed_loads(pickle.dumps(1, protocol=4), limits=Limits(cpu_seconds=1))
        # "no result" means the CPU limit stopped it; the wall clock would have said so instead
        self.assertIn("no result", str(cm.exception))

    def test_a_child_that_exits_without_a_reply(self):
        with child("sys.exit(3)"):
            with self.assertRaises(LoadRefused) as cm:
                sandboxed_loads(pickle.dumps(1, protocol=4))
        self.assertIn("exit code 3", str(cm.exception))

    def test_limits_validation(self):
        for kw in ({"memory_mb": 10}, {"memory_mb": 0}, {"cpu_seconds": 0}, {"wall_seconds": 0},
                   {"max_output_mb": 0}, {"cpu_seconds": 10 ** 9}):
            with self.subTest(kw):
                with self.assertRaises(ValueError):
                    Limits(**kw)


class IsolationTests(Base):
    def test_child_environment_is_scrubbed(self):
        envfile = self.p("env.json")
        body = (f"import os, json; open({envfile!r}, 'w').write(json.dumps(sorted(os.environ))); "
                "s._child_main(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))")
        with mock.patch.dict(os.environ, {"MODELGATE_TEST_SECRET": "topsecret", "AWS_SECRET_ACCESS_KEY": "x",
                                          "GITHUB_TOKEN": "y"}):
            with child(body):
                self.assertEqual(sandboxed_loads(pickle.dumps([1], protocol=4)), [1])
        with open(envfile) as fh:
            names = json.load(fh)
        for secret in ("MODELGATE_TEST_SECRET", "AWS_SECRET_ACCESS_KEY", "GITHUB_TOKEN"):
            self.assertNotIn(secret, names)
        self.assertIn("OPENBLAS_NUM_THREADS", names)

    def test_pythonpath_and_cwd_cannot_inject_code(self):
        """-I and a scrubbed environment: a planted json.py must not be imported by the child."""
        evil_dir = self.p("evil")
        os.mkdir(evil_dir)
        marker = self.p("pwned")
        for name in ("json.py", "pickle.py", "sitecustomize.py", "usercustomize.py"):
            with open(os.path.join(evil_dir, name), "w") as fh:
                fh.write(f"open({marker!r}, 'w').write('x')\n")
        with mock.patch.dict(os.environ, {"PYTHONPATH": evil_dir, "PYTHONSTARTUP": os.path.join(evil_dir, "json.py")}):
            self.assertEqual(sandboxed_loads(pickle.dumps({"a": 1}, protocol=4)), {"a": 1})
        self.assertFalse(os.path.exists(marker))

    def test_hostile_child_output_is_not_trusted(self):
        body = f"sys.stdout.buffer.write(b'O' + bytes.fromhex({EVIL.hex()!r})); sys.stdout.flush()"
        with child(body):
            with self.assertRaises(LoadRefused) as cm:
                sandboxed_loads(pickle.dumps(1, protocol=4))
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("did not scan clean", str(cm.exception))

    def test_memo_bomb_in_child_output_is_not_trusted(self):
        bomb = b"\x80\x04}r\xff\xff\xff\x7fX\x01\x00\x00\x00aK\x01u."
        body = f"sys.stdout.buffer.write(b'O' + bytes.fromhex({bomb.hex()!r})); sys.stdout.flush()"
        with child(body):
            with self.assertRaises(LoadRefused) as cm:
                sandboxed_loads(pickle.dumps(1, protocol=4))
        self.assertNotIn("wall-clock", str(cm.exception))     # refused by the parent's scan, not by waiting

    def test_garbage_and_unknown_replies(self):
        for reply in (b"", b"Zjunk", b"O" + b"\x00\x01garbage"):
            with self.subTest(reply=reply):
                with child(f"sys.stdout.buffer.write({reply!r}); sys.stdout.flush()"):
                    with self.assertRaises(LoadRefused):
                        sandboxed_loads(pickle.dumps(1, protocol=4))

    def test_no_child_is_left_running_after_a_normal_load(self):
        pidfile = self.p("pid")
        body = (f"import os; open({pidfile!r}, 'w').write(str(os.getpid())); "
                "s._child_main(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))")
        with child(body):
            sandboxed_loads(pickle.dumps([1], protocol=4))
        with open(pidfile) as fh:
            pid = int(fh.read())
        for _ in range(50):
            if not alive(pid):
                break
            time.sleep(0.1)
        self.assertFalse(alive(pid))


class SandboxCliTests(Base):
    def make(self, data, name="m.pkl"):
        path = self.p(name)
        with open(path, "wb") as fh:
            fh.write(data)
        return path

    def test_load_sandbox(self):
        path = self.make(pickle.dumps({"k": [1, 2]}, protocol=4))
        code, out, err = self.cli("load", path, "--sandbox")
        self.assertEqual(code, 0, err)
        self.assertIn("LOADED", out)
        self.assertIn("sandboxed: 1024 MiB memory, 30 s CPU, 60 s wall clock", out)
        code, out, _ = self.cli("load", path, "--limit-memory", "512", "--limit-cpu", "10", "--limit-time", "20", "--json")
        data = json.loads(out)
        self.assertEqual((code, data["loaded"]), (0, True))
        self.assertEqual(data["sandbox"], "512 MiB memory, 10 s CPU, 20 s wall clock")

    def test_unsafe_file_is_still_refused_and_limits_are_validated(self):
        path = self.make(EVIL, "e.pkl")
        code, out, _ = self.cli("load", path, "--sandbox")
        self.assertEqual(code, 2)
        self.assertIn("REFUSED", out)
        good = self.make(pickle.dumps([1], protocol=4), "g.pkl")
        self.assertEqual(self.cli("load", good, "--limit-memory", "10")[0], 3)
        self.assertEqual(self.cli("load", good, "--limit-time", "0")[0], 3)

    def test_without_the_flag_nothing_is_sandboxed(self):
        good = self.make(pickle.dumps([1], protocol=4), "g.pkl")
        code, out, _ = self.cli("load", good)
        self.assertEqual(code, 0)
        self.assertNotIn("sandboxed", out)

    def test_convert_plain_pickle_in_the_sandbox(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")
        path = self.make(pickle.dumps({"w": np.arange(6, dtype="float32")}, protocol=4), "a.pkl")
        code, out, err = self.cli("convert", path, "-o", self.p("a.safetensors"), "--limit-memory", "2048")
        self.assertEqual(code, 0, err + out)
        self.assertTrue(os.path.exists(self.p("a.safetensors")))
        code, out, _ = self.cli("convert", self.make(EVIL, "e.pkl"), "-o", self.p("e.safetensors"), "--sandbox")
        self.assertEqual(code, 2)
        self.assertFalse(os.path.exists(self.p("e.safetensors")))


if __name__ == "__main__":
    unittest.main()
