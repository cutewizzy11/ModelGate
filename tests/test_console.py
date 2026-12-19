"""A hostile file must not be able to crash the report.

Regression: a module name containing a character the console cannot encode (here a combining
cedilla, on a cp1252 console) made print() raise UnicodeEncodeError, so the user saw a traceback
instead of the verdict. Run in a subprocess with the real cp1252 stream encoding.
"""
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOSTILE = b"cmod\xcc\xa7ule\nfunc\n."           # GLOBAL "mod<U+0327>ule func"


def run(*args, encoding="cp1252"):
    env = dict(os.environ, PYTHONPATH=ROOT, PYTHONIOENCODING=encoding)
    env.pop("PYTHONUTF8", None)
    return subprocess.run([sys.executable, "-m", "modelgate", *args], capture_output=True, env=env, timeout=60)


class ConsoleEncodingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "h.pkl")
        with open(self.path, "wb") as fh:
            fh.write(HOSTILE)

    def check(self, proc, verdict):
        self.assertNotIn(b"Traceback", proc.stderr, proc.stderr.decode("ascii", "replace"))
        self.assertNotIn(b"UnicodeEncodeError", proc.stderr)
        self.assertIn(verdict, proc.stdout)
        proc.stdout.decode("ascii")                                                 # must be pure ASCII

    def test_scan_load_and_json_survive_an_unencodable_name(self):
        proc = run("scan", self.path)
        self.check(proc, b"SUSPICIOUS")
        self.assertIn(b"mod\\u0327ule", proc.stdout)                      # shown escaped, not dropped
        self.assertEqual(proc.returncode, 1)
        proc = run("load", self.path)
        self.check(proc, b"REFUSED")
        self.assertEqual(proc.returncode, 1)
        proc = run("scan", self.path, "--json")
        self.assertNotIn(b"Traceback", proc.stderr)

    def test_convert_survives_it_too(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("plain-pickle conversion needs numpy")
        proc = run("convert", self.path, "-o", os.path.join(self.tmp.name, "o.safetensors"))
        self.check(proc, b"REFUSED")
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, "o.safetensors")))


if __name__ == "__main__":
    unittest.main()
