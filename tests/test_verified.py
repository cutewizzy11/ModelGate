"""Tests for the pre-load check (modelgate.verified and `modelgate load`).

The 'evil' bytes only ever name posix.system with an `echo` argument and are never unpickled by
these tests: the point is that load_verified refuses them before anything is loaded.
"""
import contextlib
import hashlib
import io
import json
import os
import pickle
import struct
import tempfile
import unittest
from decimal import Decimal
from unittest import mock

from modelgate import LoadRefused, load_verified, parse_allow, verify_bytes
from modelgate import verified as verified_mod
from modelgate.__main__ import main

EVIL = b"\x80\x02cposix\nsystem\nX\x04\x00\x00\x00echo\x85R."
MEMO_BOMB = b"\x80\x04N" + b"r" + struct.pack("<I", 0x52617265) + b"."
GOOD = {"weights": [0.1, 0.2, 0.3], "name": "demo", "layers": (1, 2, 3)}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def write(self, name, data):
        p = os.path.join(self.tmp.name, name)
        with open(p, "wb") as fh:
            fh.write(data)
        return p

    def cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = main(list(argv))
            except SystemExit as e:
                code = e.code
        return code, out.getvalue(), err.getvalue()


class LoadVerifiedTests(Base):
    def test_clean_file_loads_and_matches(self):
        p = self.write("ok.pkl", pickle.dumps(GOOD, protocol=4))
        obj, rep = load_verified(p)
        self.assertEqual(obj, GOOD)
        self.assertEqual(rep.verdict, "no-issues-found")

    def test_evil_file_is_refused_and_the_loader_is_never_called(self):
        p = self.write("evil.pkl", EVIL)
        with mock.patch.object(verified_mod, "safe_loads", side_effect=AssertionError("loader was called")):
            with self.assertRaises(LoadRefused) as cm:
                load_verified(p)
        self.assertEqual(cm.exception.code, 2)
        self.assertEqual(cm.exception.report.verdict, "unsafe")

    def test_suspicious_is_refused_unless_explicitly_allowed(self):
        p = self.write("dec.pkl", pickle.dumps(Decimal("1.5")))
        with self.assertRaises(LoadRefused) as cm:
            load_verified(p)
        self.assertEqual(cm.exception.code, 1)
        # Extending the allow list for BOTH scan and load makes it clean and loadable.
        obj, rep = load_verified(p, allow=parse_allow(["decimal:Decimal"]))
        self.assertEqual(obj, Decimal("1.5"))
        self.assertEqual(rep.verdict, "no-issues-found")

    def test_allow_suspicious_still_cannot_build_a_blocked_global(self):
        # The scanner said only "suspicious", but the allow-list loader still refuses the class.
        p = self.write("dec.pkl", pickle.dumps(Decimal("1.5")))
        with self.assertRaises(LoadRefused) as cm:
            load_verified(p, allow_suspicious=True)
        self.assertIn("blocked global", str(cm.exception))

    def test_defence_in_depth_when_the_scan_is_fooled(self):
        # Pretend the scanner missed everything. The allow-list loader must still stop it.
        p = self.write("evil.pkl", EVIL)
        with mock.patch.object(verified_mod, "verify_bytes", return_value=mock.Mock(verdict="no-issues-found")):
            with self.assertRaises(LoadRefused) as cm:
                load_verified(p)
        self.assertIn("blocked global", str(cm.exception))

    def test_file_swapped_after_scan_cannot_change_what_is_loaded(self):
        p = self.write("swap.pkl", pickle.dumps(GOOD, protocol=4))
        real_scan = verified_mod.scan_bytes

        def scan_then_swap(data, **kw):
            report = real_scan(data, **kw)
            with open(p, "wb") as fh:          # attacker replaces the file right after the scan
                fh.write(EVIL)
            return report

        with mock.patch.object(verified_mod, "scan_bytes", scan_then_swap):
            obj, _ = load_verified(p)
        self.assertEqual(obj, GOOD)            # we loaded the bytes we scanned, not the new file

    def test_size_limit_and_empty_and_missing(self):
        big = self.write("big.pkl", pickle.dumps(list(range(1000))))
        with self.assertRaises(LoadRefused):
            load_verified(big, max_bytes=100)
        with self.assertRaises(LoadRefused):
            load_verified(self.write("empty.pkl", b""))
        with self.assertRaises(LoadRefused):
            load_verified(os.path.join(self.tmp.name, "nope.pkl"))

    def test_sha256_pinning(self):
        data = pickle.dumps(GOOD)
        p = self.write("pin.pkl", data)
        good = hashlib.sha256(data).hexdigest()
        obj, _ = load_verified(p, expect_sha256=good.upper())
        self.assertEqual(obj, GOOD)
        with self.assertRaises(LoadRefused) as cm:
            load_verified(p, expect_sha256="0" * 64)
        self.assertIn("sha256 mismatch", str(cm.exception))

    def test_containers_are_refused_with_advice(self):
        for name, data, hint in (("m.pt", b"PK\x03\x04rest", "weights_only"),
                                 ("a.npy", b"\x93NUMPY\x01\x00", "allow_pickle=False"),
                                 ("m.gz", b"\x1f\x8b\x08rest", "Decompress")):
            with self.assertRaises(LoadRefused) as cm:
                load_verified(self.write(name, data))
            self.assertIn(hint, str(cm.exception))

    def test_memo_bomb_is_flagged_and_refused_without_loading(self):
        p = self.write("bomb.pkl", MEMO_BOMB)
        with mock.patch.object(verified_mod, "safe_loads", side_effect=AssertionError("loader was called")):
            with self.assertRaises(LoadRefused) as cm:
                load_verified(p)
        self.assertIn("memo-bomb", [f.kind for f in cm.exception.report.findings])

    def test_verify_bytes_never_loads(self):
        with mock.patch.object(verified_mod, "safe_loads", side_effect=AssertionError("loader was called")):
            self.assertEqual(verify_bytes(pickle.dumps(GOOD)).verdict, "no-issues-found")

    def test_real_numpy_style_protocol_variants_load(self):
        for proto in range(0, 6):
            p = self.write(f"p{proto}.pkl", pickle.dumps(GOOD, protocol=proto))
            self.assertEqual(load_verified(p)[0], GOOD)


class LoadCliTests(Base):
    def test_clean_exits_0(self):
        p = self.write("ok.pkl", pickle.dumps(GOOD))
        code, out, _ = self.cli("load", p)
        self.assertEqual(code, 0)
        self.assertIn("LOADED", out)
        self.assertIn("dict with 3 keys", out)

    def test_evil_exits_2_and_lists_findings(self):
        code, out, _ = self.cli("load", self.write("evil.pkl", EVIL))
        self.assertEqual(code, 2)
        self.assertIn("REFUSED", out)
        self.assertIn("posix.system", out)

    def test_suspicious_exits_1(self):
        code, out, _ = self.cli("load", self.write("dec.pkl", pickle.dumps(Decimal("1"))))
        self.assertEqual(code, 1)
        self.assertIn("REFUSED", out)

    def test_json_output(self):
        code, out, _ = self.cli("load", self.write("evil.pkl", EVIL), "--json")
        data = json.loads(out)
        self.assertEqual(code, 2)
        self.assertFalse(data["loaded"])
        self.assertEqual(data["report"]["verdict"], "unsafe")

    def test_flags(self):
        data = pickle.dumps(GOOD)
        p = self.write("ok.pkl", data)
        self.assertEqual(self.cli("load", p, "--expect-sha256", hashlib.sha256(data).hexdigest())[0], 0)
        self.assertEqual(self.cli("load", p, "--expect-sha256", "ab" * 32)[0], 1)
        self.assertEqual(self.cli("load", p, "--max-size", "0.00001")[0], 1)

    def test_load_takes_exactly_one_file(self):
        p = self.write("ok.pkl", pickle.dumps(GOOD))
        self.assertEqual(self.cli("load", p, p)[0], 3)

    def test_hostile_file_name_cannot_inject_terminal_escapes(self):
        # The file name appears in the output; control characters must be escaped.
        p = self.write("x.pkl", EVIL)
        weird = os.path.join(self.tmp.name, "y\x1b[2Jz.pkl")
        try:
            os.rename(p, weird)
        except OSError:
            self.skipTest("file system does not allow control characters in names")
        _, out, _ = self.cli("load", weird)
        self.assertNotIn("\x1b", out)

    def test_scan_command_still_works(self):
        p = self.write("evil.pkl", EVIL)
        self.assertEqual(self.cli("scan", p)[0], 2)


class ReadCappedMemoryTest(unittest.TestCase):
    def test_small_file_does_not_allocate_the_cap(self):
        """Regression: read(max_bytes + 1) allocated the full cap (GBs) for a tiny or garbage file."""
        import tempfile
        import tracemalloc
        from modelgate.verified import _read_capped
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "tiny.bin")
            with open(path, "wb") as fh:
                fh.write(b"x" * 100)
            tracemalloc.start()
            try:
                data = _read_capped(path, 1 << 33)
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            self.assertEqual(len(data), 100)
            self.assertLess(peak, 5_000_000)


if __name__ == "__main__":
    unittest.main()
