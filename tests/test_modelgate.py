"""Tests. The 'malicious' samples are hand-assembled opcode bytes with a harmless payload
(an echo). They are only scanned, or fed to the restricted loader, which blocks them at the
import step. Nothing here ever executes them."""
import contextlib
import io
import json
import os
import pickle
import random
import subprocess
import sys
import tempfile
import unittest
import warnings
import zipfile
from collections import OrderedDict

from modelgate import scan_bytes, safe_loads, parse_allow
from modelgate.__main__ import clean, main
from modelgate.policy import classify, normalise
from modelgate.scanner import scan_file

GLOBAL_REDUCE = b"\x80\x02cposix\nsystem\nX\x04\x00\x00\x00echo\x85R."
STACK_GLOBAL = b"\x80\x04\x8c\x05posix\x94\x8c\x06system\x94\x93\x8c\x04echo\x94\x85R."
MEMO_RECALL = b"\x80\x04\x8c\x05posix\x94\x8c\x06system\x9400h\x00h\x01\x93."
DUP_RECALL = b"\x80\x04\x8c\x05posix\x942\x8c\x06system\x94\x93."          # DUP-free variant below
DUP_MODULE = b"\x80\x04\x8c\x06system\x942\x930."                          # DUP: module==name=="system"
BUILTIN_EVAL = b"\x80\x02cbuiltins\neval\nX\x01\x00\x00\x001\x85R."
PY2_BUILTIN = b"\x80\x02c__builtin__\neval\nX\x01\x00\x00\x001\x85R."
PY2_COMMANDS = b"ccommands\ngetoutput\n(S'echo'\ntR."                      # protocol 0 -> subprocess
GETATTR = b"\x80\x02cbuiltins\ngetattr\nX\x01\x00\x00\x001\x85R."
EXT_REF = b"\x80\x02\x82\x01."
DYNAMIC = b"\x80\x04N\x8c\x04name\x93."
TRUNCATED = b"\x80\x04\x8c\x02os"
def su(text):
    """SHORT_BINUNICODE + MEMOIZE, with the length computed (never hand-counted)."""
    raw = text.encode()
    return b"\x8c" + bytes([len(raw)]) + raw + b"\x94"


DOTTED = b"\x80\x04" + su("collections") + su("OrderedDict.__init__.__globals__") + b"\x93."
# Parser differential found by the fuzzer: CPython's C unpickler reads the text integer b"3\x00" as 3
# but pickletools rejects it, so the scanner cannot walk past it while the real loader can.
INT_NUL_GLOBAL = b"I3\x00\ncposix\nsystem\n(S'echo'\ntR."
INT_NUL_STACK = b"\x80\x04I3\x00\n" + su("posix") + su("system") + b"\x93" + su("echo") + b"\x85R."
INST = b"(S'echo'\niposix\nsystem\n."
OBJ = b"(cposix\nsystem\nS'echo'\no."
SPACE_MODULE = b"\x80\x02cfoo bar\nbaz\n)R."
ESCAPED = b"\x80\x02cpos\\x69x\nsystem\n)R."                                # literal backslash text


class ScannerTests(unittest.TestCase):
    def kinds(self, data):
        return [(f.severity, f.kind) for f in scan_bytes(data).findings]

    def test_benign_plain_data_is_clean_on_all_protocols(self):
        for obj in ({"a": [1, 2.5, "x", None, True]}, (1, 2, 3), {1, 2}, b"bytes",
                    frozenset({1}), bytearray(b"x"), 3 + 4j, slice(1, 2), range(3)):
            for proto in range(0, 6):
                r = scan_bytes(pickle.dumps(obj, protocol=proto))
                self.assertEqual(r.verdict, "no-issues-found", (obj, proto, r.findings))

    def test_ordereddict_allowed(self):
        self.assertEqual(scan_bytes(pickle.dumps(OrderedDict(a=1))).verdict, "no-issues-found")

    def test_global_reduce_is_unsafe_and_called(self):
        r = scan_bytes(GLOBAL_REDUCE)
        self.assertEqual(r.verdict, "unsafe")
        self.assertIn("posix.system", r.findings[0].detail)
        self.assertTrue(r.findings[0].called)

    def test_stack_global_resolved(self):
        r = scan_bytes(STACK_GLOBAL)
        self.assertEqual(r.verdict, "unsafe")
        self.assertIn("posix.system", r.findings[0].detail)

    def test_memoised_strings_resolved(self):
        self.assertIn("posix.system", scan_bytes(MEMO_RECALL).findings[0].detail)

    def test_dup_is_tracked(self):
        r = scan_bytes(DUP_MODULE)               # module and name both 'system' via DUP
        self.assertIn("system.system", r.findings[0].detail)

    def test_builtins_eval_and_py2_alias(self):
        self.assertEqual(scan_bytes(BUILTIN_EVAL).verdict, "unsafe")
        r = scan_bytes(PY2_BUILTIN)
        self.assertEqual(r.verdict, "unsafe")
        self.assertIn("builtins.eval", r.findings[0].detail)

    def test_py2_name_mapping_only_below_protocol_3(self):
        r = scan_bytes(PY2_COMMANDS)             # protocol 0: commands -> subprocess
        self.assertEqual(r.verdict, "unsafe")
        self.assertIn("subprocess.getoutput", r.findings[0].detail)
        # protocol 4 does not map: 'copy_reg' stays 'copy_reg' and is merely not allowed
        p4 = b"\x80\x04" + su("copy_reg") + su("_reconstructor") + b"\x93."
        self.assertIn("copy_reg._reconstructor", scan_bytes(p4).findings[0].detail)
        p2 = b"\x80\x02ccopy_reg\n_reconstructor\n."
        self.assertIn("copyreg._reconstructor", scan_bytes(p2).findings[0].detail)

    def test_indirection_is_suspicious(self):
        self.assertEqual(scan_bytes(GETATTR).verdict, "suspicious")

    def test_dotted_attribute_path_to_dunder_is_dangerous(self):
        r = scan_bytes(DOTTED)
        self.assertEqual(r.verdict, "unsafe")

    def test_extension_reference_is_suspicious(self):
        self.assertIn(("suspicious", "extension-ref"), self.kinds(EXT_REF))

    def test_unresolvable_stack_global_is_suspicious(self):
        self.assertIn(("suspicious", "dynamic-import"), self.kinds(DYNAMIC))

    def test_truncated_stream_is_suspicious_not_clean(self):
        r = scan_bytes(b"\x80\x04\x8c\x03abc")                  # truncated, nothing risky in it
        self.assertEqual(r.verdict, "suspicious")
        self.assertIn("parse-error", [f.kind for f in r.findings])

    def test_truncated_stream_that_names_a_risky_module_is_unsafe(self):
        # Design decision: a real model parses cleanly, so an unparseable stream that carries
        # 'os' as a pickle string is treated as unsafe rather than shrugged off.
        r = scan_bytes(TRUNCATED)
        self.assertEqual(r.verdict, "unsafe")
        kinds = [f.kind for f in r.findings]
        self.assertIn("parse-error", kinds)
        self.assertIn("risky-token-in-unparsed-data", kinds)

    def test_parser_differential_cannot_hide_an_import(self):
        for data in (INT_NUL_GLOBAL, INT_NUL_STACK):
            r = scan_bytes(data)
            kinds = [f.kind for f in r.findings]
            self.assertEqual(r.verdict, "unsafe", (data, r.findings))
            self.assertIn("parse-error", kinds)            # still reported as unparseable
            self.assertTrue({"import-in-unparsed-data", "risky-token-in-unparsed-data"} & set(kinds))

    def test_unparseable_noise_without_risky_content_stays_merely_suspicious(self):
        r = scan_bytes(b"\x00\x01\x02 just some binary noise \xff\xfe")
        self.assertEqual(r.verdict, "suspicious")

    def test_inst_and_obj_opcodes(self):
        for data in (INST, OBJ):
            r = scan_bytes(data)
            self.assertEqual(r.verdict, "unsafe", data)
            self.assertTrue(r.findings[0].called, data)

    def test_module_name_containing_a_space_is_not_split(self):
        r = scan_bytes(SPACE_MODULE)
        self.assertIn("foo bar.baz", r.findings[0].detail)

    def test_backslash_text_is_not_unescaped(self):
        # pickletools would turn \x69 into 'i' and show 'posix'; the real unpickler keeps the
        # literal backslashes and would fail. We must report what is really in the bytes.
        r = scan_bytes(ESCAPED)
        self.assertNotIn("posix.system", r.findings[0].detail)
        self.assertEqual(r.verdict, "suspicious")

    def test_second_pickle_in_stream_is_scanned(self):
        self.assertEqual(scan_bytes(pickle.dumps({"ok": 1}) + GLOBAL_REDUCE).verdict, "unsafe")

    def test_junk_after_valid_pickle_is_info_only(self):
        r = scan_bytes(pickle.dumps({"ok": 1}) + b"\x00\x01\x02 raw tensor bytes \xff")
        self.assertEqual(r.verdict, "no-issues-found")
        self.assertIn("trailing-data", [f.kind for f in r.findings])

    def test_empty_input_has_no_pickle(self):
        self.assertEqual(scan_bytes(b"").pickles, 0)

    def test_sha256_recorded(self):
        self.assertEqual(len(scan_bytes(b"x").sha256), 64)

    def test_custom_allow_list(self):
        allow = parse_allow(["foo bar:baz"])
        self.assertEqual(scan_bytes(SPACE_MODULE, allow=allow).verdict, "no-issues-found")
        with self.assertRaises(ValueError):
            parse_allow(["no-colon"])


class PolicyTests(unittest.TestCase):
    def test_classify(self):
        self.assertEqual(classify("os", "system")[0], "dangerous")
        self.assertEqual(classify("torch.hub", "load")[0], "dangerous")
        self.assertEqual(classify("torch", "load")[0], "dangerous")
        self.assertEqual(classify("collections", "OrderedDict")[0], "ok")
        self.assertEqual(classify("mystery", "thing")[0], "suspicious")
        self.assertEqual(classify("collections", "OrderedDict.sys")[0], "dangerous")

    def test_normalise(self):
        self.assertEqual(normalise("__builtin__", "eval"), ("builtins", "eval"))
        self.assertEqual(normalise("__builtin__", "eval", 4), ("__builtin__", "eval"))
        self.assertEqual(normalise("commands", "getoutput", 0), ("subprocess", "getoutput"))


class FileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def path(self, name):
        return os.path.join(self.tmp.name, name)

    def write_zip(self, name, members):
        p = self.path(name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")          # zipfile warns on duplicate names; we want them
            with zipfile.ZipFile(p, "w") as z:
                for n, data in members:
                    z.writestr(n, data)
        return p

    def test_zip_member_scanned(self):
        p = self.write_zip("m.pt", [("a/data.pkl", GLOBAL_REDUCE), ("a/data/0", b"\x00" * 8)])
        reports = scan_file(p)
        self.assertEqual([r.verdict for r in reports], ["unsafe"])
        self.assertTrue(reports[0].source.endswith("a/data.pkl"))

    def test_duplicate_zip_member_names_both_scanned(self):
        p = self.write_zip("dup.pt", [("a/data.pkl", pickle.dumps({"ok": 1})), ("a/data.pkl", GLOBAL_REDUCE)])
        reports = scan_file(p)
        self.assertEqual(sorted(r.verdict for r in reports), ["no-issues-found", "unsafe"])

    def test_pickle_without_pkl_name_is_noted(self):
        p = self.write_zip("m.pt", [("a/data.pkl", pickle.dumps(1)), ("a/weird", b"\x80\x04.rest")])
        kinds = [f.kind for r in scan_file(p) for f in r.findings]
        self.assertIn("possible-pickle", kinds)

    def test_oversize_member_not_silently_skipped(self):
        p = self.write_zip("big.pt", [("a/data.pkl", pickle.dumps(list(range(500))))])
        r = scan_file(p, max_member=10)[0]
        self.assertEqual(r.verdict, "suspicious")
        self.assertIn("too-large", [f.kind for f in r.findings])

    def test_corrupt_zip_does_not_crash(self):
        p = self.path("bad.pt")
        with open(p, "wb") as fh:
            fh.write(b"PK\x03\x04" + b"\x00" * 40)
        r = scan_file(p)[0]
        self.assertEqual(r.verdict, "suspicious")

    def test_missing_file_does_not_crash(self):
        r = scan_file(self.path("nope.pkl"))[0]
        self.assertEqual(r.verdict, "suspicious")
        self.assertEqual(r.findings[0].kind, "io-error")

    def test_compressed_file_is_flagged_not_clean(self):
        import gzip
        p = self.path("m.pkl.gz")
        with gzip.open(p, "wb") as fh:
            fh.write(GLOBAL_REDUCE)
        r = scan_file(p)[0]
        self.assertEqual(r.verdict, "suspicious")
        self.assertEqual(r.findings[0].kind, "compressed-container")

    def test_raw_file_streams_and_matches_bytes(self):
        p = self.path("raw.pkl")
        with open(p, "wb") as fh:
            fh.write(pickle.dumps({"a": list(range(1000))}) + GLOBAL_REDUCE)
        self.assertEqual(scan_file(p)[0].verdict, "unsafe")

    def test_npy_numeric_has_no_pickle_and_object_is_scanned(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")
        p = self.path("a.npy")
        np.save(p, np.arange(5))
        self.assertEqual(scan_file(p)[0].verdict, "no-issues-found")
        # object array whose pickle part is replaced by a malicious one
        buf = io.BytesIO()
        np.save(buf, np.array([1, "x"], dtype=object), allow_pickle=True)
        raw = buf.getvalue()
        header_end = raw.index(b"\n") + 1
        evil = self.path("evil.npy")
        with open(evil, "wb") as fh:
            fh.write(raw[:header_end] + GLOBAL_REDUCE)
        self.assertEqual(scan_file(evil)[0].verdict, "unsafe")
        # a legitimate object array of plain python values is clean
        okp = self.path("ok.npy")
        np.save(okp, np.array([1, "x"], dtype=object), allow_pickle=True)
        self.assertEqual(scan_file(okp)[0].verdict, "no-issues-found")

    def test_numpy_array_pickle_is_clean_under_default_policy(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")
        for proto in range(2, 6):
            r = scan_bytes(pickle.dumps(np.arange(6.0).reshape(2, 3), protocol=proto))
            self.assertEqual(r.verdict, "no-issues-found", (proto, r.findings))


class SafeLoadTests(unittest.TestCase):
    def test_plain_data_round_trips(self):
        obj = {"a": [1, 2, 3], "b": OrderedDict(x=1.5), "c": {1, 2}, "d": (b"x", 2 + 1j)}
        self.assertEqual(safe_loads(pickle.dumps(obj)), obj)

    def test_blocks_every_malicious_sample(self):
        for sample in (GLOBAL_REDUCE, STACK_GLOBAL, MEMO_RECALL, DUP_MODULE, BUILTIN_EVAL,
                       PY2_BUILTIN, PY2_COMMANDS, GETATTR, DOTTED, INST, OBJ):
            with self.assertRaises((pickle.UnpicklingError, Exception)):
                safe_loads(sample)

    def test_blocked_error_names_the_global(self):
        with self.assertRaises(pickle.UnpicklingError) as cm:
            safe_loads(GLOBAL_REDUCE)
        self.assertIn("posix.system", str(cm.exception))

    def test_allow_extension_is_honoured(self):
        # collections.Counter is not allowed by default
        data = pickle.dumps(__import__("collections").Counter("aab"))
        with self.assertRaises(pickle.UnpicklingError):
            safe_loads(data)
        self.assertEqual(safe_loads(data, allow=parse_allow(["collections:Counter"]))["a"], 2)

    def test_persistent_ids_blocked(self):
        # BINPERSID: pushes 'x', then asks the loader to resolve it
        with self.assertRaises(pickle.UnpicklingError):
            safe_loads(b"\x80\x02U\x01xQ.")


class RoundTripAndNoFalsePositives(unittest.TestCase):
    """Random builtin-only structures must scan clean AND load identically."""

    def rand_obj(self, rng, depth=0):
        k = rng.randrange(10 if depth < 3 else 6)
        if k == 0: return rng.randint(-10**12, 10**12)
        if k == 1: return rng.random() * 1e6
        if k == 2: return "".join(chr(rng.randint(32, 0x2FF)) for _ in range(rng.randint(0, 12)))
        if k == 3: return bytes(rng.randrange(256) for _ in range(rng.randint(0, 12)))
        if k == 4: return rng.choice([None, True, False])
        if k == 5: return complex(rng.random(), rng.random())
        if k == 6: return [self.rand_obj(rng, depth + 1) for _ in range(rng.randint(0, 4))]
        if k == 7: return tuple(self.rand_obj(rng, depth + 1) for _ in range(rng.randint(0, 4)))
        if k == 8: return {rng.randint(0, 50): self.rand_obj(rng, depth + 1) for _ in range(rng.randint(0, 4))}
        return frozenset(rng.randint(0, 50) for _ in range(rng.randint(0, 4)))

    def test_random_builtin_objects(self):
        rng = random.Random(1234)
        for _ in range(400):
            obj = self.rand_obj(rng)
            for proto in range(0, 6):
                data = pickle.dumps(obj, protocol=proto)
                r = scan_bytes(data)
                self.assertEqual(r.verdict, "no-issues-found", (obj, proto, r.findings))
                self.assertEqual(safe_loads(data), obj)


class HostileInputTests(unittest.TestCase):
    """The scanner must survive attacker-chosen sizes: bounded memory, bounded time, fail closed."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def scan_raw(self, data):
        p = os.path.join(self.tmp.name, "h.pkl")
        with open(p, "wb") as fh:
            fh.write(data)
        return scan_file(p)[0]

    def test_declared_huge_lengths_fail_closed_without_allocating(self):
        import struct
        import tracemalloc
        cases = [
            b"\x80\x04\x8d" + struct.pack("<Q", 2 ** 62) + b"x",        # BINUNICODE8
            b"\x80\x04\x8d" + struct.pack("<Q", 3 * 2 ** 30) + b"x",
            b"\x80\x04\x8e" + struct.pack("<Q", 3 * 2 ** 30) + b"x",    # BINBYTES8
            b"\x80\x03X" + struct.pack("<I", 2 ** 32 - 1) + b"x",       # BINUNICODE
        ]
        for data in cases:
            tracemalloc.start()
            r = self.scan_raw(data)
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            self.assertLess(peak, 20_000_000, data[:12])
            self.assertEqual(r.verdict, "suspicious")
            self.assertEqual([f.kind for f in r.findings], ["parse-error"])

    def test_huge_line_without_newline_is_one_parse_error_and_fast(self):
        import time
        t = time.time()
        r = self.scan_raw(b"c" + b"a" * (2 << 20))
        self.assertLess(time.time() - t, 10)
        self.assertEqual([f.kind for f in r.findings], ["parse-error"])

    def test_memo_bomb_costs_the_scanner_nothing(self):
        # LONG_BINPUT with index ~1.4e9: CPython's loader tries to allocate a giant memo table
        # (the differential fuzzer saw a 167 s stall). The scanner keeps a sparse dict.
        import time
        import struct
        t = time.time()
        r = self.scan_raw(b"\x80\x04N" + b"r" + struct.pack("<I", 0x52617265) + b".")
        self.assertLess(time.time() - t, 2)
        # Cheap for the scanner, but loading it would stall CPython, so it is flagged (v0.3.0).
        self.assertEqual(r.verdict, "suspicious")
        self.assertIn("memo-bomb", [f.kind for f in r.findings])

    def test_deep_nesting_does_not_recurse(self):
        r = self.scan_raw(b"\x80\x02" + b"]" * 20000 + b".")
        self.assertEqual(r.verdict, "no-issues-found")

    def test_garbage_is_suspicious_not_clean(self):
        random.seed(5)
        for _ in range(50):
            r = self.scan_raw(bytes(random.randrange(256) for _ in range(random.randint(1, 200))))
            self.assertIn(r.verdict, ("suspicious", "unsafe", "no-issues-found"))   # never crashes
        self.assertEqual(self.scan_raw(b"not a pickle at all").verdict, "suspicious")


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.good = os.path.join(self.tmp.name, "good.pkl")
        self.bad = os.path.join(self.tmp.name, "bad.pkl")
        with open(self.good, "wb") as fh:
            fh.write(pickle.dumps({"a": 1}))
        with open(self.bad, "wb") as fh:
            fh.write(GLOBAL_REDUCE)

    def run_cli(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            try:
                code = main(list(args))
            except SystemExit as e:
                code = e.code
        return code, out.getvalue()

    def test_exit_codes(self):
        self.assertEqual(self.run_cli("scan", self.good)[0], 0)
        self.assertEqual(self.run_cli("scan", self.bad)[0], 2)
        self.assertEqual(self.run_cli("scan", os.path.join(self.tmp.name, "nonexistent.pkl"))[0], 1)
        self.assertEqual(self.run_cli("scan", self.tmp.name + os.sep + "nothing_here")[0], 1)

    def test_fail_on_unsafe_ignores_merely_suspicious(self):
        sus = os.path.join(self.tmp.name, "sus.pkl")
        with open(sus, "wb") as fh:
            fh.write(GETATTR)
        self.assertEqual(self.run_cli("scan", sus)[0], 1)
        self.assertEqual(self.run_cli("scan", sus, "--fail-on", "unsafe")[0], 0)

    def test_directory_scan_and_json(self):
        code, out = self.run_cli("scan", self.tmp.name, "--json")
        data = json.loads(out)
        self.assertEqual(code, 2)
        self.assertEqual(len(data["reports"]), 2)

    def test_empty_directory_is_an_error_not_success(self):
        empty = tempfile.mkdtemp(dir=self.tmp.name)
        self.assertEqual(self.run_cli("scan", empty)[0], 3)

    def test_allow_flag_and_bad_spec(self):
        p = os.path.join(self.tmp.name, "sb.pkl")
        with open(p, "wb") as fh:
            fh.write(SPACE_MODULE)
        self.assertEqual(self.run_cli("scan", p)[0], 1)
        self.assertEqual(self.run_cli("scan", p, "--allow", "foo bar:baz")[0], 0)
        self.assertEqual(self.run_cli("scan", p, "--allow", "bogus")[0], 3)

    def test_terminal_escape_injection_is_neutralised(self):
        evil = b"\x80\x02c\x1b[2Jfake\nname\n)R."      # ANSI 'clear screen' inside the module name
        p = os.path.join(self.tmp.name, "ansi.pkl")
        with open(p, "wb") as fh:
            fh.write(evil)
        _, out = self.run_cli("scan", p)
        self.assertNotIn("\x1b", out)
        self.assertIn("\\x1b", out)
        self.assertEqual(clean("a\x1b[0m"), "a\\x1b[0m")

    def test_module_entry_point(self):
        proc = subprocess.run([sys.executable, "-m", "modelgate", "scan", self.bad],
                              capture_output=True, text=True,
                              env={**os.environ, "PYTHONPATH": os.path.dirname(os.path.dirname(__file__))})
        self.assertEqual(proc.returncode, 2)
        self.assertIn("UNSAFE", proc.stdout)


if __name__ == "__main__":
    unittest.main()
