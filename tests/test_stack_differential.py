"""The scanner's stack simulation must agree with Python's unpickler about what gets imported.

The unpickler here never imports anything: find_class records the request and returns an inert class, so
nothing from the generated pickles can run.
"""
import io
import pickle
import random
import unittest

from modelgate.scanner import scan_bytes

ALLOWED = ("collections", "OrderedDict")


def _s(text):
    return b"\x8c" + bytes([len(text)]) + text.encode()


class _Inert:
    def __init__(self, *a, **k):
        pass


def real_imports(data):
    seen = []

    class Recorder(pickle.Unpickler):
        def find_class(self, module, name):
            seen.append((module, name))
            return _Inert

    try:
        Recorder(io.BytesIO(data)).load()
    except Exception:
        pass
    return seen


HIDE = [b"(t0", b"(l0", b"(d0", b"(\x910", b"(1", b"](e0", b"}(u0", b"\x8f(\x900"]


class MarkOpcodes(unittest.TestCase):
    def test_marked_groups_do_not_hide_the_real_import(self):
        head = b"\x80\x04" + _s("collections") + _s("OrderedDict") + _s("os") + _s("getcwd")
        for noise in HIDE:
            data = head + noise * 2 + b"\x93."
            self.assertEqual(real_imports(data), [("os", "getcwd")], noise)
            rep = scan_bytes(data)
            self.assertNotEqual(rep.verdict, "no-issues-found", noise)
            self.assertIn("os.getcwd", " ".join(f.detail for f in rep.findings), noise)

    def test_random_pickles_never_import_something_the_scanner_calls_clean(self):
        pieces = [_s("collections"), _s("OrderedDict"), _s("os"), _s("getcwd"), b"(", b"t", b"l", b"d", b"1", b"0",
                  b"2", b"]", b"}", b"\x8f", b")", b"e", b"u", b"\x90", b"\x91", b"a", b"s", b"\x85", b"\x86",
                  b"\x93", b"\x94", b"h\x00", b"h\x01", b"q\x00", b"q\x01", b"N", b"b", b"R", b"\x81", b"o"]
        rng = random.Random(2024)
        checked = 0
        for _ in range(60_000):
            body = [rng.choice(pieces) for _ in range(rng.randint(3, 14))]
            prefix = [_s("collections"), _s("OrderedDict"), _s("os"), _s("getcwd")]
            data = b"\x80\x04" + b"".join(prefix + body) + b"\x93."
            bad = [i for i in real_imports(data) if i != ALLOWED]
            if bad:
                checked += 1
                self.assertNotEqual(scan_bytes(data).verdict, "no-issues-found", (data, bad))
        self.assertGreater(checked, 300)


if __name__ == "__main__":
    unittest.main()
