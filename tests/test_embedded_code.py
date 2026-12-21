"""A string constant that is Python source is flagged (ShadowPickle 'overwritten module' files carry one)."""
import pickle
import unittest

from modelgate.scanner import _looks_like_code, scan_bytes

HARMLESS = "import math\nvalue = open('no-such-file.txt').read()\n"


def odict_with(text):
    # collections.OrderedDict(<text>): the shape of the overwritten-module samples, with an inert string.
    return (b"\x80\x02ccollections\nOrderedDict\nq\x00" + b"X" + len(text.encode()).to_bytes(4, "little")
            + text.encode() + b"q\x01\x85q\x02Rq\x03.")


class EmbeddedCode(unittest.TestCase):
    def test_source_passed_to_an_allowed_class_is_flagged(self):
        rep = scan_bytes(odict_with(HARMLESS))
        self.assertEqual(rep.verdict, "suspicious")
        self.assertIn("embedded-code", [f.kind for f in rep.findings])

    def test_detects_imports_and_dangerous_calls_only(self):
        for text in ("import socket", "x = 1\nexec('1+1')", "os.system('echo hi')", "print(open('x'))",
                     "from a import b"):
            self.assertTrue(_looks_like_code(text), text)
        for text in ("hello world", "The model was trained on 3 GPUs (A100) in 2024.", "a = 1\nb = 2",
                     "print('hi')", "bert-base-uncased", "(", "x" * 100_000, "[" * 5000 + "]" * 5000,
                     "layer.weight", "def f(x):\n    return x + 1"):
            self.assertFalse(_looks_like_code(text), text[:40])

    def test_ordinary_pickles_are_unaffected(self):
        data = pickle.dumps({"vocab": ["the", "cat"], "doc": "Trained for 10 epochs.", "cfg": {"lr": 0.1}}, protocol=2)
        self.assertEqual(scan_bytes(data).verdict, "no-issues-found")

    def test_hostile_strings_do_not_crash_the_scanner(self):
        for text in ("(" * 100_000, "\x00import os", "1" * 70_000 + "\nimport os"):
            scan_bytes(odict_with(text))


if __name__ == "__main__":
    unittest.main()
