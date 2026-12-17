"""Guards the claims made in BENCHMARK.md: the corpus builds, ModelGate flags every malicious
sample, passes the plain benign ones, and never crashes on the malformed ones."""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmark"))
import build_corpus  # noqa: E402

from modelgate import scan_file  # noqa: E402


class BenchmarkCorpus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.manifest = build_corpus.build(cls.tmp.name)

    def verdicts(self, pred):
        out = {}
        for m in self.manifest:
            if pred(m):
                out[m["file"]] = scan_file(os.path.join(self.tmp.name, m["file"]))[0].verdict
        return out

    def test_every_malicious_sample_is_flagged_unsafe(self):
        v = self.verdicts(lambda m: m["label"] == "malicious")
        self.assertGreaterEqual(len(v), 60)
        self.assertEqual({f: x for f, x in v.items() if x != "unsafe"}, {})

    def test_plain_numpy_and_torch_style_benign_files_are_clean(self):
        cats = {"benign-plain", "benign-numpy", "benign-torch-style"}
        v = self.verdicts(lambda m: m["category"] in cats)
        self.assertTrue(v)
        self.assertEqual({f: x for f, x in v.items() if x != "no-issues-found"}, {})

    def test_unlisted_classes_are_flagged_by_default_and_clean_with_the_preset(self):
        from modelgate.policy import parse_allow
        path = os.path.join(self.tmp.name, "unk_datetime_decimal_p4.pkl")
        self.assertEqual(scan_file(path)[0].verdict, "suspicious")
        self.assertEqual(scan_file(path, allow=parse_allow(presets=["stdlib-data"]))[0].verdict, "no-issues-found")

    def test_malformed_inputs_never_raise(self):
        v = self.verdicts(lambda m: m["category"] == "robustness")
        self.assertEqual(len(v), 7)
        self.assertTrue(all(x in ("unsafe", "suspicious", "no-issues-found") for x in v.values()))


if __name__ == "__main__":
    unittest.main()
