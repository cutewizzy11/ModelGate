"""Smoke run of the differential fuzzer (the long run is tools/diff_fuzz.py)."""
import os
import random
import sys
import unittest
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "tools"))
import diff_fuzz  # noqa: E402


class ParserDifferentialRegression(unittest.TestCase):
    """The case the fuzzer found: the real loader gets past bytes that pickletools cannot parse."""

    def test_real_unpickler_reaches_the_import_and_scanner_flags_it_unsafe(self):
        from modelgate import scan_bytes
        for data in (b"I3\x00\ncposix\nsystem\n(S'echo'\ntR.",
                     b"\x80\x04I3\x00\n\x8c\x05posix\x94\x8c\x06system\x94\x93\x8c\x04echo\x94\x85R."):
            seen, loaded = diff_fuzz.real_imports(data)
            self.assertIn(("posix", "system"), seen)        # proves the attack is real, not hypothetical
            self.assertTrue(loaded)
            self.assertEqual(scan_bytes(data).verdict, "unsafe")


class DifferentialFuzzSmoke(unittest.TestCase):
    def test_scanner_sees_every_import_the_real_unpickler_requests(self):
        rng = random.Random(20260101)
        seeds = diff_fuzz.corpus()
        stats, misses = Counter(), []
        for i in range(1500):
            data = diff_fuzz.gen_program(rng) if i % 2 == 0 else diff_fuzz.mutate(rng, rng.choice(seeds))
            diff_fuzz.check(data, stats, misses)
        self.assertGreater(stats["risky_imports_seen"], 100)       # the run actually exercised something
        self.assertEqual(misses, [], misses[:3])


if __name__ == "__main__":
    unittest.main()
