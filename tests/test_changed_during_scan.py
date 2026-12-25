"""The sha256 in a report must describe the bytes that were scanned."""
import hashlib
import os
import pickle
import tempfile
import unittest
import zipfile
from unittest import mock

from modelgate import scanner


class ChangedDuringScan(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "m.pkl")

    def write(self, data):
        with open(self.path, "wb") as fh:
            fh.write(data)

    def overwrite(self, data):
        with open(self.path, "r+b") as fh:        # in place: Windows will not truncate a mapped file
            fh.write(data)

    def scan_while(self, func_name, action):
        real = getattr(scanner, func_name)

        def wrapped(*a, **k):
            out = real(*a, **k)
            action()
            return out

        with mock.patch.object(scanner, func_name, wrapped):
            return scanner.scan_file(self.path)

    def assert_flagged(self, reports):
        self.assertIn("changed-during-scan", [f.kind for r in reports for f in r.findings])
        self.assertNotIn("no-issues-found", [reports[0].verdict])

    def test_unchanged_file_is_not_flagged(self):
        data = pickle.dumps([1, 2], protocol=2)
        self.write(data)
        rep, = scanner.scan_file(self.path)
        self.assertEqual(rep.verdict, "no-issues-found")
        self.assertEqual(rep.sha256, hashlib.sha256(data).hexdigest())

    def test_a_pickle_rewritten_mid_scan_is_flagged(self):
        self.write(pickle.dumps([1, 2], protocol=2))
        self.assert_flagged(self.scan_while("_scan_stream", lambda: self.overwrite(pickle.dumps([3, 4], protocol=2))))

    def test_a_zip_rewritten_mid_scan_is_flagged(self):
        def build(value):
            with zipfile.ZipFile(self.path, "w") as z:
                z.writestr("a/data.pkl", pickle.dumps(value, protocol=2))

        build([1])
        self.assert_flagged(self.scan_while("_scan_zip", lambda: build([2, 3, 4])))

    @unittest.skipIf(os.name == "nt", "Windows does not let an open file be replaced")
    def test_a_file_swapped_by_rename_mid_scan_is_flagged(self):
        self.write(pickle.dumps([1, 2], protocol=2))
        other = self.path + ".new"

        def swap():
            with open(other, "wb") as fh:
                fh.write(pickle.dumps([3, 4], protocol=2))
            os.replace(other, self.path)

        self.assert_flagged(self.scan_while("_scan_stream", swap))


if __name__ == "__main__":
    unittest.main()
