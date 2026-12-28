"""Tests for `modelgate imports`: what a file needs, and a draft allow list that approves nothing."""
import contextlib
import io
import json
import os
import pickle
import tempfile
import unittest
from decimal import Decimal
from fractions import Fraction

from modelgate.__main__ import main
from modelgate.policy import load_policy


def stack_global(module, name):
    """A pickle that only imports module.name (protocol 4). Never loaded by these tests."""
    m, n = module.encode(), name.encode()
    return b"\x80\x04\x8c" + bytes([len(m)]) + m + b"\x8c" + bytes([len(n)]) + n + b"\x93."


EVIL = b"\x80\x02cposix\nsystem\nX\x04\x00\x00\x00echo\x85R."


class ImportsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def make(self, data, name="m.pkl"):
        path = os.path.join(self.tmp.name, name)
        with open(path, "wb") as fh:
            fh.write(data)
        return path

    def cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def entries(self, *argv):
        code, out, err = self.cli("imports", *argv, "--json")
        return code, {f"{e['module']}:{e['name']}": e["status"] for e in json.loads(out)["imports"]}

    def test_each_import_is_marked_allowed_or_review(self):
        path = self.make(pickle.dumps([Decimal("1.5"), {1, 2}], protocol=2))
        code, found = self.entries(path)
        self.assertEqual(found, {"decimal:Decimal": "review", "builtins:set": "allowed"})
        self.assertEqual(code, 1)

    def test_nothing_to_review_exits_0(self):
        code, out, _ = self.cli("imports", self.make(pickle.dumps([1, "a"], protocol=4)))
        self.assertEqual(code, 0)
        self.assertIn("imports nothing", out)

    def test_an_allow_option_is_taken_into_account(self):
        path = self.make(pickle.dumps(Decimal("1.5"), protocol=4))
        code, found = self.entries(path, "--allow", "decimal:Decimal")
        self.assertEqual((code, found), (0, {"decimal:Decimal": "allowed"}))

    def test_dangerous_and_indirection_imports_are_never_offered(self):
        for module, name in (("os", "system"), ("builtins", "eval"), ("builtins", "getattr"),
                             ("mypkg", "Net.__init__"), ("mypkg", "*"), ("my pkg", "Net"), ("a:b", "c"),
                             ("\u043es", "path")):                 # Cyrillic look-alike of "os"
            with self.subTest(f"{module}:{name}"):
                out = os.path.join(self.tmp.name, "draft.json")
                code, found = self.entries(self.make(stack_global(module, name)), "-o", out, "--force")
                self.assertEqual(list(found.values()), ["never"])
                self.assertNotEqual(code, 0)
                if os.path.exists(out):
                    with open(out) as fh:
                        self.assertEqual(json.load(fh)["review"], [])

    def test_the_draft_approves_nothing_until_a_person_edits_it(self):
        path = self.make(pickle.dumps([Decimal("1.5"), Fraction(1, 3)], protocol=4))
        out = os.path.join(self.tmp.name, "draft.json")
        self.assertEqual(self.cli("imports", path, "-o", out)[0], 1)
        with open(out) as fh:
            draft = json.load(fh)
        self.assertEqual(draft, {"allow": [], "review": ["decimal:Decimal", "fractions:Fraction"]})
        with self.assertRaisesRegex(ValueError, "review"):
            load_policy(out)
        self.assertEqual(self.cli("load", path, "--policy", out)[0], 3)
        with open(out, "w") as fh:                              # the person's decision
            json.dump({"allow": draft["review"]}, fh)
        self.assertEqual(self.cli("load", path, "--policy", out)[0], 0)

    def test_an_unsafe_file_gets_no_draft(self):
        out = os.path.join(self.tmp.name, "draft.json")
        code, _, err = self.cli("imports", self.make(EVIL), "-o", out)
        self.assertEqual(code, 2)
        self.assertFalse(os.path.exists(out))
        self.assertIn("no draft", err)

    def test_an_existing_file_is_not_overwritten_without_force(self):
        path = self.make(pickle.dumps(Decimal("1.5"), protocol=4))
        out = self.make(b"keep me", "draft.json")
        self.assertEqual(self.cli("imports", path, "-o", out)[0], 3)
        with open(out, "rb") as fh:
            self.assertEqual(fh.read(), b"keep me")
        self.assertEqual(self.cli("imports", path, "-o", path, "--force")[0], 3)      # never over an input
        self.assertEqual(self.cli("imports", path, "-o", out, "--force")[0], 1)

    def test_other_findings_are_shown_because_the_list_may_be_incomplete(self):
        data = pickle.dumps(Decimal("1.5"), protocol=4)[:-1]           # truncated: no STOP
        code, out, _ = self.cli("imports", self.make(data))
        self.assertEqual(code, 1)
        self.assertIn("parse-error", out)
        self.assertIn("may be incomplete", out)

    def test_hub_names_are_refused_with_advice(self):
        code, _, err = self.cli("imports", "hf:org/model")
        self.assertEqual(code, 3)
        self.assertIn("local files", err)

    def test_json_scan_output_is_unchanged(self):
        _, out, _ = self.cli("scan", self.make(pickle.dumps(Decimal("1.5"), protocol=4)), "--json")
        report = json.loads(out)["reports"][0]
        self.assertEqual(set(report), {"source", "sha256", "verdict", "pickles", "opcodes", "findings"})


if __name__ == "__main__":
    unittest.main()
