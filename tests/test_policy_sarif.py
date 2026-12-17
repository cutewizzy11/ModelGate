"""Tests for policy files, presets and SARIF output."""
import contextlib
import io
import json
import os
import pickle
import re
import tempfile
import unittest
import zipfile
from datetime import date, datetime, timedelta
from decimal import Decimal
from fractions import Fraction

from modelgate import LoadRefused, load_verified, scan_bytes
from modelgate.__main__ import main
from modelgate.policy import PRESETS, load_policy, parse_allow
from modelgate.sarif import to_sarif

EVIL = b"\x80\x02cposix\nsystem\nX\x04\x00\x00\x00echo\x85R."


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cwd = os.getcwd()
        self.addCleanup(os.chdir, self.cwd)

    def write(self, name, data):
        p = os.path.join(self.tmp.name, name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb" if isinstance(data, bytes) else "w") as fh:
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


class PresetTests(Base):
    DATA = {"d": Decimal("1.5"), "f": Fraction(1, 3), "when": datetime(2026, 1, 2, 3, 4),
            "day": date(2026, 1, 2), "span": timedelta(days=2)}

    def test_stdlib_data_preset_makes_plain_data_clean(self):
        blob = pickle.dumps(self.DATA, protocol=4)
        self.assertEqual(scan_bytes(blob).verdict, "suspicious")                       # off by default
        self.assertEqual(scan_bytes(blob, allow=parse_allow(presets=["stdlib-data"])).verdict, "no-issues-found")

    def test_preset_classes_really_load(self):
        p = self.write("d.pkl", pickle.dumps(self.DATA, protocol=4))
        obj, _ = load_verified(p, allow=parse_allow(presets=["stdlib-data"]))
        self.assertEqual(obj, self.DATA)

    def test_presets_contain_no_dangerous_names(self):
        # A preset must never smuggle in something the deny list would flag.
        from modelgate.policy import classify
        for name, table in PRESETS.items():
            for module, names in table.items():
                for n in names:
                    self.assertEqual(classify(module, n, parse_allow(presets=[name]))[0], "ok", (name, module, n))

    def test_unknown_preset(self):
        with self.assertRaises(ValueError):
            parse_allow(presets=["nope"])

    def test_allow_never_overrides_the_deny_list(self):
        allow = parse_allow(["posix:system", "os:*", "builtins:eval"])
        self.assertEqual(scan_bytes(EVIL, allow=allow).verdict, "unsafe")
        p = self.write("evil.pkl", EVIL)
        with self.assertRaises(LoadRefused):
            load_verified(p, allow=allow)

    def test_dangerous_wildcard_via_cli_is_still_unsafe(self):
        p = self.write("evil.pkl", EVIL)
        self.assertEqual(self.cli("scan", p, "--allow", "posix:*", "--allow", "os:*")[0], 2)


class PolicyFileTests(Base):
    def test_policy_file_combines_presets_and_allow(self):
        pol = self.write("p.json", json.dumps({"presets": ["stdlib-data"], "allow": ["mypkg:Thing"]}))
        table = load_policy(pol, specs=["other:Name"], presets=[])
        self.assertIn("Decimal", table["decimal"])
        self.assertIn("Thing", table["mypkg"])
        self.assertIn("Name", table["other"])
        self.assertNotIn("mypkg", parse_allow())           # the default table is not mutated

    def test_bad_policy_files_are_rejected(self):
        cases = {
            "notjson.json": "{nope",
            "list.json": "[1,2]",
            "typo.json": json.dumps({"alow": ["a:b"]}),
            "badtype.json": json.dumps({"allow": "a:b"}),
            "badspec.json": json.dumps({"allow": ["nocolon"]}),
            "badpreset.json": json.dumps({"presets": ["nope"]}),
            "nonstr.json": json.dumps({"allow": [1]}),
        }
        for name, text in cases.items():
            with self.assertRaises(ValueError, msg=name):
                load_policy(self.write(name, text))
        with self.assertRaises(ValueError):
            load_policy(os.path.join(self.tmp.name, "missing.json"))
        with self.assertRaises(ValueError):
            load_policy(self.write("big.json", '{"allow": [' + '"a:b",' * 400000 + '"a:b"]}'))

    def test_cli_policy_and_preset(self):
        blob = self.write("d.pkl", pickle.dumps({"d": Decimal("2")}, protocol=4))
        pol = self.write("p.json", json.dumps({"presets": ["stdlib-data"]}))
        self.assertEqual(self.cli("scan", blob)[0], 1)
        self.assertEqual(self.cli("scan", blob, "--policy", pol)[0], 0)
        self.assertEqual(self.cli("scan", blob, "--preset", "stdlib-data")[0], 0)
        self.assertEqual(self.cli("load", blob, "--preset", "stdlib-data")[0], 0)

    def test_cli_bad_policy_is_a_usage_error(self):
        blob = self.write("d.pkl", pickle.dumps(1))
        self.assertEqual(self.cli("scan", blob, "--policy", self.write("bad.json", "{"))[0], 3)
        self.assertEqual(self.cli("scan", blob, "--preset", "nope")[0], 3)


class SarifTests(Base):
    def make_tree(self):
        self.write("models/evil.pkl", EVIL)
        self.write("models/ok.pkl", pickle.dumps({"a": 1}))
        zp = os.path.join(self.tmp.name, "models", "m.pt")
        with zipfile.ZipFile(zp, "w") as z:
            z.writestr("arch/data.pkl", EVIL)
        os.chdir(self.tmp.name)

    def sarif(self, *extra):
        code, out, _ = self.cli("scan", "models", "--sarif", "-", *extra)
        return code, json.loads(out)

    def test_structure_and_levels(self):
        self.make_tree()
        code, doc = self.sarif()
        self.assertEqual(code, 2)                           # exit code is unchanged by --sarif
        self.assertEqual(doc["version"], "2.1.0")
        run = doc["runs"][0]
        self.assertEqual(run["tool"]["driver"]["name"], "ModelGate")
        rule_ids = {r["id"] for r in run["tool"]["driver"]["rules"]}
        self.assertTrue(run["results"])
        for res in run["results"]:
            self.assertIn(res["ruleId"], rule_ids)
            self.assertIn(res["level"], {"error", "warning", "note"})
            loc = res["locations"][0]["physicalLocation"]
            self.assertGreaterEqual(loc["region"]["byteOffset"], 0)
            self.assertGreaterEqual(loc["region"]["startLine"], 1)
            self.assertIn("partialFingerprints", res)
        self.assertIn("error", {r["level"] for r in run["results"]})

    def test_clean_file_has_no_results(self):
        self.write("ok/ok.pkl", pickle.dumps({"a": 1}))
        os.chdir(self.tmp.name)
        code, out, _ = self.cli("scan", "ok", "--sarif", "-")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["runs"][0]["results"], [])

    def test_uris_are_relative_and_leak_no_local_path(self):
        self.make_tree()
        _, doc = self.sarif()
        text = json.dumps(doc)
        uris = {r["locations"][0]["physicalLocation"]["artifactLocation"]["uri"] for r in doc["runs"][0]["results"]}
        self.assertEqual(uris, {"models/evil.pkl", "models/m.pt"})
        self.assertNotIn(self.tmp.name.replace("\\", "/"), text)
        self.assertNotIn("\\\\", "".join(uris))

    def test_archive_member_is_reported(self):
        self.make_tree()
        _, doc = self.sarif()
        member = [r for r in doc["runs"][0]["results"]
                  if r["locations"][0]["physicalLocation"]["artifactLocation"]["uri"] == "models/m.pt"]
        self.assertTrue(member)
        self.assertIn("arch/data.pkl", member[0]["message"]["text"])
        self.assertEqual(member[0]["locations"][0]["logicalLocations"][0]["name"], "arch/data.pkl")

    def test_hostile_names_cannot_inject_markdown_or_control_characters(self):
        zp = self.write("h.pt", b"")
        with zipfile.ZipFile(zp, "w") as z:
            z.writestr("a/\x1b[2J[click](http://evil.example)<img src=x>.pkl",
                       b"\x80\x04\x8c\x0cos`[a](b)<i>\x94\x8c\x01x\x94\x93.")
        os.chdir(self.tmp.name)
        _, out, _ = self.cli("scan", "h.pt", "--sarif", "-")
        doc = json.loads(out)
        for res in doc["runs"][0]["results"]:
            text = res["message"]["text"]
            self.assertNotIn("\x1b", text)
            self.assertIsNone(re.search(r"(?<!\\)[\[\]<>`]", text), text)    # every metacharacter is escaped
            self.assertNotIn("](", text)                                    # so no markdown link can form

    def test_deterministic_and_fingerprints_differ_per_finding(self):
        self.make_tree()
        _, a = self.sarif()
        _, b = self.sarif()
        self.assertEqual(a, b)
        fps = [r["partialFingerprints"]["modelgateFinding/v1"] for r in a["runs"][0]["results"]]
        self.assertEqual(len(fps), len(set(fps)))

    def test_writes_a_file_and_still_prints_the_normal_report(self):
        self.make_tree()
        code, out, _ = self.cli("scan", "models", "--sarif", "out.sarif")
        self.assertEqual(code, 2)
        self.assertIn("UNSAFE", out)
        with open(os.path.join(self.tmp.name, "out.sarif"), encoding="utf-8") as fh:
            self.assertEqual(json.load(fh)["version"], "2.1.0")

    def test_every_finding_kind_the_scanner_can_emit_has_a_rule_description(self):
        import re
        from modelgate import scanner
        from modelgate.sarif import _RULES
        with open(scanner.__file__, encoding="utf-8") as fh:
            src = fh.read()
        kinds = set(re.findall(r'Finding\(\s*"(?:dangerous|suspicious|info)",\s*"([a-z-]+)"', src))
        kinds |= {"import"}
        self.assertTrue(kinds)
        self.assertFalse(kinds - set(_RULES), kinds - set(_RULES))

    def test_to_sarif_accepts_no_reports(self):
        self.assertEqual(to_sarif([], "x")["runs"][0]["results"], [])


if __name__ == "__main__":
    unittest.main()
