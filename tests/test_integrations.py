"""Tests for the GitHub Action, the pre-commit hook, and the scanner changes they rely on."""
import contextlib
import importlib.util
import io
import json
import os
import re
import struct
import tempfile
import unittest
from unittest import mock

from modelgate.scanner import Finding, Report, _explain_safetensors, scan_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVIL = b"\x80\x02cposix\nsystem\nX\x04\x00\x00\x00echo\x85R."
GOOD = b"\x80\x04}\x94(\x8c\x01a\x94K\x01u."

_spec = importlib.util.spec_from_file_location("action_scan", os.path.join(ROOT, "tools", "action_scan.py"))
action_scan = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(action_scan)


def safetensors_bytes(data_len=4):
    header = json.dumps({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    return struct.pack("<Q", len(header)) + header + b"\0" * data_len


LFS = (b"version https://git-lfs.github.com/spec/v1\n"
       b"oid sha256:4d7a214614ab2935c943f9e0ff69d22eadbb8f32b1258daaa5e2ca24d17e2393\nsize 12345\n")


class Workdir(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cwd = os.getcwd()
        os.chdir(self.tmp.name)
        self.addCleanup(os.chdir, self.cwd)

    def write(self, name, data):
        with open(name, "wb") as fh:
            fh.write(data)
        return name


class ScannerFalsePositiveTests(Workdir):
    def verdict(self, name):
        (r,) = scan_file(name)
        return r.verdict, sorted({f.kind for f in r.findings})

    def test_valid_safetensors_is_not_a_parse_error(self):
        self.write("m.bin", safetensors_bytes())
        self.assertEqual(self.verdict("m.bin"), ("no-issues-found", ["safetensors"]))

    def test_broken_safetensors_and_plain_text_still_flagged(self):
        self.write("short.bin", safetensors_bytes(data_len=2))
        self.write("text.bin", b"hello world, this is not a pickle")
        self.assertEqual(self.verdict("short.bin")[0], "suspicious")
        self.assertEqual(self.verdict("text.bin")[0], "suspicious")

    def test_other_findings_survive_the_safetensors_explanation(self):
        self.write("m.bin", safetensors_bytes())
        report = Report(source="m.bin")
        report.findings.append(Finding("dangerous", "import", "posix.system: bad"))
        report.findings.append(Finding("suspicious", "parse-error", "ValueError: boom"))
        _explain_safetensors("m.bin", report)
        kinds = sorted(f.kind for f in report.findings)
        self.assertEqual(kinds, ["import", "safetensors"])
        self.assertEqual(report.verdict, "unsafe")

    def test_pickle_followed_by_safetensors_bytes_is_still_unsafe(self):
        self.write("poly.bin", EVIL + safetensors_bytes())
        self.assertEqual(self.verdict("poly.bin")[0], "unsafe")

    def test_lfs_pointer(self):
        self.write("big.bin", LFS)
        self.assertEqual(self.verdict("big.bin"), ("no-issues-found", ["git-lfs-pointer"]))

    def test_lfs_lookalikes_are_not_trusted(self):
        self.write("a.bin", b"version https://git-lfs.github.com/spec/v1\n" + b"x" * 2000)        # too big
        self.write("b.bin", b"version https://git-lfs.github.com/spec/v1\nnot a pointer\n")        # no oid/size
        self.write("c.bin", EVIL + LFS)                                                           # pickle first
        self.assertEqual(self.verdict("a.bin")[0], "suspicious")
        self.assertEqual(self.verdict("b.bin")[0], "suspicious")
        self.assertEqual(self.verdict("c.bin")[0], "unsafe")


class ActionScriptTests(Workdir):
    def setUp(self):
        super().setUp()
        # the script starts `python -m modelgate` from the scanned folder, so the package path must be absolute
        patcher = mock.patch.dict(os.environ, {"PYTHONPATH": ROOT})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.sidecar = tempfile.TemporaryDirectory()
        self.addCleanup(self.sidecar.cleanup)
        self.runs = 0

    def run_action(self, **inputs):
        self.runs += 1                                    # a fresh output and summary file for every run
        env = {"MG_PATH": ".", "GITHUB_OUTPUT": os.path.join(self.sidecar.name, f"out{self.runs}"),
               "GITHUB_STEP_SUMMARY": os.path.join(self.sidecar.name, f"summary{self.runs}")}
        env.update({f"MG_{k.upper()}": v for k, v in inputs.items()})
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = action_scan.main(env)
        outputs = {}
        if os.path.exists(env["GITHUB_OUTPUT"]):
            with open(env["GITHUB_OUTPUT"], encoding="utf-8") as fh:
                outputs = dict(line.rstrip("\n").split("=", 1) for line in fh if "=" in line)
        summary = ""
        if os.path.exists(env["GITHUB_STEP_SUMMARY"]):
            with open(env["GITHUB_STEP_SUMMARY"], encoding="utf-8") as fh:
                summary = fh.read()
        return code, out.getvalue(), outputs, summary

    def test_clean_folder_passes_and_writes_sarif(self):
        os.mkdir("models")
        self.write("models/ok.pkl", GOOD)
        code, out, outputs, summary = self.run_action(path="models", sarif="results.sarif")
        self.assertEqual(code, 0, out)
        self.assertEqual(outputs["exit-code"], "0")
        self.assertEqual(outputs["sarif-file"], "results.sarif")
        with open("results.sarif", encoding="utf-8") as fh:
            self.assertEqual(json.load(fh)["version"], "2.1.0")
        self.assertIn("### ModelGate: no issues found", summary)

    def test_unsafe_file_fails_and_is_reported(self):
        os.mkdir("models")
        self.write("models/evil.pkl", EVIL)
        code, out, outputs, summary = self.run_action(path="models", sarif="")
        self.assertEqual(code, 2)
        self.assertEqual(outputs["exit-code"], "2")
        self.assertEqual(outputs["sarif-file"], "")
        self.assertIn("::error", out)
        self.assertIn("posix.system", summary)

    def test_fail_on_unsafe_lets_suspicious_through(self):
        self.write("odd.pkl", b"\x80\x04\x95\x13\x00\x00\x00\x00\x00\x00\x00\x8c\x08mystuff1\x8c\x03Net\x93.")
        self.assertEqual(self.run_action(path="odd.pkl", sarif="")[0], 1)
        self.assertEqual(self.run_action(path="odd.pkl", sarif="", fail_on="unsafe")[0], 0)

    def test_empty_folder_is_a_notice_not_a_failure(self):
        os.mkdir("empty")
        code, out, outputs, _ = self.run_action(path="empty", sarif="")
        self.assertEqual(code, 0)
        self.assertEqual(outputs["exit-code"], "3")
        self.assertIn("::notice", out)

    def test_missing_path_fails(self):
        code, *_ = self.run_action(path="does-not-exist.pkl", sarif="")
        self.assertNotEqual(code, 0)

    def test_hostile_or_invalid_inputs_are_refused_before_anything_runs(self):
        cases = [
            {"path": "--help"}, {"path": "ok.pkl --sarif=/tmp/x"}, {"allow": "--policy"},
            {"allow": "no-colon-here"}, {"policy": "-x"}, {"fail_on": "whatever"}, {"all_files": "maybe"},
            {"sarif": "../escape.sarif"}, {"sarif": "/etc/x.sarif"}, {"sarif": "-"},
            {"path": "ok.pkl; echo pwned"},
        ]
        self.write("ok.pkl", GOOD)
        for inputs in cases:
            with self.subTest(inputs):
                inputs.setdefault("sarif", "")
                code, out, outputs, _ = self.run_action(**inputs)
                if "pwned" in inputs.get("path", ""):
                    self.assertNotEqual(code, 0)                  # treated as file names that do not exist
                    self.assertFalse(os.path.exists("pwned"))
                else:
                    self.assertEqual(code, 3)
                    self.assertIn("::error title=ModelGate action", out)
                    self.assertEqual(outputs, {})

    def test_allow_list_is_passed_through(self):
        self.write("odd.pkl", b"\x80\x04\x95\x13\x00\x00\x00\x00\x00\x00\x00\x8c\x08mystuff1\x8c\x03Net\x93.")
        self.assertEqual(self.run_action(path="odd.pkl", sarif="", allow="mystuff1:Net")[0], 0)


class ConfigFileTests(unittest.TestCase):
    def read(self, name):
        with open(os.path.join(ROOT, name), encoding="utf-8") as fh:
            return fh.read()

    def test_hook_definition(self):
        text = self.read(".pre-commit-hooks.yaml")
        self.assertIn("- id: modelgate-scan", text)
        self.assertRegex(text, r"entry: modelgate scan\n")
        self.assertRegex(text, r"language: python\n")
        pattern = re.search(r"files: '([^']+)'", text).group(1)
        regex = re.compile(pattern)
        for yes in ("a.pkl", "dir/m.pt", "x.PTH".lower(), "pytorch_model.bin", "c.ckpt", "w.npy", "w.npz", "m.pickle"):
            self.assertTrue(regex.search(yes), yes)
        for no in ("model.safetensors", "README.md", "pkl", "x.pkl.txt", "script.py"):
            self.assertFalse(regex.search(no), no)

    def test_hook_entry_is_an_installed_console_script(self):
        with open(os.path.join(ROOT, "pyproject.toml"), encoding="utf-8") as fh:
            self.assertRegex(fh.read(), r'(?m)^modelgate\s*=\s*"modelgate\.__main__:main"')

    def test_action_is_pinned_and_injection_safe(self):
        text = self.read("action.yml")
        uses = re.findall(r"uses:\s*(\S+)", text)
        self.assertTrue(uses)
        for u in uses:
            self.assertRegex(u, r"@[0-9a-f]{40}$", f"{u} must be pinned to a commit SHA")
        for line in text.splitlines():
            if line.strip().startswith("run:"):
                self.assertNotIn("${{", line, "inputs must reach scripts through env, not run text")
        self.assertIn("using: composite", text)
        for name in ("path", "fail-on", "sarif-file", "allow", "policy", "all-files"):
            self.assertRegex(text, rf"(?m)^  {name}:")

    def test_action_inputs_all_used_by_the_script(self):
        text = self.read("action.yml")
        script = self.read("tools/action_scan.py")
        for env in re.findall(r"(MG_[A-Z_]+): \$\{\{ inputs", text):
            self.assertIn(env, script)


if __name__ == "__main__":
    unittest.main()
