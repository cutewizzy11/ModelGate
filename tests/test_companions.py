"""Folder conversion copies the config and tokenizer files, and nothing else."""
import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock

from modelgate import convert, shards
from modelgate.__main__ import main
from test_legacy import legacy_bytes


class Companions(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.src = os.path.join(self.tmp.name, "snapshots", "abc")
        self.dst = os.path.join(self.tmp.name, "out")
        os.makedirs(self.src)
        self.put("pytorch_model.bin", legacy_bytes())

    def put(self, name, data, folder=None):
        path = os.path.join(folder or self.src, name)
        with open(path, "wb") as fh:
            fh.write(data)
        return path

    def test_copies_known_files_byte_for_byte_and_nothing_else(self):
        files = {"config.json": b'{"a": 1}', "vocab.txt": b"the\ncat\n", "tokenizer.model": b"\x00\x01\x02"}
        for name, data in files.items():
            self.put(name, data)
        for name in ("modeling_custom.py", "training_args.bin", "optimizer.pt", "notes.json"):
            self.put(name, b"x")
        res = convert(self.src, self.dst)
        self.assertEqual(res.copied, sorted(files))
        self.assertFalse(res.needs_custom_code)
        self.assertEqual(sorted(os.listdir(self.dst)),
                         sorted([*files, "model.safetensors", "modelgate-manifest.json"]))
        for name, data in files.items():
            with open(os.path.join(self.dst, name), "rb") as fh:
                self.assertEqual(fh.read(), data, name)
        with open(os.path.join(self.dst, "modelgate-manifest.json"), encoding="utf-8") as fh:
            self.assertEqual([c["file"] for c in json.load(fh)["copied"]], sorted(files))

    def test_bad_or_oversized_files_are_left_out_and_reported(self):
        self.put("config.json", b"{not json")
        self.put("tokenizer.json", b"[" * 100_000)
        self.put("vocab.txt", b"x" * 100)
        with mock.patch.object(shards, "MAX_COMPANION_BYTES", 50):
            res = convert(self.src, self.dst)
        self.assertEqual(res.copied, [])
        self.assertEqual([n["file"] for n in res.not_copied], ["config.json", "tokenizer.json", "vocab.txt"])

    def test_custom_code_is_pointed_out_and_not_copied(self):
        self.put("config.json", b'{"auto_map": {"AutoModel": "modeling_x.X"}}')
        self.put("modeling_x.py", b"print('x')")
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            self.assertEqual(main(["convert", self.src, "-o", self.dst]), 0)
        self.assertIn("trust_remote_code", out.getvalue())
        self.assertIn("copied: config.json", out.getvalue())
        self.assertFalse(os.path.exists(os.path.join(self.dst, "modeling_x.py")))

    def symlink(self, target, name):
        try:
            os.symlink(target, os.path.join(self.src, name))
        except (OSError, NotImplementedError):
            self.skipTest("symlinks are not available here")

    def test_symlinks_are_followed_only_into_the_model(self):
        blobs = os.path.join(self.tmp.name, "blobs")
        os.makedirs(blobs)
        self.symlink(self.put("1111", b'{"ok": 1}', blobs), "config.json")        # Hugging Face cache layout
        self.symlink(self.put("secret.txt", b"private", self.tmp.name), "vocab.txt")
        res = convert(self.src, self.dst)
        self.assertEqual(res.copied, ["config.json"])
        self.assertEqual([n["file"] for n in res.not_copied], ["vocab.txt"])
        self.assertFalse(os.path.exists(os.path.join(self.dst, "vocab.txt")))


if __name__ == "__main__":
    unittest.main()
