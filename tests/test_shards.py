"""Tests for folder and sharded-checkpoint conversion (modelgate.shards).

Shards are fake torch checkpoints built with the standard library (see test_convert.make_checkpoint),
so these run without torch. test_convert_real.py checks real torch-saved shards.
"""
import contextlib
import hashlib
import io
import json
import os
import random
import struct
import tempfile
import unittest

from modelgate import ConvertError, convert
from modelgate.__main__ import main
from modelgate.safetensors_io import read_header
try:
    from test_convert import EVIL, make_checkpoint          # unittest discover -s tests
except ImportError:                                           # python -m unittest tests.test_shards
    from tests.test_convert import EVIL, make_checkpoint

A = struct.pack("<6f", 1, 2, 3, 4, 5, 6)
B = struct.pack("<2f", 7, 8)
C = struct.pack("<3q", 9, 10, 11)


def shard(path, tensors, **kw):
    """tensors: {name: (dtype, shape, bytes)}"""
    entries, storages = {}, {}
    for i, (name, (dtype, shape, data)) in enumerate(tensors.items()):
        entries[name] = dict(dtype=dtype, key=str(i), shape=shape)
        storages[str(i)] = (dtype, data)
    make_checkpoint(path, entries, storages, **kw)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.src = os.path.join(self.tmp.name, "model")
        os.mkdir(self.src)

    def p(self, *parts):
        return os.path.join(self.tmp.name, *parts)

    def sp(self, name):
        return os.path.join(self.src, name)

    def write_index(self, weight_map, **extra):
        with open(self.sp("pytorch_model.bin.index.json"), "w", encoding="utf-8") as fh:
            json.dump({"metadata": {"total_size": 0}, "weight_map": weight_map, **extra}, fh)

    def make_sharded(self):
        shard(self.sp("pytorch_model-00001-of-00002.bin"), {"a": ("F32", (2, 3), A), "b": ("F32", (2,), B)})
        shard(self.sp("pytorch_model-00002-of-00002.bin"), {"c": ("I64", (3,), C)})
        self.write_index({"a": "pytorch_model-00001-of-00002.bin", "b": "pytorch_model-00001-of-00002.bin",
                          "c": "pytorch_model-00002-of-00002.bin"})

    def refuse(self, dst="out", message=None, **kw):
        with self.assertRaises(ConvertError) as cm:
            convert(self.src, self.p(dst), **kw)
        if message:
            self.assertIn(message, str(cm.exception))
        self.assertFalse(os.path.exists(self.p(dst)), "a refused conversion must not create the output")
        self.assertEqual([n for n in os.listdir(self.tmp.name) if n.startswith(".modelgate-")], [],
                         "no temporary folder may be left behind")
        return cm.exception

    def cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = main(list(argv))
            except SystemExit as e:
                code = e.code
        return code, out.getvalue(), err.getvalue()


class ShardedLayoutTests(Base):
    def test_sharded_round_trip(self):
        self.make_sharded()
        res = convert(self.src, self.p("out"))
        self.assertEqual(res.source_format, "pytorch-sharded")
        self.assertEqual(res.tensors, 3)
        self.assertEqual(sorted(os.listdir(self.p("out"))),
                         ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
                          "model.safetensors.index.json", "modelgate-manifest.json"])
        with open(self.p("out", "model.safetensors.index.json"), encoding="utf-8") as fh:
            index = json.load(fh)
        self.assertEqual(index["weight_map"], {"a": "model-00001-of-00002.safetensors",
                                               "b": "model-00001-of-00002.safetensors",
                                               "c": "model-00002-of-00002.safetensors"})
        self.assertEqual(index["metadata"]["total_size"], len(A) + len(B) + len(C))
        h1, start, _ = read_header(self.p("out", "model-00001-of-00002.safetensors"))
        self.assertEqual(sorted(k for k in h1 if k != "__metadata__"), ["a", "b"])
        with open(self.p("out", "model-00002-of-00002.safetensors"), "rb") as fh:
            h2, start2, _ = read_header(self.p("out", "model-00002-of-00002.safetensors"))
            fh.seek(start2)
            self.assertEqual(fh.read(), C)
        self.assertEqual(os.listdir(self.tmp.name).count("out"), 1)

    def test_manifest_hashes_match_the_files(self):
        self.make_sharded()
        convert(self.src, self.p("out"))
        with open(self.p("out", "modelgate-manifest.json"), encoding="utf-8") as fh:
            manifest = json.load(fh)
        self.assertEqual(manifest["layout"], "sharded")
        self.assertEqual(len(manifest["files"]), 2)
        for f in manifest["files"]:
            with open(self.sp(f["source"]), "rb") as fh:
                self.assertEqual(f["source_sha256"], hashlib.sha256(fh.read()).hexdigest())
            with open(self.p("out", f["output"]), "rb") as fh:
                self.assertEqual(f["output_sha256"], hashlib.sha256(fh.read()).hexdigest())

    def test_single_checkpoint_folder(self):
        shard(self.sp("pytorch_model.bin"), {"a": ("F32", (2, 3), A)})
        res = convert(self.src, self.p("out"))
        self.assertEqual(res.source_format, "pytorch-folder")
        self.assertEqual(sorted(os.listdir(self.p("out"))), ["model.safetensors", "modelgate-manifest.json"])

    def test_unlisted_files_and_other_files_in_the_folder_are_ignored(self):
        self.make_sharded()
        shard(self.sp("pytorch_model-00009-of-00009.bin"), {"zzz": ("F32", (1,), B[:4])})   # not in the index
        with open(self.sp("config.json"), "w") as fh:
            fh.write("{}")
        res = convert(self.src, self.p("out"))
        self.assertEqual(res.tensors, 3)
        self.assertEqual(len([n for n in os.listdir(self.p("out")) if n.endswith(".safetensors")]), 2)

    def test_metadata_reaches_every_shard(self):
        self.make_sharded()
        convert(self.src, self.p("out"), metadata={"owner": "me"})
        for n in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"):
            header, _, _ = read_header(self.p("out", n))
            self.assertEqual(header["__metadata__"]["owner"], "me")

    def test_hf_cache_style_symlinks_are_followed(self):
        blobs = self.p("blobs")
        os.mkdir(blobs)
        shard(os.path.join(blobs, "abc123"), {"a": ("F32", (2, 3), A)})
        self.write_index({"a": "pytorch_model-00001-of-00001.bin"})
        try:
            os.symlink(os.path.join(blobs, "abc123"), self.sp("pytorch_model-00001-of-00001.bin"))
        except (OSError, NotImplementedError):
            self.skipTest("symlinks not available")
        self.assertEqual(convert(self.src, self.p("out")).tensors, 1)


class HostileFolderTests(Base):
    def test_evil_shard_refuses_everything_and_writes_nothing(self):
        self.make_sharded()
        shard(self.sp("pytorch_model-00002-of-00002.bin"), {"c": ("I64", (3,), C)}, data_pkl=EVIL)
        exc = self.refuse()
        self.assertEqual(exc.code, 2)
        self.assertIn("pytorch_model-00002-of-00002.bin", str(exc))
        self.assertEqual(exc.report.verdict, "unsafe")

    def test_index_names_that_try_to_leave_the_folder(self):
        self.make_sharded()
        for bad in ("../outside.bin", "/etc/passwd.bin", "sub/dir.bin", "..\\outside.bin", "C:\\x.bin",
                    ".hidden.bin", "a\x00b.bin", "..", "x.bin\n"):
            with self.subTest(bad=bad):
                self.write_index({"a": bad})
                self.refuse(message="unsafe")

    def test_malformed_indexes(self):
        self.make_sharded()
        cases = {"not json": b"{nope", "list": b"[1,2]", "no weight_map": b'{"metadata": {}}',
                 "empty weight_map": b'{"weight_map": {}}', "weight_map is a list": b'{"weight_map": ["a"]}',
                 "shard is a number": b'{"weight_map": {"a": 3}}', "bad utf8": b'\xff\xfe{}',
                 "wrong extension": b'{"weight_map": {"a": "model.txt"}}',
                 "empty tensor name": b'{"weight_map": {"": "x.bin"}}'}
        for name, raw in cases.items():
            with self.subTest(name):
                with open(self.sp("pytorch_model.bin.index.json"), "wb") as fh:
                    fh.write(raw)
                self.refuse()

    def test_oversized_index(self):
        self.make_sharded()
        with open(self.sp("pytorch_model.bin.index.json"), "wb") as fh:
            fh.write(b'{"weight_map": {"a": "x.bin"}, "pad": "' + b"x" * (33 * 1024 * 1024) + b'"}')
        self.refuse(message="larger than")

    def test_missing_shard_file(self):
        self.make_sharded()
        os.remove(self.sp("pytorch_model-00002-of-00002.bin"))
        self.refuse(message="not a file")

    def test_shard_that_does_not_match_the_index(self):
        self.make_sharded()
        self.write_index({"a": "pytorch_model-00001-of-00002.bin", "b": "pytorch_model-00001-of-00002.bin",
                          "c": "pytorch_model-00002-of-00002.bin", "d": "pytorch_model-00002-of-00002.bin"})
        self.refuse(message="does not match the index")
        self.write_index({"a": "pytorch_model-00001-of-00002.bin", "c": "pytorch_model-00002-of-00002.bin"})
        self.refuse(message="unlisted tensors present")

    def test_same_tensor_in_two_shards(self):
        shard(self.sp("s1.bin"), {"a": ("F32", (2,), B)})
        shard(self.sp("s2.bin"), {"a": ("F32", (2,), B)})
        self.write_index({"a": "s1.bin"})
        # the index names a only once, so s2 is unlisted and ignored; a mismatch is the failure to avoid
        self.assertEqual(convert(self.src, self.p("ok")).tensors, 1)
        self.write_index({"a": "s1.bin", "b": "s2.bin"})
        self.refuse(message="does not match")

    def test_folder_without_a_checkpoint(self):
        self.refuse(message="no pytorch_model.bin.index.json")

    def test_key_option_is_rejected_for_folders(self):
        self.make_sharded()
        self.refuse(key="state_dict", message="does not apply")


class OutputFolderTests(Base):
    def test_existing_output_rules(self):
        self.make_sharded()
        os.mkdir(self.p("empty"))
        convert(self.src, self.p("empty"))                              # an empty folder is fine
        self.assertEqual(len(os.listdir(self.p("empty"))), 4)
        with self.assertRaises(ConvertError) as cm:
            convert(self.src, self.p("empty"))                          # now non-empty
        self.assertIn("not empty", str(cm.exception))
        before = sorted(os.listdir(self.p("empty")))
        with open(self.p("empty", "keep.txt"), "w") as fh:
            fh.write("mine")
        convert(self.src, self.p("empty"), force=True)                  # same-named files replaced, others kept
        self.assertEqual(sorted(os.listdir(self.p("empty"))), sorted(before + ["keep.txt"]))

    def test_output_must_not_be_the_input_or_a_file(self):
        self.make_sharded()
        with self.assertRaises(ConvertError):
            convert(self.src, self.src, force=True)
        with open(self.p("afile"), "w") as fh:
            fh.write("x")
        with self.assertRaises(ConvertError):
            convert(self.src, self.p("afile"))
        with self.assertRaises(ConvertError):
            convert(self.src, self.p("nodir", "out"))

    def test_input_folder_is_never_modified(self):
        self.make_sharded()
        def snapshot():
            out = {}
            for n in os.listdir(self.src):
                with open(self.sp(n), "rb") as fh:
                    out[n] = fh.read()
            return out
        before = snapshot()
        convert(self.src, self.p("out"))
        self.assertEqual(before, snapshot())

    def test_failure_on_the_last_shard_leaves_nothing_and_keeps_existing_output(self):
        self.make_sharded()
        os.mkdir(self.p("out"))
        with open(self.p("out", "model-00001-of-00002.safetensors"), "wb") as fh:
            fh.write(b"precious")
        shard(self.sp("pytorch_model-00002-of-00002.bin"), {"c": ("I64", (3,), C)}, data_pkl=EVIL)
        with self.assertRaises(ConvertError):
            convert(self.src, self.p("out"), force=True)
        with open(self.p("out", "model-00001-of-00002.safetensors"), "rb") as fh:
            self.assertEqual(fh.read(), b"precious")
        self.assertEqual(os.listdir(self.p("out")), ["model-00001-of-00002.safetensors"])
        self.assertEqual([n for n in os.listdir(self.tmp.name) if n.startswith(".modelgate-")], [])


class FolderCliTests(Base):
    def test_cli_converts_a_folder(self):
        self.make_sharded()
        code, out, err = self.cli("convert", self.src, "-o", self.p("out"))
        self.assertEqual(code, 0, err)
        self.assertIn("CONVERTED", out)
        self.assertIn("pytorch_model-00001-of-00002.bin -> model-00001-of-00002.safetensors", out)
        self.assertIn("[1/2]", err)
        self.assertIn("modelgate-manifest.json", out)

    def test_cli_json_and_refusal_exit_codes(self):
        self.make_sharded()
        code, out, _ = self.cli("convert", self.src, "-o", self.p("o1"), "--json")
        data = json.loads(out)
        self.assertEqual((code, data["converted"], len(data["shards"])), (0, True, 2))
        shard(self.sp("pytorch_model-00002-of-00002.bin"), {"c": ("I64", (3,), C)}, data_pkl=EVIL)
        code, out, _ = self.cli("convert", self.src, "-o", self.p("o2"))
        self.assertEqual(code, 2)
        self.assertIn("REFUSED", out)
        self.assertIn("posix.system", out)
        self.assertFalse(os.path.exists(self.p("o2")))


class IndexMutationFuzz(Base):
    """Mutate the index bytes: the only allowed outcomes are a clean refusal or a valid conversion."""

    def test_mutated_indexes(self):
        self.make_sharded()
        with open(self.sp("pytorch_model.bin.index.json"), "rb") as fh:
            seed = fh.read()
        rng = random.Random(7)
        ok = refused = 0
        for i in range(200):
            data = bytearray(seed)
            for _ in range(rng.randint(1, 3)):
                pos = rng.randrange(len(data))
                kind = rng.random()
                if kind < 0.5:
                    data[pos] = rng.randrange(256)
                elif kind < 0.75:
                    del data[pos:pos + rng.randint(1, 6)]
                else:
                    data[pos:pos] = bytes(rng.randrange(256) for _ in range(rng.randint(1, 4)))
            with open(self.sp("pytorch_model.bin.index.json"), "wb") as fh:
                fh.write(bytes(data))
            dst = self.p(f"o{i}")
            try:
                convert(self.src, dst)
            except ConvertError:
                refused += 1
                self.assertFalse(os.path.exists(dst))
            else:
                ok += 1
                for n in os.listdir(dst):
                    if n.endswith(".safetensors"):
                        read_header(os.path.join(dst, n))
        self.assertEqual([n for n in os.listdir(self.tmp.name) if n.startswith(".modelgate-")], [])
        self.assertGreater(refused, 50)
        self.assertEqual(ok + refused, 200)


if __name__ == "__main__":
    unittest.main()
