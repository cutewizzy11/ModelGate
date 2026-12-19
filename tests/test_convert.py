"""Tests for the safetensors converter (modelgate.convert, torchzip, safetensors_io).

PyTorch checkpoints are faked with the standard library only: a zip holding data.pkl, written
with the same global names and persistent ids torch.save uses, plus raw storage files. The tests
therefore run without torch. tests/test_convert_real.py (skipped unless torch and safetensors are
installed) checks the same behaviour against the real libraries.
"""
import collections
import contextlib
import hashlib
import io
import json
import os
import pickle
import struct
import sys
import tempfile
import types
import unittest
import zipfile

from modelgate import ConvertError, convert, parse_allow
from modelgate.__main__ import main
from modelgate.safetensors_io import SafetensorsError, read_header, write_safetensors

EVIL = b"\x80\x02cposix\nsystem\nX\x04\x00\x00\x00echo\x85R."
_STORAGE_CLASSES = {"F32": "FloatStorage", "F64": "DoubleStorage", "F16": "HalfStorage", "BF16": "BFloat16Storage",
                    "I64": "LongStorage", "I32": "IntStorage", "I16": "ShortStorage", "I8": "CharStorage",
                    "U8": "ByteStorage", "BOOL": "BoolStorage"}
_ITEMSIZE = {"F32": 4, "F64": 8, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}


class _Storage:
    def __init__(self, cls, key, numel):
        self.cls, self.key, self.numel = cls, key, numel


class _Tensor:
    def __init__(self, rebuild, storage, offset, shape, stride):
        self.args = (rebuild, storage, offset, shape, stride)

    def __reduce__(self):
        rebuild, storage, offset, shape, stride = self.args
        return rebuild, (storage, offset, shape, stride, False, collections.OrderedDict())


class _Pickler(pickle.Pickler):
    def persistent_id(self, obj):
        if isinstance(obj, _Storage):
            return ("storage", obj.cls, obj.key, "cpu", obj.numel)
        return None


@contextlib.contextmanager
def fake_torch():
    """Temporarily provide just enough of `torch` to pickle names the way torch.save does."""
    torch, utils = types.ModuleType("torch"), types.ModuleType("torch._utils")
    classes = {}
    for dtype, cname in _STORAGE_CLASSES.items():
        classes[dtype] = type(cname, (), {"__module__": "torch", "__qualname__": cname})
        setattr(torch, cname, classes[dtype])

    def _rebuild_tensor_v2(*args):
        raise RuntimeError("fake")
    _rebuild_tensor_v2.__module__ = "torch._utils"
    _rebuild_tensor_v2.__qualname__ = "_rebuild_tensor_v2"
    utils._rebuild_tensor_v2 = _rebuild_tensor_v2
    torch._utils = utils
    saved = {n: sys.modules.get(n) for n in ("torch", "torch._utils")}
    sys.modules["torch"], sys.modules["torch._utils"] = torch, utils
    try:
        yield classes, _rebuild_tensor_v2
    finally:
        for n, mod in saved.items():
            if mod is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = mod


def make_checkpoint(path, entries, storages, root=None, data_pkl=None, byteorder=b"little",
                    extra=None, prefix="archive/", skip_members=()):
    """entries: {name: dict(dtype, key, shape, offset=0, stride=None)}; storages: {key: (dtype, bytes)}"""
    with fake_torch() as (classes, rebuild):
        store = {k: _Storage(classes[dt], k, len(b) // _ITEMSIZE[dt]) for k, (dt, b) in storages.items()}
        tensors = collections.OrderedDict()
        for name, e in entries.items():
            shape = tuple(e["shape"])
            stride = e.get("stride")
            if stride is None:
                stride, acc = [], 1
                for s in reversed(shape):
                    stride.append(acc)
                    acc *= max(s, 1)
                stride = tuple(reversed(stride))
            tensors[name] = _Tensor(rebuild, store[e["key"]], e.get("offset", 0), shape, tuple(stride))
        buf = io.BytesIO()
        _Pickler(buf, protocol=2).dump(root(tensors) if root else tensors)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        z.writestr(prefix + "data.pkl", data_pkl if data_pkl is not None else buf.getvalue())
        for k, (dt, b) in storages.items():
            if k not in skip_members:
                z.writestr(f"{prefix}data/{k}", b)
        z.writestr(prefix + "version", b"3\n")
        if byteorder is not None:
            z.writestr(prefix + "byteorder", byteorder)
        for name, data in (extra or {}).items():
            z.writestr(name, data)


F32 = struct.pack("<6f", 1, 2, 3, 4, 5, 6)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def p(self, name):
        return os.path.join(self.tmp.name, name)

    def cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = main(list(argv))
            except SystemExit as e:
                code = e.code
        return code, out.getvalue(), err.getvalue()

    def tensors_of(self, path):
        header, start, _ = read_header(path)
        out = {}
        with open(path, "rb") as fh:
            for name, info in header.items():
                if name == "__metadata__":
                    continue
                b, e = info["data_offsets"]
                fh.seek(start + b)
                out[name] = (info["dtype"], info["shape"], fh.read(e - b))
        return header, out


class ConvertTorchTests(Base):
    def test_round_trip_many_dtypes_shapes(self):
        src = self.p("m.pt")
        bf16 = bytes(range(8))
        make_checkpoint(src, {
            "w": dict(dtype="F32", key="0", shape=(2, 3)),
            "b": dict(dtype="I64", key="1", shape=(2,)),
            "mask": dict(dtype="BOOL", key="2", shape=(3,)),
            "half": dict(dtype="F16", key="3", shape=(2, 2)),
            "scalar": dict(dtype="F32", key="4", shape=()),
            "empty": dict(dtype="F32", key="5", shape=(0, 4)),
            "bf": dict(dtype="BF16", key="6", shape=(2, 2)),
        }, {"0": ("F32", F32), "1": ("I64", struct.pack("<2q", -1, 2 ** 40)), "2": ("BOOL", b"\x01\x00\x01"),
            "3": ("F16", b"\x00\x3c\x00\x40\x00\x42\x00\x44"), "4": ("F32", struct.pack("<f", 3.5)),
            "5": ("F32", b""), "6": ("BF16", bf16)})
        res = convert(src, self.p("m.safetensors"))
        header, t = self.tensors_of(self.p("m.safetensors"))
        self.assertEqual(res.tensors, 7)
        self.assertEqual(t["w"], ("F32", [2, 3], F32))
        self.assertEqual(t["b"][2], struct.pack("<2q", -1, 2 ** 40))
        self.assertEqual(t["scalar"], ("F32", [], struct.pack("<f", 3.5)))
        self.assertEqual(t["empty"], ("F32", [0, 4], b""))
        self.assertEqual(t["bf"], ("BF16", [2, 2], bf16))
        self.assertEqual(header["__metadata__"]["format"], "pt")
        with open(src, "rb") as fh:
            self.assertEqual(header["__metadata__"]["source_sha256"], hashlib.sha256(fh.read()).hexdigest())
        self.assertEqual(res.skipped, [])

    def test_never_imports_torch(self):
        src = self.p("m.pt")
        make_checkpoint(src, {"w": dict(dtype="F32", key="0", shape=(2, 3))}, {"0": ("F32", F32)})
        before = "torch" in sys.modules
        convert(src, self.p("m.safetensors"))
        self.assertEqual("torch" in sys.modules, before)

    def test_views_of_one_storage_and_noncontiguous_tensors(self):
        src = self.p("v.pt")
        make_checkpoint(src, {
            "first_row": dict(dtype="F32", key="0", shape=(3,), offset=0),
            "second_row": dict(dtype="F32", key="0", shape=(3,), offset=3),
            "transposed": dict(dtype="F32", key="0", shape=(3, 2), stride=(1, 3)),
        }, {"0": ("F32", F32)})
        convert(src, self.p("v.safetensors"))
        _, t = self.tensors_of(self.p("v.safetensors"))
        self.assertEqual(struct.unpack("<3f", t["first_row"][2]), (1, 2, 3))
        self.assertEqual(struct.unpack("<3f", t["second_row"][2]), (4, 5, 6))
        self.assertEqual(struct.unpack("<6f", t["transposed"][2]), (1, 4, 2, 5, 3, 6))

    def test_nested_state_dict_non_tensor_entries_and_key(self):
        src = self.p("n.pt")
        make_checkpoint(src, {"w": dict(dtype="F32", key="0", shape=(2, 3))}, {"0": ("F32", F32)},
                        root=lambda t: {"epoch": 7, "state_dict": t, "note": "x"})
        res = convert(src, self.p("n.safetensors"))
        self.assertEqual(res.tensors, 1)
        res2 = convert(src, self.p("n2.safetensors"), key="state_dict")
        self.assertEqual(res2.tensors, 1)
        with self.assertRaises(ConvertError):
            convert(src, self.p("n3.safetensors"), key="missing")

    def test_skipped_entries_are_reported(self):
        src = self.p("s.pt")
        make_checkpoint(src, {"w": dict(dtype="F32", key="0", shape=(2, 3))}, {"0": ("F32", F32)},
                        root=lambda t: collections.OrderedDict(list(t.items()) + [("epoch", 3), ("lr", 0.1)]))
        res = convert(src, self.p("s.safetensors"))
        self.assertEqual(sorted(res.skipped), ["epoch", "lr"])

    def test_custom_metadata_and_archive_without_prefix_dir(self):
        src = self.p("p.pt")
        make_checkpoint(src, {"w": dict(dtype="F32", key="0", shape=(2, 3))}, {"0": ("F32", F32)}, prefix="")
        convert(src, self.p("p.safetensors"), metadata={"owner": "me"})
        header, _ = self.tensors_of(self.p("p.safetensors"))
        self.assertEqual(header["__metadata__"]["owner"], "me")

    # ---- hostile checkpoints --------------------------------------------------------------------
    def test_evil_data_pkl_is_refused_and_nothing_is_written(self):
        src = self.p("evil.pt")
        make_checkpoint(src, {"w": dict(dtype="F32", key="0", shape=(2, 3))}, {"0": ("F32", F32)}, data_pkl=EVIL)
        with self.assertRaises(ConvertError) as cm:
            convert(src, self.p("evil.safetensors"))
        self.assertEqual(cm.exception.code, 2)
        self.assertEqual(cm.exception.report.verdict, "unsafe")
        self.assertEqual(os.listdir(self.tmp.name), ["evil.pt"])

    def test_unpickler_blocks_names_even_when_the_policy_is_widened(self):
        src = self.p("wide.pt")
        data = b"\x80\x02cfoo\nbar\n)R."                        # calls foo.bar()
        make_checkpoint(src, {"w": dict(dtype="F32", key="0", shape=(2, 3))}, {"0": ("F32", F32)}, data_pkl=data)
        with self.assertRaises(ConvertError) as cm:
            convert(src, self.p("wide.safetensors"), allow=parse_allow(["foo:bar"]))
        self.assertIn("blocked global", str(cm.exception))
        self.assertEqual(cm.exception.code, 2)

    def refuses(self, entries, storages, message=None, **kw):
        src = self.p("bad.pt")
        make_checkpoint(src, entries, storages, **kw)
        with self.assertRaises(ConvertError) as cm:
            convert(src, self.p("bad.safetensors"))
        if message:
            self.assertIn(message, str(cm.exception))
        self.assertFalse(os.path.exists(self.p("bad.safetensors")))
        return cm.exception

    def test_numbers_that_reach_outside_their_storage(self):
        self.refuses({"w": dict(dtype="F32", key="0", shape=(2, 3), offset=1)}, {"0": ("F32", F32)}, "past the end")
        self.refuses({"w": dict(dtype="F32", key="0", shape=(2 ** 40,))}, {"0": ("F32", F32)}, "past the end")
        self.refuses({"w": dict(dtype="F32", key="0", shape=(2, 3), stride=(1000, 1))}, {"0": ("F32", F32)}, "past the end")

    def test_negative_and_malformed_numbers(self):
        self.refuses({"w": dict(dtype="F32", key="0", shape=(-1, 3))}, {"0": ("F32", F32)}, "invalid size")
        self.refuses({"w": dict(dtype="F32", key="0", shape=(2, 3), offset=-1)}, {"0": ("F32", F32)}, "invalid tensor")
        self.refuses({"w": dict(dtype="F32", key="0", shape=tuple([1] * 40))}, {"0": ("F32", F32)}, "invalid size")

    def test_bad_storage_keys_and_sizes(self):
        self.refuses({"w": dict(dtype="F32", key="../x", shape=(1,))}, {"../x": ("F32", F32)}, "persistent id",
                     prefix="archive/", skip_members=("../x",))
        self.refuses({"w": dict(dtype="F32", key="0", shape=(2, 3))}, {"0": ("F32", F32)}, "missing",
                     skip_members=("0",))
        src = self.p("short.pt")
        make_checkpoint(src, {"w": dict(dtype="F32", key="0", shape=(2, 3))}, {"0": ("F32", F32)})
        with zipfile.ZipFile(src, "a") as z:                  # a second, longer record for the same key
            pass
        make_checkpoint(self.p("sz.pt"), {"w": dict(dtype="F32", key="0", shape=(2, 3))}, {"0": ("F32", F32)},
                        extra={})
        # storage member shorter than the numel the pickle declares
        with fake_torch() as (classes, rebuild):
            buf = io.BytesIO()
            _Pickler(buf, protocol=2).dump({"w": _Tensor(rebuild, _Storage(classes["F32"], "0", 6), 0, (2, 3), (3, 1))})
        with zipfile.ZipFile(self.p("short2.pt"), "w") as z:
            z.writestr("archive/data.pkl", buf.getvalue())
            z.writestr("archive/data/0", F32[:8])
        with self.assertRaises(ConvertError) as cm:
            convert(self.p("short2.pt"), self.p("short2.safetensors"))
        self.assertIn("expected 24", str(cm.exception))

    def test_unsupported_layouts(self):
        self.refuses({"w": dict(dtype="F32", key="0", shape=(2, 3))}, {"0": ("F32", F32)}, "big-endian",
                     byteorder=b"big")
        src = self.p("two.pt")
        make_checkpoint(src, {"w": dict(dtype="F32", key="0", shape=(2, 3))}, {"0": ("F32", F32)},
                        extra={"other/data.pkl": b"x"})
        with self.assertRaises(ConvertError) as cm:
            convert(src, self.p("two.safetensors"))
        self.assertIn("exactly one data.pkl", str(cm.exception))
        with zipfile.ZipFile(self.p("nopkl.pt"), "w") as z:
            z.writestr("archive/other", b"x")
        with self.assertRaises(ConvertError):
            convert(self.p("nopkl.pt"), self.p("nopkl.safetensors"))

    def test_roots_that_are_not_tensor_dicts(self):
        self.refuses({"w": dict(dtype="F32", key="0", shape=(2, 3))}, {"0": ("F32", F32)}, "no tensors",
                     root=lambda t: {"epoch": 1})
        self.refuses({"w": dict(dtype="F32", key="0", shape=(2, 3))}, {"0": ("F32", F32)}, "not a dictionary",
                     root=lambda t: [1, 2, 3])

    def test_tensor_data_budget(self):
        src = self.p("big.pt")
        make_checkpoint(src, {"w": dict(dtype="F32", key="0", shape=(2, 3))}, {"0": ("F32", F32)})
        with self.assertRaises(ConvertError) as cm:
            convert(src, self.p("big.safetensors"), max_bytes=10)
        self.assertIn("limit", str(cm.exception))

    def test_memo_bomb_is_never_overridable(self):
        """Regression: a LONG_BINPUT with a huge index stalled CPython's loader for minutes when
        allow_suspicious=True let it through."""
        import time
        bomb = b"\x80\x02}r\xff\xff\xff\x7fX\x01\x00\x00\x00aK\x01u."
        src = self.p("bomb.pt")
        make_checkpoint(src, {"w": dict(dtype="F32", key="0", shape=(2, 3))}, {"0": ("F32", F32)}, data_pkl=bomb)
        t = time.time()
        with self.assertRaises(ConvertError) as cm:
            convert(src, self.p("bomb.safetensors"), allow_suspicious=True)
        self.assertLess(time.time() - t, 5)
        self.assertIn("memo-bomb", str(cm.exception))
        from modelgate import LoadRefused, verify_bytes
        with self.assertRaises(LoadRefused):
            verify_bytes(bomb, allow_suspicious=True)

    # ---- output handling ------------------------------------------------------------------------
    def test_overwrite_and_same_file_protection(self):
        src = self.p("m.pt")
        make_checkpoint(src, {"w": dict(dtype="F32", key="0", shape=(2, 3))}, {"0": ("F32", F32)})
        out = self.p("m.safetensors")
        convert(src, out)
        with self.assertRaises(ConvertError):
            convert(src, out)
        convert(src, out, force=True)
        with self.assertRaises(ConvertError):
            convert(src, src, force=True)
        with self.assertRaises(ConvertError):
            convert(src, os.path.join(self.tmp.name, "nodir", "x.safetensors"))
        with self.assertRaises(ConvertError):
            convert(self.p("missing.pt"), self.p("x.safetensors"))

    def test_failure_midway_leaves_no_file_and_keeps_an_existing_one(self):
        src = self.p("m.pt")
        make_checkpoint(src, {"w": dict(dtype="F32", key="0", shape=(2, 3)), "z": dict(dtype="F32", key="1", shape=(1,))},
                        {"0": ("F32", F32), "1": ("F32", struct.pack("<f", 1))}, skip_members=("1",))
        out = self.p("m.safetensors")
        with open(out, "wb") as fh:
            fh.write(b"precious")
        with self.assertRaises(ConvertError):
            convert(src, out, force=True)
        with open(out, "rb") as fh:
            self.assertEqual(fh.read(), b"precious")
        self.assertEqual(sorted(os.listdir(self.tmp.name)), ["m.pt", "m.safetensors"])


class WriterValidatorTests(Base):
    def make(self):
        path = self.p("a.safetensors")
        data = {"a": struct.pack("<2f", 1, 2), "b": struct.pack("<q", 7)}
        write_safetensors(path, {"a": ("F32", [2]), "b": ("I64", [])}, data.__getitem__, {"k": "v"})
        return path

    def test_valid_file_and_alignment(self):
        path = self.make()
        header, start, size = read_header(path)
        self.assertEqual(start % 8, 0)
        self.assertEqual(header["b"]["data_offsets"], [0, 8])       # larger dtype first
        self.assertEqual(header["__metadata__"], {"k": "v"})

    def rewrite(self, mutate):
        path = self.make()
        with open(path, "rb") as fh:
            raw = fh.read()
        n = struct.unpack("<Q", raw[:8])[0]
        header = json.loads(raw[8:8 + n])
        body = raw[8 + n:]
        header, body = mutate(header, body)
        h = json.dumps(header).encode()
        h += b" " * (-len(h) % 8)
        bad = self.p("bad.safetensors")
        with open(bad, "wb") as fh:
            fh.write(struct.pack("<Q", len(h)) + h + body)
        return bad

    def test_corrupt_files_are_rejected(self):
        def gap(h, b):
            h["a"]["data_offsets"] = [9, 17]
            return h, b + b"x"
        cases = {
            "gap": gap,
            "bad dtype": lambda h, b: (h.update(a={**h["a"], "dtype": "F33"}) or h, b),
            "wrong size": lambda h, b: (h.update(a={**h["a"], "shape": [3]}) or h, b),
            "extra key": lambda h, b: (h.update(a={**h["a"], "x": 1}) or h, b),
            "metadata not strings": lambda h, b: (h.update(__metadata__={"k": 1}) or h, b),
            "trailing bytes": lambda h, b: (h, b + b"zz"),
            "truncated": lambda h, b: (h, b[:-1]),
            "negative": lambda h, b: (h.update(a={"dtype": "F32", "shape": [-2], "data_offsets": [0, 8]}) or h, b),
        }
        for name, mutate in cases.items():
            with self.assertRaises(SafetensorsError, msg=name):
                read_header(self.rewrite(mutate))
        for raw in (b"", b"\x01\x00", struct.pack("<Q", 10 ** 12) + b"{}", struct.pack("<Q", 2) + b"[]"):
            with open(self.p("junk"), "wb") as fh:
                fh.write(raw)
            with self.assertRaises(SafetensorsError):
                read_header(self.p("junk"))

    def _write_with_corrupt_readback(self, corrupt):
        """Write a file while the read-back pass sees bytes altered by `corrupt(chunk)`."""
        from unittest import mock
        from modelgate import safetensors_io
        real_open = open

        class Wrapper:
            def __init__(self, fh):
                self.fh, self.done = fh, False

            def read(self, n=-1):
                data = self.fh.read(n)
                if n >= 1 << 20 and data and not self.done:   # only the read-back pass asks for big chunks
                    self.done = True
                    data = corrupt(data)
                return data

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self.fh.close()

        def fake_open(path, mode="r", *a, **k):
            fh = real_open(path, mode, *a, **k)
            return Wrapper(fh) if "b" in mode and "r" in mode else fh
        specs = {"a": ("F32", [4]), "b": ("I64", [2])}
        data = {"a": struct.pack("<4f", 1, 2, 3, 4), "b": struct.pack("<2q", 5, 6)}
        with mock.patch.object(safetensors_io, "open", fake_open, create=True):
            write_safetensors(self.p("rb.safetensors"), specs, data.__getitem__)

    def test_readback_catches_a_flipped_byte_a_missing_tail_and_an_extra_byte(self):
        cases = {"flipped": lambda c: c[:-1] + bytes([c[-1] ^ 1]),
                 "short": lambda c: c[:-1],
                 "extra": lambda c: c + b"\x00"}
        for name, corrupt in cases.items():
            with self.subTest(name):
                with self.assertRaises(SafetensorsError) as cm:
                    self._write_with_corrupt_readback(corrupt)
                self.assertIn("read-back", str(cm.exception))
                self.assertEqual(os.listdir(self.tmp.name), [])        # nothing left behind

    def test_returned_digest_is_the_sha256_of_the_file_and_memoryviews_are_accepted(self):
        path = self.p("d.safetensors")
        blob = bytearray(struct.pack("<4f", 1, 2, 3, 4))
        digest, total = write_safetensors(path, {"a": ("F32", [4])}, lambda n: memoryview(blob)[0:16])
        with open(path, "rb") as fh:
            self.assertEqual(digest, hashlib.sha256(fh.read()).hexdigest())
        self.assertEqual(total, 16)

    def test_digest_matches_across_tensors_larger_than_one_chunk(self):
        from modelgate import safetensors_io
        old = safetensors_io.CHUNK
        safetensors_io.CHUNK = 64                                       # force many chunks on a small file
        try:
            path = self.p("c.safetensors")
            data = bytes(range(256)) * 4
            digest, _ = write_safetensors(path, {"a": ("U8", [len(data)])}, lambda n: data)
        finally:
            safetensors_io.CHUNK = old
        with open(path, "rb") as fh:
            self.assertEqual(digest, hashlib.sha256(fh.read()).hexdigest())

    def test_writer_rejects_bad_inputs(self):
        for specs in ({"": ("F32", [1])}, {"x": ("F33", [1])}, {"x": ("F32", [-1])}, {"x" * 2000: ("F32", [1])}):
            with self.assertRaises(SafetensorsError):
                write_safetensors(self.p("w.safetensors"), specs, lambda n: b"")
        with self.assertRaises(SafetensorsError):
            write_safetensors(self.p("w.safetensors"), {"x": ("F32", [2])}, lambda n: b"short")
        self.assertEqual(os.listdir(self.tmp.name), [])


class ConvertCliTests(Base):
    def ckpt(self, name="m.pt", **kw):
        src = self.p(name)
        make_checkpoint(src, {"w": dict(dtype="F32", key="0", shape=(2, 3))}, {"0": ("F32", F32)}, **kw)
        return src

    def test_ok_and_summary(self):
        src = self.ckpt(root=lambda t: collections.OrderedDict(list(t.items()) + [("epoch", 1)]))
        code, out, _ = self.cli("convert", src, "-o", self.p("o.safetensors"), "--metadata", "owner=me")
        self.assertEqual(code, 0)
        self.assertIn("CONVERTED", out)
        self.assertIn("1 tensors", out)
        self.assertIn("skipped 1 non-tensor entries: epoch", out)
        self.assertEqual(self.tensors_of(self.p("o.safetensors"))[0]["__metadata__"]["owner"], "me")

    def test_refusals_and_usage_errors(self):
        evil = self.ckpt("evil.pt", data_pkl=EVIL)
        code, out, _ = self.cli("convert", evil, "-o", self.p("e.safetensors"))
        self.assertEqual(code, 2)
        self.assertIn("REFUSED", out)
        self.assertIn("posix.system", out)
        good = self.ckpt()
        self.assertEqual(self.cli("convert", good)[0], 3)                                   # no -o
        self.assertEqual(self.cli("convert", good, good, "-o", self.p("x.safetensors"))[0], 3)
        self.assertEqual(self.cli("convert", good, "-o", self.p("x.safetensors"), "--metadata", "bad")[0], 3)
        self.assertEqual(self.cli("convert", good, "-o", self.p("o.safetensors"))[0], 0)
        self.assertEqual(self.cli("convert", good, "-o", self.p("o.safetensors"))[0], 1)    # exists
        self.assertEqual(self.cli("convert", good, "-o", self.p("o.safetensors"), "--force")[0], 0)

    def test_json_output_and_hostile_names_are_escaped(self):
        src = self.ckpt(root=lambda t: collections.OrderedDict(list(t.items()) + [("ev\x1b[2Jil", 1)]))
        code, out, _ = self.cli("convert", src, "-o", self.p("j.safetensors"), "--json")
        data = json.loads(out)
        self.assertTrue(data["converted"])
        self.assertNotIn("\x1b", out)
        code, out, _ = self.cli("convert", src, "-o", self.p("k.safetensors"))
        self.assertNotIn("\x1b", out)


class ConvertMutationFuzz(Base):
    """Corrupt data.pkl and the archive in many ways: the only acceptable outcomes are a clean
    ConvertError or a valid output file. Never another exception, never a stray or invalid file."""

    def test_mutated_checkpoints(self):
        import random
        src = self.p("seed.pt")
        make_checkpoint(src, {"w": dict(dtype="F32", key="0", shape=(2, 3)), "b": dict(dtype="F32", key="1", shape=(2,))},
                        {"0": ("F32", F32), "1": ("F32", F32[:8])}, root=lambda t: {"state_dict": t, "epoch": 1})
        with zipfile.ZipFile(src) as z:
            pkl = z.read("archive/data.pkl")
        rng = random.Random(20260101)
        ok = refused = 0
        for i in range(400):
            data = bytearray(pkl)
            for _ in range(rng.randint(1, 4)):
                kind = rng.random()
                pos = rng.randrange(len(data))
                if kind < 0.5:
                    data[pos] = rng.randrange(256)
                elif kind < 0.7:
                    del data[pos:pos + rng.randint(1, 8)]
                elif kind < 0.9:
                    data[pos:pos] = bytes(rng.randrange(256) for _ in range(rng.randint(1, 6)))
                else:
                    data[pos:] = b""
            path, out = self.p(f"m{i}.pt"), self.p(f"m{i}.safetensors")
            make_checkpoint(path, {"w": dict(dtype="F32", key="0", shape=(2, 3)), "b": dict(dtype="F32", key="1", shape=(2,))},
                            {"0": ("F32", F32), "1": ("F32", F32[:8])}, data_pkl=bytes(data))
            try:
                convert(path, out, allow_suspicious=True)
            except ConvertError:
                refused += 1
                self.assertFalse(os.path.exists(out))
            else:
                ok += 1
                read_header(out)                                   # a produced file must validate
            os.remove(path)
            if os.path.exists(out):
                os.remove(out)
        self.assertEqual(sorted(os.listdir(self.tmp.name)), ["seed.pt"])
        self.assertGreater(refused, 50)
        self.assertGreater(ok + refused, 399)


try:
    import numpy as np
except ImportError:                                                  # pragma: no cover
    np = None


@unittest.skipIf(np is None, "numpy not installed")
class ConvertNumpyTests(Base):
    def test_dict_of_arrays(self):
        src = self.p("a.pkl")
        arrays = {"w": np.arange(6, dtype="float32").reshape(2, 3), "i": np.array([1, 2, 3]),
                  "be": np.array([1.5, 2.5], dtype=">f8"), "flag": np.array([True, False]),
                  "sliced": np.arange(12, dtype="int16").reshape(3, 4)[:, ::2]}
        with open(src, "wb") as fh:
            pickle.dump(arrays, fh, protocol=4)
        res = convert(src, self.p("a.safetensors"))
        self.assertEqual(res.source_format, "numpy-pickle")
        _, t = self.tensors_of(self.p("a.safetensors"))
        self.assertEqual(t["be"], ("F64", [2], np.array([1.5, 2.5], dtype="<f8").tobytes()))
        self.assertEqual(t["sliced"][2], np.ascontiguousarray(arrays["sliced"]).tobytes())
        self.assertEqual(t["flag"][0], "BOOL")

    def test_unsupported_dtype_and_unsafe_pickle(self):
        src = self.p("c.pkl")
        with open(src, "wb") as fh:
            pickle.dump({"c": np.array([1 + 2j])}, fh, protocol=4)
        with self.assertRaises(ConvertError):
            convert(src, self.p("c.safetensors"))
        with open(self.p("evil.pkl"), "wb") as fh:
            fh.write(EVIL)
        with self.assertRaises(ConvertError) as cm:
            convert(self.p("evil.pkl"), self.p("e.safetensors"))
        self.assertEqual(cm.exception.code, 2)
        self.assertEqual(os.listdir(self.tmp.name).count("e.safetensors"), 0)

    def test_other_containers_are_refused_with_advice(self):
        np.save(self.p("x.npy"), np.arange(3))
        with self.assertRaises(ConvertError) as cm:
            convert(self.p("x.npy"), self.p("x.safetensors"))
        self.assertIn("numpy yourself", str(cm.exception))


try:
    import safetensors.numpy as official
except ImportError:                                                  # pragma: no cover
    official = None


@unittest.skipIf(official is None or np is None, "safetensors and numpy not installed")
class OfficialLibraryInteropTests(Base):
    def test_official_reader_accepts_our_files_and_we_accept_theirs(self):
        src = self.p("m.pt")
        make_checkpoint(src, {"w": dict(dtype="F32", key="0", shape=(2, 3)), "b": dict(dtype="I64", key="1", shape=(2,))},
                        {"0": ("F32", F32), "1": ("I64", struct.pack("<2q", 5, 6))})
        convert(src, self.p("m.safetensors"))
        loaded = official.load_file(self.p("m.safetensors"))
        self.assertEqual(loaded["w"].tolist(), [[1, 2, 3], [4, 5, 6]])
        self.assertEqual(loaded["b"].tolist(), [5, 6])
        official.save_file({"x": np.arange(6, dtype="float32").reshape(2, 3), "y": np.array([1, 2], dtype="int64")},
                           self.p("theirs.safetensors"), metadata={"a": "b"})
        header, _, _ = read_header(self.p("theirs.safetensors"))
        self.assertEqual(header["__metadata__"], {"a": "b"})


if __name__ == "__main__":
    unittest.main()
