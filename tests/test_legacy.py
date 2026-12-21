"""Old-format (pre-zip) torch.save checkpoints: built by hand (no torch needed) and, when torch is
installed, written by the real torch.save(..., _use_new_zipfile_serialization=False)."""
import os
import pickle
import struct
import tempfile
import unittest

from modelgate import ConvertError, convert
from modelgate.safetensors_io import read_header

try:
    import torch
    from safetensors.torch import load_file
except ImportError:
    torch = None

MAGIC = 0x1950a86a20f9469cfc6c


def _obj(global_line=b"", tail=b""):
    """The object pickle: OrderedDict({'w': <float32 tensor of 4 elements>}), tensor = persistent storage '77'."""
    return (b"\x80\x02ccollections\nOrderedDict\n)R" + global_line + b"S'w'\n"
            b"ctorch._utils\n_rebuild_tensor_v2\n"
            b"(" b"(S'storage'\nctorch\nFloatStorage\nS'77'\nS'cpu'\nK\x04N" b"t" b"Q"
            b"K\x00K\x04\x85K\x01\x85\x89)" b"tR" b"s" + tail + b".")


def legacy_bytes(obj=None, keys=None, numel_on_disk=4, payload=None, magic=MAGIC, proto=1001, little=True,
                 trailing=b""):
    p = lambda v: pickle.dumps(v, protocol=2)
    sysinfo = {"protocol_version": 1000, "little_endian": little, "type_sizes": {"short": 2, "int": 4, "long": 8}}
    payload = struct.pack("<4f", 1, 2, 3, 4) if payload is None else payload
    return (p(magic) + p(proto) + p(sysinfo) + (obj or _obj()) + p(["77"] if keys is None else keys)
            + struct.pack("<q", numel_on_disk) + payload + trailing)


class LegacyHandmade(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def run_convert(self, data):
        src, dst = os.path.join(self.tmp.name, "m.pt"), os.path.join(self.tmp.name, "m.safetensors")
        with open(src, "wb") as fh:
            fh.write(data)
        res = convert(src, dst)
        return res, dst

    def refused(self, data, code=None):
        with self.assertRaises(ConvertError) as cm:
            self.run_convert(data)
        if code is not None:
            self.assertEqual(cm.exception.code, code)
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, "m.safetensors")))
        return str(cm.exception)

    def test_converts_a_legacy_checkpoint(self):
        res, dst = self.run_convert(legacy_bytes())
        self.assertEqual(res.source_format, "pytorch-legacy")
        self.assertEqual(res.tensors, 1)
        header = read_header(dst)[0]
        self.assertEqual(header["w"]["shape"], [4])
        self.assertEqual(header["w"]["dtype"], "F32")
        with open(dst, "rb") as fh:
            self.assertTrue(fh.read().endswith(struct.pack("<4f", 1, 2, 3, 4)))

    def test_a_global_that_would_run_code_is_refused_as_unsafe(self):
        evil = _obj(global_line=b"S'x'\ncos\nsystem\nS'echo hi'\n\x85R" + b"s" + b"ccollections\nOrderedDict\n)R")
        self.refused(legacy_bytes(obj=evil), code=2)

    def test_header_pickles_cannot_import_anything(self):
        bad = b"\x80\x02cos\nsystem\n."
        self.refused(legacy_bytes(magic=None).replace(pickle.dumps(None, protocol=2), bad, 1))

    def test_wrong_magic_protocol_and_big_endian_are_refused(self):
        self.refused(legacy_bytes(magic=MAGIC + 1))
        self.refused(legacy_bytes(proto=1002))
        self.assertIn("big-endian", self.refused(legacy_bytes(little=False)))

    def test_damaged_files_are_refused(self):
        good = legacy_bytes()
        self.refused(good[:-1])                                   # storage cut short
        self.refused(good + b"x")                                 # data after the last storage
        self.refused(legacy_bytes(numel_on_disk=5))               # length disagrees with the pickle
        self.refused(legacy_bytes(keys=["77", "78"]))             # a storage nobody uses
        self.refused(legacy_bytes(keys=[]))
        self.refused(good[:60])                                   # header truncated

    def test_a_storage_view_is_refused(self):
        view = _obj().replace(b"S'cpu'\nK\x04N", b"S'cpu'\nK\x04(S'77'\nK\x00K\x04t")
        self.assertIn("views", self.refused(legacy_bytes(obj=view)))

    def test_a_huge_memo_index_is_refused(self):
        bomb = _obj().replace(b"\x80\x02", b"\x80\x02N" + b"r\xff\xff\xff\x7f" + b"0", 1)
        self.refused(legacy_bytes(obj=bomb))

    def test_random_bytes_after_the_magic_never_crash(self):
        import random
        rng = random.Random(7)
        good = legacy_bytes()
        for _ in range(200):
            b = bytearray(good)
            for _ in range(rng.randint(1, 4)):
                b[rng.randrange(15, len(b))] = rng.randrange(256)
            src = os.path.join(self.tmp.name, "f.pt")
            with open(src, "wb") as fh:
                fh.write(b)
            try:
                convert(src, os.path.join(self.tmp.name, "f.safetensors"), force=True)
            except ConvertError:
                pass


@unittest.skipIf(torch is None, "torch and safetensors are not installed")
class LegacyRealTorch(unittest.TestCase):
    def test_roundtrip_matches_what_torch_wrote(self):
        torch.manual_seed(0)
        sd = {"w": torch.randn(3, 4), "b": torch.arange(5), "h": torch.randn(2, 2).half(),
              "e": torch.zeros(0), "t": torch.randn(4, 3).t(), "s": torch.tensor(3.5)}
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            old, new, out = (os.path.join(d, n) for n in ("old.pt", "new.pt", "o.safetensors"))
            torch.save(sd, old, _use_new_zipfile_serialization=False)
            torch.save(sd, new)
            res = convert(old, out)
            self.assertEqual(res.source_format, "pytorch-legacy")
            got = load_file(out)
            self.assertEqual(set(got), set(sd))
            for k, v in sd.items():
                self.assertTrue(torch.equal(got[k], v.contiguous()), k)

    def test_shared_storage_and_nested_state_dict(self):
        w = torch.randn(4, 4)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            old, out = os.path.join(d, "old.pt"), os.path.join(d, "o.safetensors")
            torch.save({"model": {"a": w, "b": w}, "epoch": 3}, old, _use_new_zipfile_serialization=False)
            res = convert(old, out)
            self.assertEqual(res.tensors, 2)
            got = load_file(out)
            self.assertTrue(torch.equal(got["a"], w) and torch.equal(got["b"], w))


if __name__ == "__main__":
    unittest.main()
