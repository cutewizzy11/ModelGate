"""Read tensors out of a PyTorch zip checkpoint WITHOUT importing torch or running pickle code.

A PyTorch .pt/.pth file written by torch.save() is a zip holding `<dir>/data.pkl` (a pickle of
the state dict, where each tensor is a call to torch._utils._rebuild_tensor_v2 and each storage
is a "persistent id") and one raw file per storage under `<dir>/data/<n>`.

Instead of running that pickle with torch, this module:
  1. scans the exact data.pkl bytes with the ModelGate scanner and refuses unsafe ones;
  2. unpickles those same bytes with an unpickler that knows only a fixed, tiny set of names
     (OrderedDict, the tensor rebuild helpers, storage types) and replaces them with inert
     stand-ins that only record shape, stride, offset and dtype;
  3. validates every number, then reads the raw storage bytes.
Nothing from the file is ever called, imported or executed.
"""
import collections
import hashlib
import io
import itertools
import math
import os
import pickle
import pickletools
import re
import struct
import zipfile

from .safetensors_io import DTYPES
from .scanner import scan_bytes

STORAGE_DTYPES = {
    "FloatStorage": "F32", "DoubleStorage": "F64", "HalfStorage": "F16", "BFloat16Storage": "BF16",
    "LongStorage": "I64", "IntStorage": "I32", "ShortStorage": "I16", "CharStorage": "I8",
    "ByteStorage": "U8", "BoolStorage": "BOOL",
}
MAX_DIMS = 16
MAX_GATHER_ELEMENTS = 20_000_000          # strided (non-contiguous) copies run in pure Python
MAX_PICKLE_BYTES = 256 * 1024 * 1024
_KEY = re.compile(r"[0-9]{1,12}")
_LEGACY_KEY = re.compile(r"[0-9]{1,20}")      # old files use the storage's memory address as its key
# Old (pre-zip) torch.save files start with the pickled magic number 0x1950a86a20f9469cfc6c.
_LEGACY_HEAD = b"\x80\x02\x8a\x0a\x6c\xfc\x9c\x46\xf9\x20\x6a\xa8\x50\x19\x2e"
_LEGACY_MAGIC = 0x1950a86a20f9469cfc6c
_LEGACY_WINDOW = 64 * 1024 * 1024         # the five header pickles must fit in this much of the file


class CheckpointError(ValueError):
    def __init__(self, message, report=None, code=1):
        super().__init__(message)
        self.report = report
        self.code = code        # 2 when the scanner says the pickle is unsafe


class _StorageType:
    def __init__(self, dtype):
        self.dtype = dtype


class StorageRef:
    def __init__(self, dtype, key, numel):
        self.dtype, self.key, self.numel = dtype, key, numel


class TensorRef:
    def __init__(self, storage, offset, shape, stride):
        self.storage, self.offset, self.shape, self.stride = storage, offset, shape, stride


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _ints(seq, what):
    if not isinstance(seq, (tuple, list)) or len(seq) > MAX_DIMS or not all(_is_int(x) and x >= 0 for x in seq):
        raise pickle.UnpicklingError(f"invalid {what}")
    return tuple(seq)


def _rebuild_tensor(storage, storage_offset, size, stride, *_ignored):
    if not isinstance(storage, StorageRef) or not _is_int(storage_offset) or storage_offset < 0:
        raise pickle.UnpicklingError("invalid tensor record")
    size, stride = _ints(size, "size"), _ints(stride, "stride")
    if len(size) != len(stride):
        raise pickle.UnpicklingError("size and stride differ in length")
    return TensorRef(storage, storage_offset, size, stride)


def _rebuild_parameter(data, requires_grad=False, backward_hooks=None, *_ignored):
    if not isinstance(data, TensorRef):
        raise pickle.UnpicklingError("parameter does not wrap a tensor")
    return data


def _encode(value, encoding):
    # torch pickles bytes at protocol 2 as _codecs.encode(str, 'latin1'); nothing else is needed.
    if not isinstance(value, str) or encoding != "latin1":
        raise pickle.UnpicklingError("blocked _codecs.encode call")
    return value.encode("latin1")


_GLOBALS = {
    ("collections", "OrderedDict"): collections.OrderedDict,
    ("torch._utils", "_rebuild_tensor_v2"): _rebuild_tensor,
    ("torch._utils", "_rebuild_tensor"): _rebuild_tensor,
    ("torch._utils", "_rebuild_parameter"): _rebuild_parameter,
    ("_codecs", "encode"): _encode,
    ("builtins", "set"): set,
    ("builtins", "frozenset"): frozenset,
    ("torch", "Size"): tuple,
}


class _CheckpointUnpickler(pickle.Unpickler):
    def __init__(self, fileobj, legacy=False):
        super().__init__(fileobj, fix_imports=False)
        self._legacy = legacy
        self.storages = {}            # legacy: key -> (dtype, numel), every storage the pickle mentions

    def find_class(self, module, name):
        if module == "torch" and name in STORAGE_DTYPES:
            return _StorageType(STORAGE_DTYPES[name])
        try:
            return _GLOBALS[(module, name)]
        except KeyError:
            raise pickle.UnpicklingError(f"blocked global: {module}.{name}") from None

    def persistent_load(self, pid):
        width = 6 if self._legacy else 5
        ok = isinstance(pid, tuple) and len(pid) == width and pid[0] == "storage"
        if ok:
            stype, key, numel = pid[1], pid[2], pid[4]
            ok = (isinstance(stype, _StorageType) and isinstance(key, str) and (_LEGACY_KEY if self._legacy else _KEY).fullmatch(key)
                  and _is_int(numel) and numel >= 0)
            if ok and self._legacy:
                if pid[5] is not None:
                    raise pickle.UnpicklingError("storage views in old-format checkpoints are not supported")
                if self.storages.setdefault(key, (stype.dtype, numel)) != (stype.dtype, numel):
                    raise pickle.UnpicklingError("one storage is described two different ways")
        if not ok:
            raise pickle.UnpicklingError("unsupported persistent id")
        return StorageRef(stype.dtype, key, numel)


class _PlainUnpickler(pickle.Unpickler):
    """For the small header pickles of an old-format file: plain numbers, strings, lists and dicts only."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"blocked global: {module}.{name}")

    def persistent_load(self, pid):
        raise pickle.UnpicklingError("unexpected persistent id")


def is_contiguous(shape, stride):
    expected = 1
    for size, st in zip(reversed(shape), reversed(stride)):
        if size > 1 and st != expected:
            return False
        expected *= max(size, 1)
    return True


class TorchCheckpoint:
    """An opened, scanned and parsed checkpoint. Use as a context manager."""

    def __init__(self, path, allow=None, allow_suspicious=False, max_bytes=8 << 30):
        self.path = str(path)
        self.max_bytes = max_bytes
        self._fh = open(path, "rb")          # one handle for hashing and reading: a consistent snapshot
        try:
            self._open(allow, allow_suspicious)
        except BaseException:
            self.close()
            raise

    def _open(self, allow, allow_suspicious):
        digest = hashlib.sha256()
        for chunk in iter(lambda: self._fh.read(1 << 20), b""):
            digest.update(chunk)
        self.sha256 = digest.hexdigest()
        self._fh.seek(0)
        self._cache = collections.OrderedDict()
        self.format = "pytorch-zip"
        if self._fh.read(len(_LEGACY_HEAD)) == _LEGACY_HEAD:
            self.format = "pytorch-legacy"
            self._fh.seek(0)
            self._open_legacy(allow, allow_suspicious)
            return
        self._fh.seek(0)
        try:
            self._zip = zipfile.ZipFile(self._fh)
        except zipfile.BadZipFile as exc:
            raise CheckpointError("not a PyTorch checkpoint: it is neither a zip file nor an old-format "
                                  "torch.save file (very old tar-format files are not supported)") from exc
        pkls = [i for i in self._zip.infolist() if i.filename == "data.pkl" or i.filename.endswith("/data.pkl")]
        if len(pkls) != 1:
            raise CheckpointError(f"expected exactly one data.pkl in the archive, found {len(pkls)}")
        info = pkls[0]
        self._prefix = info.filename[:-len("data.pkl")]
        if self._prefix.count("/") > 1:
            raise CheckpointError("unexpected archive layout")
        try:
            bo = self._zip.read(self._prefix + "byteorder")
        except KeyError:
            bo = b"little"
        if bo.strip() != b"little":
            raise CheckpointError("big-endian checkpoints are not supported")
        data = self._read(info, MAX_PICKLE_BYTES)
        report = scan_bytes(data, source=self.path + "::" + info.filename, allow=allow)
        self.report = report
        self._gate(report, allow_suspicious)
        try:
            self.root = _CheckpointUnpickler(io.BytesIO(data)).load()
        except CheckpointError:
            raise
        except Exception as exc:
            raise CheckpointError(f"data.pkl was refused: {type(exc).__name__}: {exc}", report, code=2) from exc

    @staticmethod
    def _gate(report, allow_suspicious):
        if report.verdict == "unsafe":
            raise CheckpointError("scan verdict: unsafe", report, code=2)
        if any(f.kind == "memo-bomb" for f in report.findings):
            raise CheckpointError("scan found a memo-bomb (a huge memo index that stalls the loader); "
                                  "this cannot be overridden", report, code=1)
        if report.verdict == "suspicious" and not allow_suspicious:
            raise CheckpointError("scan verdict: suspicious", report, code=1)

    # ---- old (pre-zip) torch.save format -----------------------------------------------------------
    # Five pickles back to back: magic number, protocol version, system info, the object (tensors are
    # persistent ids), the sorted list of storage keys. Then, per key, an 8-byte element count and the raw
    # bytes. Each pickle is located, scanned and parsed on its own, exactly as the bytes appear in the file.
    def _open_legacy(self, allow, allow_suspicious):
        size = os.fstat(self._fh.fileno()).st_size
        window = io.BytesIO(self._fh.read(min(size, _LEGACY_WINDOW)))
        spans = []
        for _ in range(5):
            start = window.tell()
            try:
                for op, _arg, pos in pickletools.genops(window):
                    if op.name == "STOP":
                        break
                else:
                    raise ValueError("no end")
            except Exception:
                raise CheckpointError("old-format checkpoint: the header pickles are damaged, truncated or "
                                      "too large") from None
            spans.append((start, window.tell()))
        raw = window.getvalue()
        parts = [raw[a:b] for a, b in spans]
        reports = [scan_bytes(part, source=f"{self.path}::pickle{i + 1}", allow=allow)
                   for i, part in enumerate(parts)]
        for r in reports:
            self._gate(r, allow_suspicious)
        self.report = reports[3]
        try:
            magic, proto, sysinfo, keys = (_PlainUnpickler(io.BytesIO(parts[i])).load() for i in (0, 1, 2, 4))
            unpickler = _CheckpointUnpickler(io.BytesIO(parts[3]), legacy=True)
            self.root = unpickler.load()
        except CheckpointError:
            raise
        except Exception as exc:
            raise CheckpointError(f"old-format checkpoint was refused: {type(exc).__name__}: {exc}",
                                  self.report, code=2) from exc
        if magic != _LEGACY_MAGIC or proto != 1001:
            raise CheckpointError("old-format checkpoint: wrong magic number or protocol version")
        if not isinstance(sysinfo, dict) or sysinfo.get("little_endian") is not True:
            raise CheckpointError("big-endian checkpoints are not supported")
        if (not isinstance(keys, list) or len(keys) > 10_000_000 or not all(isinstance(k, str) for k in keys)
                or len(set(keys)) != len(keys) or set(keys) != set(unpickler.storages)):
            raise CheckpointError("old-format checkpoint: the storage list does not match the tensors")
        pos = spans[-1][1]
        self._legacy_index = {}
        for key in keys:
            dtype, numel = unpickler.storages[key]
            nbytes = numel * DTYPES[dtype]
            self._fh.seek(pos)
            head = self._fh.read(8)
            if len(head) != 8 or struct.unpack("<q", head)[0] != numel:
                raise CheckpointError(f"old-format checkpoint: storage {key} has the wrong length")
            if pos + 8 + nbytes > size:
                raise CheckpointError(f"old-format checkpoint: storage {key} runs past the end of the file")
            self._legacy_index[key] = pos + 8
            pos += 8 + nbytes
        if pos != size:
            raise CheckpointError("old-format checkpoint: unexpected data after the last storage")

    # ---- reading ---------------------------------------------------------------------------------
    def _read(self, info, limit):
        if info.flag_bits & 0x1:
            raise CheckpointError("encrypted archive members are not supported")
        if info.file_size > limit:
            raise CheckpointError(f"archive member {info.filename!r} is larger than the limit")
        try:
            with self._zip.open(info) as member:
                data = member.read(info.file_size + 1)
        except (RuntimeError, zipfile.BadZipFile, NotImplementedError) as exc:
            raise CheckpointError(f"cannot read archive member: {exc}") from exc
        if len(data) != info.file_size:
            raise CheckpointError(f"archive member {info.filename!r} does not match its declared size")
        return data

    def _storage_bytes(self, ref):
        if ref.key in self._cache:
            self._cache.move_to_end(ref.key)
            return self._cache[ref.key]
        if self.format == "pytorch-legacy":
            nbytes = ref.numel * DTYPES[ref.dtype]
            if nbytes > self.max_bytes:
                raise CheckpointError(f"storage {ref.key} is larger than the limit")
            self._fh.seek(self._legacy_index[ref.key])
            data = self._fh.read(nbytes)
            if len(data) != nbytes:
                raise CheckpointError(f"storage {ref.key} is cut short")
            self._cache[ref.key] = data
            while len(self._cache) > 3:
                self._cache.popitem(last=False)
            return data
        try:
            info = self._zip.getinfo(f"{self._prefix}data/{ref.key}")
        except KeyError:
            raise CheckpointError(f"storage {ref.key} is missing from the archive") from None
        if info.file_size != ref.numel * DTYPES[ref.dtype]:
            raise CheckpointError(f"storage {ref.key} has {info.file_size} bytes, expected {ref.numel * DTYPES[ref.dtype]}")
        data = self._read(info, self.max_bytes)
        self._cache[ref.key] = data
        while len(self._cache) > 3:
            self._cache.popitem(last=False)
        return data

    def validate(self, t):
        """Check that a tensor record stays inside its storage. Returns its element count."""
        n = math.prod(t.shape)
        if n == 0:
            return 0
        last = t.offset + sum((s - 1) * st for s, st in zip(t.shape, t.stride))
        if last >= t.storage.numel:
            raise CheckpointError("a tensor reaches past the end of its storage")
        return n

    def tensor_bytes(self, t):
        n = self.validate(t)
        isz = DTYPES[t.storage.dtype]
        if n == 0:
            return b""
        data = self._storage_bytes(t.storage)
        if is_contiguous(t.shape, t.stride):
            start = t.offset * isz
            return memoryview(data)[start:start + n * isz]      # a view, not a copy
        if n > MAX_GATHER_ELEMENTS:
            raise CheckpointError("a non-contiguous tensor is too large to copy; save it with .contiguous() first")
        out = bytearray()
        for idx in itertools.product(*(range(s) for s in t.shape)):
            pos = (t.offset + sum(i * st for i, st in zip(idx, t.stride))) * isz
            out += data[pos:pos + isz]
        return bytes(out)

    def close(self):
        try:
            self._fh.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
