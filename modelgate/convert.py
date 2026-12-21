"""Convert a pickle-based checkpoint into a safetensors file, safely.

    from modelgate import convert
    result = convert("model.pt", "model.safetensors")

Two kinds of source are supported:
  * PyTorch checkpoints (.pt/.pth/.bin written by torch.save), both the zip format and the older
    pre-zip format: read with modelgate.torchzip, which never imports torch and never runs anything
    from the file.
  * Plain pickle files holding a dict of NumPy arrays: scanned, then loaded through the allow-list
    loader (needs numpy installed). Object-dtype arrays are refused.
Anything else is refused with advice.
"""
import hashlib
import os
import re

from . import __version__
from .safetensors_io import DTYPES, SafetensorsError, write_safetensors
from .torchzip import CheckpointError, TensorRef, TorchCheckpoint
from .verified import LoadRefused, _read_capped, verify_bytes

DEFAULT_MAX_BYTES = 8 << 30
_STATE_KEYS = ("state_dict", "model_state_dict", "model")
_NP_DTYPES = {"float16": "F16", "float32": "F32", "float64": "F64", "int8": "I8", "int16": "I16",
              "int32": "I32", "int64": "I64", "uint8": "U8", "uint16": "U16", "uint32": "U32",
              "uint64": "U64", "bool": "BOOL"}


class ConvertError(LoadRefused):
    """Nothing was written. `.code` is 2 for unsafe input, 1 for other refusals."""


class ConvertResult:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def as_dict(self):
        return dict(self.__dict__)


def _select(root, key, is_tensor):
    """Pick the dict of tensors out of a loaded checkpoint."""
    if key:
        if not isinstance(root, dict) or key not in root:
            raise ConvertError(f"no entry named {key!r} in the checkpoint")
        root = root[key]
    if not isinstance(root, dict):
        raise ConvertError("the checkpoint is not a dictionary of tensors")
    if not key and not any(is_tensor(v) for v in root.values()):
        for k in _STATE_KEYS:
            if isinstance(root.get(k), dict):
                root = root[k]
                break
    tensors = {k: v for k, v in root.items() if is_tensor(v)}
    skipped = [k for k, v in root.items() if not is_tensor(v)]
    for k in tensors:
        if not isinstance(k, str):
            raise ConvertError("tensor names must be strings")
    if not tensors:
        raise ConvertError("no tensors found in the checkpoint")
    return tensors, [str(k) for k in skipped]


def _check_budget(total, max_bytes):
    if total > max_bytes:
        raise ConvertError(f"tensors total {total} bytes, over the {max_bytes} byte limit (raise max_bytes)")


def _from_torch(src, allow, allow_suspicious, key, max_bytes, dst, metadata, force):
    try:
        with TorchCheckpoint(src, allow=allow, allow_suspicious=allow_suspicious, max_bytes=max_bytes) as ck:
            tensors, skipped = _select(ck.root, key, lambda v: isinstance(v, TensorRef))
            specs = {}
            for name, t in tensors.items():
                ck.validate(t)
                specs[name] = (t.storage.dtype, list(t.shape))
            _check_budget(sum(DTYPES[d] * _prod(s) for d, s in specs.values()), max_bytes)
            meta = {"format": "pt", "converted_by": f"ModelGate {__version__}", "source_sha256": ck.sha256}
            meta.update(metadata or {})
            digest, total = write_safetensors(dst, specs, lambda n: ck.tensor_bytes(tensors[n]), meta, force)
            return ConvertResult(source_format=ck.format, source_sha256=ck.sha256, output_sha256=digest,
                                 tensors=len(specs), data_bytes=total, skipped=skipped,
                                 scan=ck.report.verdict)
    except CheckpointError as exc:
        raise ConvertError(str(exc), exc.report, code=exc.code) from exc


def _prod(shape):
    n = 1
    for d in shape:
        n *= d
    return n


def _from_numpy_pickle(src, allow, allow_suspicious, key, max_bytes, dst, metadata, force, limits=None):
    try:
        import numpy as np
    except ImportError:
        raise ConvertError("converting a plain pickle needs numpy (pip install numpy)") from None
    from .safeload import safe_loads
    data = _read_capped(src, max_bytes)
    sha = hashlib.sha256(data).hexdigest()
    report = verify_bytes(data, source=str(src), allow=allow, allow_suspicious=allow_suspicious)
    try:
        if limits is not None:
            from .sandbox import sandboxed_loads
            root = sandboxed_loads(data, allow=allow, limits=limits)
        else:
            root = safe_loads(data, allow=allow)
    except LoadRefused:
        raise
    except Exception as exc:
        raise ConvertError(f"safe loader refused the file: {type(exc).__name__}: {exc}", report, code=2) from exc
    tensors, skipped = _select(root, key, lambda v: isinstance(v, np.ndarray))
    arrays = {}
    for name, arr in tensors.items():
        dt = _NP_DTYPES.get(arr.dtype.name)
        if dt is None or arr.dtype.hasobject:
            raise ConvertError(f"tensor {name!r} has unsupported dtype {arr.dtype}")
        arrays[name] = (dt, np.ascontiguousarray(arr.astype(arr.dtype.newbyteorder("<"), copy=False)))
    specs = {n: (dt, list(a.shape)) for n, (dt, a) in arrays.items()}
    _check_budget(sum(DTYPES[d] * _prod(s) for d, s in specs.values()), max_bytes)
    meta = {"format": "np", "converted_by": f"ModelGate {__version__}", "source_sha256": sha}
    meta.update(metadata or {})
    digest, total = write_safetensors(dst, specs, lambda n: arrays[n][1].tobytes(), meta, force)
    return ConvertResult(source_format="numpy-pickle", source_sha256=sha, output_sha256=digest,
                         tensors=len(specs), data_bytes=total, skipped=skipped, scan=report.verdict)


def convert(src, dst, allow=None, allow_suspicious=False, key=None, metadata=None, force=False,
            max_bytes=DEFAULT_MAX_BYTES, limits=None):
    """Convert `src` to a safetensors file at `dst`. Returns a ConvertResult or raises ConvertError.

    `limits` (modelgate.sandbox.Limits) applies only to plain pickles, the one input that is unpickled;
    PyTorch checkpoints and folders are never unpickled with real classes.
    """
    src, dst = os.fspath(src), os.fspath(dst)
    if os.path.isdir(src):                       # a whole model folder, possibly sharded
        if key:
            raise ConvertError("--key does not apply to a folder")
        from .shards import convert_dir
        return convert_dir(src, dst, allow=allow, allow_suspicious=allow_suspicious, metadata=metadata,
                           force=force, max_bytes=max_bytes)
    if not os.path.isfile(src):
        raise ConvertError(f"cannot read {src}: not a file")
    if os.path.exists(dst) and os.path.samefile(src, dst):
        raise ConvertError("the output must not be the input file")
    if os.path.exists(dst) and not force:
        raise ConvertError(f"{dst} already exists (use --force to overwrite)")
    if not os.path.isdir(os.path.dirname(os.path.abspath(dst))):
        raise ConvertError("the output folder does not exist")
    for k, v in (metadata or {}).items():
        if not (isinstance(k, str) and isinstance(v, str)) or k == "__metadata__":
            raise ConvertError("metadata must be string keys and string values")
    with open(src, "rb") as fh:
        head = fh.read(8)
    try:
        if head.startswith(b"PK\x03\x04") or head.startswith(b"\x80\x02\x8a\x0a\x6c\xfc\x9c"):
            return _from_torch(src, allow, allow_suspicious, key, max_bytes, dst, metadata, force)
        if head.startswith(b"\x93NUMPY") or head[:2] == b"\x1f\x8b":
            raise ConvertError("this looks like .npy or compressed data; load it with numpy yourself and use safetensors.numpy.save_file")
        return _from_numpy_pickle(src, allow, allow_suspicious, key, max_bytes, dst, metadata, force, limits)
    except LoadRefused as exc:
        if isinstance(exc, ConvertError):
            raise
        raise ConvertError(str(exc), exc.report, code=exc.code) from exc
    except SafetensorsError as exc:
        raise ConvertError(str(exc)) from exc


def parse_metadata(items):
    out = {}
    for item in items or ():
        k, sep, v = item.partition("=")
        if not sep or not k or not re.fullmatch(r"[A-Za-z0-9_.\-]{1,64}", k):
            raise ValueError(f"bad --metadata {item!r}; expected KEY=VALUE with a simple key")
        out[k] = v
    return out
