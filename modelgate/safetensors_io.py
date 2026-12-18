"""A small, dependency-free reader/writer for the safetensors file format.

Format (https://github.com/huggingface/safetensors): 8 bytes little-endian header length N,
then N bytes of UTF-8 JSON (padded with spaces), then the raw tensor bytes. The JSON maps each
tensor name to {"dtype", "shape", "data_offsets": [begin, end]} (offsets relative to the start
of the data area), plus an optional "__metadata__" object of string to string.

The format cannot hold code, which is the point: converting a checkpoint to it removes pickle.
"""
import hashlib
import json
import math
import os
import struct
import tempfile

DTYPES = {  # dtype name -> bytes per element
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E5M2": 1, "F8_E4M3": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4,
    "I64": 8, "U64": 8, "F64": 8,
}
MAX_HEADER = 100_000_000
MAX_NAME = 1024


class SafetensorsError(ValueError):
    pass


def tensor_nbytes(dtype, shape):
    return DTYPES[dtype] * math.prod(shape)


def plan_layout(specs):
    """specs: {name: (dtype, shape)} -> (write order, header entries, total data bytes).

    Tensors are ordered by decreasing element size, then name, like the reference library, so
    every tensor starts on a boundary that suits its dtype.
    """
    for name, (dtype, shape) in specs.items():
        if not isinstance(name, str) or not name or len(name) > MAX_NAME:
            raise SafetensorsError("tensor names must be non-empty strings of at most 1024 characters")
        if dtype not in DTYPES:
            raise SafetensorsError(f"unsupported dtype {dtype!r}")
        if not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape):
            raise SafetensorsError("shape must be a list of non-negative integers")
    order = sorted(specs, key=lambda n: (-DTYPES[specs[n][0]], n))
    entries, offset = {}, 0
    for name in order:
        dtype, shape = specs[name]
        size = tensor_nbytes(dtype, shape)
        entries[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + size]}
        offset += size
    return order, entries, offset


def build_header(entries, metadata=None):
    header = {}
    if metadata:
        if not all(isinstance(k, str) and isinstance(v, str) for k, v in metadata.items()):
            raise SafetensorsError("metadata must map strings to strings")
        header["__metadata__"] = dict(metadata)
    header.update(entries)
    raw = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if len(raw) > MAX_HEADER:
        raise SafetensorsError("header is too large")
    return raw + b" " * (-len(raw) % 8)


def read_header(path):
    """Parse and fully validate a safetensors file. Returns (header, data_start, file_size).

    Raises SafetensorsError unless the offsets are contiguous, sizes match shape and dtype, and
    the data area is exactly as long as the header says.
    """
    size = os.path.getsize(path)
    with open(path, "rb") as fh:
        first = fh.read(8)
        if len(first) != 8:
            raise SafetensorsError("file is too short")
        (n,) = struct.unpack("<Q", first)
        if n > MAX_HEADER or 8 + n > size:
            raise SafetensorsError("header length is invalid")
        raw = fh.read(n)
    try:
        header = json.loads(raw.decode("utf-8"))
    except ValueError as exc:
        raise SafetensorsError(f"header is not valid JSON: {exc}") from exc
    if not isinstance(header, dict) or not raw.lstrip(b" ").startswith(b"{"):
        raise SafetensorsError("header must be a JSON object")
    meta = header.get("__metadata__", {})
    if not isinstance(meta, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in meta.items()):
        raise SafetensorsError("__metadata__ must map strings to strings")
    items = []
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(info, dict) or set(info) != {"dtype", "shape", "data_offsets"}:
            raise SafetensorsError(f"tensor {name!r} has a malformed entry")
        dtype, shape, offs = info["dtype"], info["shape"], info["data_offsets"]
        if dtype not in DTYPES:
            raise SafetensorsError(f"tensor {name!r} has unknown dtype {dtype!r}")
        if not isinstance(shape, list) or not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape):
            raise SafetensorsError(f"tensor {name!r} has an invalid shape")
        if not (isinstance(offs, list) and len(offs) == 2 and all(isinstance(o, int) and not isinstance(o, bool) and o >= 0 for o in offs)):
            raise SafetensorsError(f"tensor {name!r} has invalid data_offsets")
        if offs[1] - offs[0] != tensor_nbytes(dtype, shape):
            raise SafetensorsError(f"tensor {name!r}: data_offsets do not match its shape and dtype")
        items.append((offs[0], offs[1], name))
    items.sort()
    expected = 0
    for begin, end, name in items:
        if begin != expected:
            raise SafetensorsError(f"tensor {name!r}: data is not contiguous (gap or overlap)")
        expected = end
    data_start = 8 + n
    if data_start + expected != size:
        raise SafetensorsError("file length does not match the header")
    return header, data_start, size


def write_safetensors(path, specs, get_bytes, metadata=None, force=False):
    """Write specs {name: (dtype, shape)} to `path`, taking each tensor's bytes from get_bytes(name).

    The file is written to a temporary file next to `path`, read back and verified against
    checksums taken while writing, and only then moved into place. On any failure nothing is left
    behind and an existing file is untouched. Returns (sha256 of the file, total data bytes).
    """
    order, entries, total = plan_layout(specs)
    header = build_header(entries, metadata)
    if os.path.exists(path) and not force:
        raise SafetensorsError(f"{path} already exists (pass force=True to overwrite)")
    directory = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".modelgate-", suffix=".tmp")
    try:
        sums = {}
        with os.fdopen(fd, "wb") as out:
            out.write(struct.pack("<Q", len(header)))
            out.write(header)
            for name in order:
                data = get_bytes(name)
                want = entries[name]["data_offsets"][1] - entries[name]["data_offsets"][0]
                if len(data) != want:
                    raise SafetensorsError(f"tensor {name!r}: produced {len(data)} bytes, expected {want}")
                sums[name] = hashlib.sha256(data).hexdigest()
                out.write(data)
            out.flush()
            os.fsync(out.fileno())
        # Read back and compare, so a bad disk or a bug cannot ship a corrupt file.
        read_back, data_start, _ = read_header(tmp)
        digest = hashlib.sha256()
        with open(tmp, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
            for name in order:
                begin, end = read_back[name]["data_offsets"]
                fh.seek(data_start + begin)
                if hashlib.sha256(fh.read(end - begin)).hexdigest() != sums[name]:
                    raise SafetensorsError(f"read-back check failed for tensor {name!r}")
        os.replace(tmp, path)
        return digest.hexdigest(), total
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
