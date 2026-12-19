"""Convert a whole model folder (single or sharded PyTorch checkpoint) to safetensors.

A Hugging Face PyTorch model folder is either one `pytorch_model.bin`, or several shards plus an
index, `pytorch_model.bin.index.json`:

    {"metadata": {"total_size": 123}, "weight_map": {"layer.weight": "pytorch_model-00001-of-00002.bin", ...}}

The output uses the matching safetensors layout (`model.safetensors`, or `model-0000N-of-0000M.safetensors`
plus `model.safetensors.index.json`) and a `modelgate-manifest.json` that records the sha256 of every
source shard and output shard.

The index file is untrusted input. It is parsed with a size cap and strict checks; every shard name must
be a plain file name that exists in the folder (no paths, no `..`); each shard must hold exactly the
tensors the index says it holds (which also rules out a tensor appearing in two shards). Every shard then goes through the normal convert path: scanned,
parsed without running anything, validated, written atomically.

Everything is built in a temporary folder next to the destination and only moved into place once every
shard has been converted and checked, so a refused or failed run leaves no partial output.
"""
import json
import os
import re
import shutil
import tempfile

from . import __version__
from .convert import ConvertError, ConvertResult, convert as convert_file
from .safetensors_io import DTYPES, read_header

INDEX_NAME = "pytorch_model.bin.index.json"
SINGLE_NAME = "pytorch_model.bin"
MAX_INDEX_BYTES = 32 * 1024 * 1024
MAX_SHARDS = 100_000
_SHARD_SUFFIXES = (".bin", ".pt", ".pth")


def _plain_name(name, what):
    """A file name that cannot point outside the folder."""
    if (not isinstance(name, str) or not name or len(name) > 255 or name in (".", "..")
            or name != os.path.basename(name) or any(c in name for c in "/\\:\x00")
            or any(ord(c) < 32 for c in name) or name.startswith(".")):
        raise ConvertError(f"the index has an unsafe {what}: {name!r}")
    return name


def _read_index(path):
    try:
        size = os.path.getsize(path)
        if size > MAX_INDEX_BYTES:
            raise ConvertError(f"{os.path.basename(path)} is larger than {MAX_INDEX_BYTES} bytes")
        with open(path, "rb") as fh:
            data = fh.read(size + 1)
        index = json.loads(data.decode("utf-8"))
    except (OSError, ValueError) as exc:
        raise ConvertError(f"cannot read the index: {type(exc).__name__}: {exc}") from exc
    if not isinstance(index, dict) or not isinstance(index.get("weight_map"), dict) or not index["weight_map"]:
        raise ConvertError("the index must be an object with a non-empty weight_map")
    expected = {}                                   # shard file -> set of tensor names
    for tensor, shard in index["weight_map"].items():
        if not isinstance(tensor, str) or not tensor or len(tensor) > 1024:
            raise ConvertError("the index has an invalid tensor name")
        _plain_name(shard, "shard file name")
        if not shard.lower().endswith(_SHARD_SUFFIXES):
            raise ConvertError(f"shard {shard!r} is not a .bin, .pt or .pth file")
        expected.setdefault(shard, set()).add(tensor)
    if len(expected) > MAX_SHARDS:
        raise ConvertError("the index lists too many shards")
    return expected


def _out_name(shard, used):
    stem = re.sub(r"\.(bin|pt|pth)$", "", shard, flags=re.IGNORECASE)
    if stem.startswith("pytorch_model"):
        stem = "model" + stem[len("pytorch_model"):]
    name, n = stem + ".safetensors", 1
    while name.lower() in used:                    # case-insensitive: Windows and macOS folders
        n += 1
        name = f"{stem}-{n}.safetensors"
    used.add(name.lower())
    return name


def _write_json(path, obj):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())


def convert_dir(src, dst, allow=None, allow_suspicious=False, metadata=None, force=False,
                max_bytes=8 << 30, progress=None):
    """Convert the model folder `src` into the folder `dst`. Returns a ConvertResult."""
    src, dst = os.fspath(src), os.fspath(dst)
    if not os.path.isdir(src):
        raise ConvertError(f"{src} is not a folder")
    index_path = os.path.join(src, INDEX_NAME)
    if os.path.isfile(index_path):
        expected = _read_index(index_path)
        sharded = True
        shards = sorted(expected)
    elif os.path.isfile(os.path.join(src, SINGLE_NAME)):
        sharded, expected, shards = False, None, [SINGLE_NAME]
    else:
        raise ConvertError(f"no {INDEX_NAME} or {SINGLE_NAME} in the folder; "
                           "to convert a single checkpoint file, pass that file instead")
    for shard in shards:
        p = os.path.join(src, shard)
        if not os.path.isfile(p):                  # follows symlinks, as Hugging Face cache folders use them
            raise ConvertError(f"shard {shard!r} listed in the index is not a file in the folder")
    if os.path.exists(dst):
        if os.path.isfile(dst):
            raise ConvertError(f"{dst} is a file; the output must be a folder")
        if os.path.samefile(src, dst):
            raise ConvertError("the output folder must not be the input folder")
        if os.listdir(dst) and not force:
            raise ConvertError(f"{dst} is not empty (use --force to overwrite files with the same names)")
    parent = os.path.dirname(os.path.abspath(dst))
    if not os.path.isdir(parent):
        raise ConvertError("the parent of the output folder does not exist")

    tmp = tempfile.mkdtemp(dir=parent, prefix=".modelgate-")
    published = False
    try:
        used, results, weight_map, total_size = set(), [], {}, 0
        skipped, all_names = [], set()
        for i, shard in enumerate(shards, 1):
            out_name = "model.safetensors" if not sharded else _out_name(shard, used)
            if progress:
                progress(i, len(shards), shard)
            try:
                res = convert_file(os.path.join(src, shard), os.path.join(tmp, out_name), allow=allow,
                                   allow_suspicious=allow_suspicious, metadata=metadata, max_bytes=max_bytes)
            except ConvertError as exc:
                raise ConvertError(f"shard {shard!r}: {exc}", exc.report, code=exc.code) from exc
            header, _, _ = read_header(os.path.join(tmp, out_name))
            names = {n for n in header if n != "__metadata__"}
            if sharded:
                if names != expected[shard]:
                    missing, extra = sorted(expected[shard] - names), sorted(names - expected[shard])
                    raise ConvertError(f"shard {shard!r} does not match the index: "
                                       f"{len(missing)} listed tensors missing, {len(extra)} unlisted tensors present")
            all_names |= names
            for n in names:
                weight_map[n] = out_name
                total_size += header[n]["data_offsets"][1] - header[n]["data_offsets"][0]
            skipped += res.skipped
            results.append({"source": shard, "output": out_name, "tensors": res.tensors,
                            "data_bytes": res.data_bytes, "source_sha256": res.source_sha256,
                            "output_sha256": res.output_sha256, "scan": res.scan})
        if sharded:
            _write_json(os.path.join(tmp, "model.safetensors.index.json"),
                        {"metadata": {"total_size": total_size}, "weight_map": dict(sorted(weight_map.items()))})
        _write_json(os.path.join(tmp, "modelgate-manifest.json"),
                    {"converted_by": f"ModelGate {__version__}", "layout": "sharded" if sharded else "single",
                     "files": results})
        _publish(tmp, dst, force)
        published = True
    finally:
        if not published:
            shutil.rmtree(tmp, ignore_errors=True)

    verdicts = {r["scan"] for r in results}
    return ConvertResult(source_format="pytorch-sharded" if sharded else "pytorch-folder",
                         source_sha256=None, output_sha256=None, tensors=len(all_names), data_bytes=total_size,
                         skipped=sorted(set(skipped)), shards=results,
                         scan="suspicious" if "suspicious" in verdicts else "no-issues-found")


def _publish(tmp, dst, force):
    """Move the finished folder into place: shards first, then the index and manifest last."""
    if not os.path.exists(dst):
        os.replace(tmp, dst)
        return
    if not os.listdir(dst):
        os.rmdir(dst)
        os.replace(tmp, dst)
        return
    if not force:                                   # someone filled it in while we worked
        raise ConvertError(f"{dst} is not empty (use --force to overwrite files with the same names)")
    names = sorted(os.listdir(tmp), key=lambda n: (n.endswith(".json"), n))
    for name in names:
        os.replace(os.path.join(tmp, name), os.path.join(dst, name))
    os.rmdir(tmp)
