"""Static pickle scanner. It never unpickles anything.

It walks the opcode stream with pickletools and runs a small stack simulation, so the
targets of STACK_GLOBAL are recovered even when the strings are memoised and fetched back
later (MEMOIZE / BINGET / DUP), not only when they sit next to the opcode.

Design rules
  * Default deny: an import that is not on the allow list is at least "suspicious".
  * Fail closed: anything the scanner cannot parse or resolve is reported, never ignored.
  * Never "safe": the best verdict is "no-issues-found" (nothing matched the policy).
"""
import ast
import hashlib
import io
import mmap
import os
import pickletools
import re
import struct
import zipfile
from dataclasses import dataclass, field

from .policy import classify, normalise

MARK = object()
UNKNOWN = object()

_PUT = {"PUT", "BINPUT", "LONG_BINPUT"}
MAX_MEMO_INDEX = 16_000_000   # a pointer table of this size is ~128 MB
_GET = {"GET", "BINGET", "LONG_BINGET"}
_STR_PUSH = {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE",
             "STRING", "BINSTRING", "SHORT_BINSTRING"}
_CALLS = {"REDUCE", "NEWOBJ", "NEWOBJ_EX"}
_EXT = {"EXT1", "EXT2", "EXT4"}
_BYTES_PUSH = {"BINBYTES", "SHORT_BINBYTES", "BINBYTES8", "BYTEARRAY8"}
_TUPLES = {"EMPTY_TUPLE", "TUPLE1", "TUPLE2", "TUPLE3", "TUPLE"}
_KEEPS_TARGET = {"BUILD", "APPEND", "APPENDS", "SETITEM", "SETITEMS", "ADDITEMS"}  # leave the object on the stack
# pickle never calls these with a lone string, bytes or another call's result as the first argument.
_CONTAINERS = {("collections", "OrderedDict"), ("collections", "Counter"), ("collections", "deque"),
               ("builtins", "dict"), ("builtins", "list"), ("builtins", "tuple"), ("builtins", "set"),
               ("builtins", "frozenset")}
_RANK = {"ok": 0, "info": 0, "suspicious": 1, "dangerous": 2}

_COMPRESSED = {b"\x1f\x8b": "gzip", b"BZh": "bzip2", b"\xfd7zXZ": "xz", b"\x28\xb5\x2f\xfd": "zstd"}
DEFAULT_MAX_MEMBER = 1 << 30  # 1 GiB cap on any single archive member read into memory


@dataclass
class Finding:
    severity: str          # dangerous | suspicious | info
    kind: str              # import | dynamic-import | extension-ref | parse-error | trailing-data | ...
    detail: str
    offset: int = 0
    called: bool = False

    def as_dict(self):
        return dict(self.__dict__)


@dataclass
class Report:
    source: str = ""
    sha256: str = ""
    opcodes: int = 0
    pickles: int = 0
    findings: list = field(default_factory=list)
    imports: dict = field(default_factory=dict)      # (module, name) -> None, in order of appearance

    @property
    def verdict(self):
        worst = max((_RANK.get(f.severity, 0) for f in self.findings), default=0)
        return {2: "unsafe", 1: "suspicious", 0: "no-issues-found"}[worst]

    def as_dict(self):
        return {"source": self.source, "sha256": self.sha256, "verdict": self.verdict,
                "pickles": self.pickles, "opcodes": self.opcodes,
                "findings": [f.as_dict() for f in self.findings]}


def _text(value):
    return value.decode("latin-1") if isinstance(value, bytes) else value


def _build_opinfo():
    """Per-opcode stack facts, computed once instead of on every opcode."""
    info = {}
    for op in pickletools.opcodes:
        before = [t.name for t in op.stack_before]
        after = [t.name for t in op.stack_after]
        has_slice = "stackslice" in before
        # For opcodes that take everything above a MARK, n_fixed counts the items popped from BELOW the mark
        # (the list, dict or set being filled). Counting one too many once let a pickle hide its real import.
        n_fixed = before.index("mark") if has_slice else 0
        info[op.name] = (len(before), len(after), has_slice, n_fixed)
    return info


_OPINFO = _build_opinfo()


class _Capped:
    """Read-only wrapper that never lets a declared length exceed the bytes that remain.

    pickletools passes attacker-chosen lengths (up to 2**63) straight to file.read(n), and a
    buffered file may allocate n bytes before noticing the file is short. Capping the request
    to the real remaining size turns that into an ordinary 'pickle exhausted' parse error.
    """

    def __init__(self, f, size):
        self._f, self._size = f, size

    def read(self, n=-1):
        remaining = max(self._size - self._f.tell(), 0)
        return self._f.read(remaining if n is None or n < 0 else min(n, remaining))

    def readline(self, limit=-1):
        # No real module or global name is anywhere near 1 MiB; a longer 'line' is hostile.
        # A truncated line has no newline, which pickletools reports as a parse error.
        # (Works for mmap objects too, whose own readline() takes no size limit.)
        cap = 1 << 20 if limit is None or limit < 0 else min(limit, 1 << 20)
        pos = self._f.tell()
        end = min(pos + cap, self._size)
        step, out = 512, b""
        while pos + len(out) < end:
            chunk = self._f.read(min(step, end - pos - len(out)))
            if not chunk:
                break
            i = chunk.find(b"\n")
            if i >= 0:
                out += chunk[:i + 1]
                break
            out += chunk
            step *= 2
        self._f.seek(pos + len(out))
        return out

    def tell(self):
        return self._f.tell()

    def seek(self, *a):
        return self._f.seek(*a)


_CODE_STRING_MAX = 64 * 1024
_CODE_CALLS = {"open", "exec", "eval", "compile", "__import__", "input"}
_CODE_MODULES = {"os", "sys", "subprocess", "socket", "shutil", "ctypes", "urllib", "requests", "http", "pty"}


def _looks_like_code(text):
    """True if a string constant is Python source that imports something or calls open/exec/os/socket...

    A pickle has no reason to carry source code. ShadowPickle's "overwritten module" files pass such a
    string to an allow-listed class (collections.OrderedDict) and rely on the victim's environment to
    run it, which no opcode analysis can see. The text is only parsed, never run.
    """
    if len(text) < 8 or len(text) > _CODE_STRING_MAX or not (any(c in text for c in "(\n=") or "import" in text):
        return False
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False
    try:
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                return True
            if isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Name) and fn.id in _CODE_CALLS:
                    return True
                if isinstance(fn, ast.Attribute):
                    base = fn
                    while isinstance(base, ast.Attribute):
                        base = base.value
                    if isinstance(base, ast.Name) and base.id in _CODE_MODULES:
                        return True
    except RecursionError:
        return True
    return False


class _Value:
    """What the stack simulation remembers about a value that is not a string or a global."""
    __slots__ = ("kind", "first")

    def __init__(self, kind, first=None):
        self.kind, self.first = kind, first          # kind: "tuple" | "bytes" | "result"


def _odd_argument(callee, first):
    """A finding detail if an allow-listed container is handed something pickle would never give it."""
    if not (isinstance(callee, tuple) and len(callee) == 4 and (callee[1], callee[2]) in _CONTAINERS):
        return None
    if isinstance(first, str):
        got = "a string"
    elif isinstance(first, _Value) and first.kind in ("bytes", "result"):
        got = "bytes" if first.kind == "bytes" else "the result of another call"
    else:
        return None
    return (f"{callee[1]}.{callee[2]} is called with {got}; pickle never does that, so the file may rely on "
            f"the name being replaced by something that runs it")


def _mark_called(callee):
    if isinstance(callee, tuple) and callee and callee[0] == "G" and callee[3] is not None:
        callee[3].called = True


# When pickletools cannot parse a stream, the real C unpickler sometimes still can: for example it
# reads the text integer b"I3\x00\n" as 3 (its parser stops at the NUL) while Python's int() in
# pickletools rejects it. An attacker can use that to put a malicious import after a spot the
# scanner cannot parse. So on a parse failure we do not just stop: we look at the raw bytes
# that follow for imports and for tell-tale module names.
_GLOBAL_RE = re.compile(rb"c([^\n\x00]{1,200})\n([^\n\x00]{1,200})\n")
_RISKY_NAMES = ("posix", "os", "subprocess", "importlib", "__import__", "shutil", "runpy", "ctypes",
                "socket", "system", "popen", "getoutput", "check_output", "eval", "exec", "compile",
                "startfile")


def _token_regex():
    """Match a risky name only in the exact forms a pickle uses to carry a string.

    A bare b'eval' would false-positive on random data; the same four letters preceded by
    SHORT_BINUNICODE + length, or wrapped in newlines or quotes, are far less likely by chance.
    """
    alts = []
    for n in _RISKY_NAMES:
        b = n.encode()
        alts += [b"\x8c" + bytes([len(b)]) + b,                 # SHORT_BINUNICODE
                 b"X" + struct.pack("<I", len(b)) + b,          # BINUNICODE
                 b"\n" + b + b"\n",                             # newline-delimited (GLOBAL, UNICODE)
                 b"'" + b + b"'",                               # STRING
                 b"V" + b + b"\n"]                              # UNICODE
    return re.compile(b"|".join(re.escape(a) for a in alts))


_TOKEN_RE = _token_regex()
_PROBE_WINDOW = 1 << 20
_PROBE_MAX_IMPORTS = 25


def _probe_unparsed(f, start, allow):
    f.seek(start)
    data = f.read(_PROBE_WINDOW)
    out = []
    for m in _GLOBAL_RE.finditer(data):
        if len(out) >= _PROBE_MAX_IMPORTS:
            break
        module = m.group(1).decode("utf-8", "surrogateescape")
        attr = m.group(2).decode("utf-8", "surrogateescape")
        module, attr = normalise(module, attr)
        sev, why = classify(module, attr, allow)
        if sev != "ok":
            out.append(Finding(sev, "import-in-unparsed-data", f"{module}.{attr}: {why}", start + m.start()))
    seen = set()
    for m in _TOKEN_RE.finditer(data):
        text = m.group(0).strip(b"\n'V").lstrip(b"\x8cX")      # cosmetic: show the name
        text = re.sub(rb"^[\x00-\x20]+", b"", text).decode("latin-1")
        if text in seen:
            continue
        seen.add(text)
        out.append(Finding("dangerous", "risky-token-in-unparsed-data",
                           f"unparseable pickle data mentions {text!r}", start + m.start()))
        if len(seen) >= _PROBE_MAX_IMPORTS:
            break
    return out


def _scan_one(f, allow, imports):
    """Scan one pickle from seekable binary file f.

    Returns (ok, findings, opcode_count, resume_offset). On failure resume_offset is where the
    last well-formed opcode began, so the caller can probe the bytes from there.
    """
    findings, stack, memo = [], [], {}
    proto, ops, last_pos = 0, 0, f.tell()

    def pop():
        return stack.pop() if stack else UNKNOWN

    def check_call(callee, first, offset):
        why = _odd_argument(callee, first)
        if why:
            findings.append(Finding("suspicious", "argument-type", why, offset))

    def record(module, name, offset):
        module, name = normalise(module, name, proto)
        imports[module, name] = None
        sev, why = classify(module, name, allow)
        fnd = None
        if sev != "ok":
            fnd = Finding(sev, "import", f"{module}.{name}: {why}", offset)
            findings.append(fnd)
        return ("G", module, name, fnd)

    try:
        for op, arg, pos in pickletools.genops(f):
            ops += 1
            last_pos = pos
            name = op.name

            if name == "PROTO":
                proto = arg
                continue
            if name == "MARK":
                stack.append(MARK)
                continue
            if name in _PUT:
                if arg > MAX_MEMO_INDEX:
                    # CPython sizes its memo table from this index: a ~35 byte pickle can make the
                    # real loader allocate gigabytes and stall for minutes. No real model does this.
                    findings.append(Finding(
                        "suspicious", "memo-bomb",
                        f"memo index {arg} is absurdly large; loading this could exhaust memory", pos))
                memo[arg] = stack[-1] if stack else UNKNOWN
                continue
            if name == "MEMOIZE":
                memo[len(memo)] = stack[-1] if stack else UNKNOWN
                continue
            if name in _GET:
                stack.append(memo.get(arg, UNKNOWN))
                continue
            if name == "DUP":
                stack.append(stack[-1] if stack else UNKNOWN)
                continue

            if name in ("GLOBAL", "INST"):
                # Re-read the two lines from the raw bytes. pickletools joins them with a space
                # (ambiguous) and applies backslash escapes that the real unpickler does not.
                end = f.tell()
                f.seek(pos + 1)
                mod_raw, name_raw = f.readline(), f.readline()
                f.seek(end)
                module = mod_raw.rstrip(b"\n").decode("utf-8", "surrogateescape")
                attr = name_raw.rstrip(b"\n").decode("utf-8", "surrogateescape")
                g = record(module, attr, pos)
                if name == "INST":
                    args = []
                    while stack:
                        item = stack.pop()
                        if item is MARK:
                            break
                        args.append(item)
                    if g[3] is not None:
                        g[3].called = True
                    if args:
                        check_call(g, args[-1], pos)
                    stack.append(_Value("result"))
                else:
                    stack.append(g)
                continue

            if name == "STACK_GLOBAL":
                attr, module = pop(), pop()
                if isinstance(module, str) and isinstance(attr, str):
                    stack.append(record(module, attr, pos))
                else:
                    findings.append(Finding(
                        "suspicious", "dynamic-import",
                        "STACK_GLOBAL target could not be resolved statically", pos))
                    stack.append(UNKNOWN)
                continue

            if name in _EXT:
                findings.append(Finding(
                    "suspicious", "extension-ref",
                    f"{name} {arg}: extension-registry code hides the import target", pos))

            n_before, n_after, has_slice, n_fixed = _OPINFO[name]
            popped, target = [], UNKNOWN                 # popped[0] is what was on top
            if has_slice:
                while stack:
                    item = stack.pop()
                    if item is MARK:
                        break
                    popped.append(item)
                for _ in range(n_fixed):
                    target = pop()
                if name == "OBJ" and popped:             # MARK class arg... OBJ
                    _mark_called(popped[-1])
                    if len(popped) > 1:
                        check_call(popped[-1], popped[-2], pos)
            elif n_before:
                popped = [pop() for _ in range(n_before)]
                target = popped[-1]
                if name in _CALLS:
                    _mark_called(popped[-1])
                    args = popped[1] if name == "NEWOBJ_EX" else popped[0]
                    if isinstance(args, _Value) and args.kind == "tuple":
                        check_call(popped[-1], args.first, pos)
            if n_after:
                if name in _STR_PUSH:
                    text = _text(arg)
                    if isinstance(text, str) and _looks_like_code(text):
                        findings.append(Finding("suspicious", "embedded-code",
                                                "a string constant is Python source (imports or calls open/exec/os/...)",
                                                pos))
                    stack.append(text)
                elif name in _TUPLES:
                    stack.append(_Value("tuple", popped[-1] if popped else None))
                elif name in _BYTES_PUSH:
                    stack.append(_Value("bytes"))
                elif name in _CALLS or name == "OBJ":
                    stack.append(_Value("result"))
                elif name in _KEEPS_TARGET:
                    stack.append(target)
                else:
                    stack.extend([UNKNOWN] * n_after)
    except Exception as exc:  # truncated or corrupt: the real loader would fail too
        findings.append(Finding("suspicious", "parse-error", f"{type(exc).__name__}: {exc}", f.tell()))
        return False, findings, ops, last_pos
    return True, findings, ops, f.tell()


def _scan_stream(f, report, allow):
    """Scan consecutive pickles from f (legacy torch files hold several)."""
    first = True
    while True:
        start = f.tell()
        if not f.read(1):
            break
        f.seek(start)
        imports = {}
        ok, findings, ops, resume = _scan_one(f, allow, imports)
        if ok or first:                                  # junk after a valid pickle is never executed
            report.imports.update(imports)
        report.opcodes += ops
        if ok:
            report.pickles += 1
            report.findings.extend(findings)
            first = False
            continue
        probed = _probe_unparsed(f, resume, allow)
        if first:
            # The very first pickle is unreadable: report everything and stop. Scanning on
            # from the middle of a broken stream would only produce noise (and burn time).
            report.findings.extend(findings)
            report.findings.extend(probed)
        else:
            # Junk after a valid pickle is never executed by pickle.load (it stops at STOP).
            # Keep only dangerous hits from it, drop the noise.
            report.findings.extend(x for x in findings + probed if x.severity == "dangerous")
            report.findings.append(Finding(
                "info", "trailing-data", f"unparsed data after the last pickle, from offset {start}", start))
        break


def scan_bytes(data: bytes, source: str = "<bytes>", allow=None) -> Report:
    report = Report(source=source, sha256=hashlib.sha256(data).hexdigest())
    _scan_stream(_Capped(io.BytesIO(data), len(data)), report, allow)
    return report


_PICKLE_HEAD = {bytes([0x80, p]) for p in (2, 3, 4, 5)}


def _scan_npy(f, source, allow):
    """A .npy file only contains a pickle when its dtype is 'object'."""
    r = Report(source=source)
    try:
        if f.read(6) != b"\x93NUMPY":
            raise ValueError("bad npy magic")
        major = f.read(2)[0]
        hl = struct.unpack("<H", f.read(2))[0] if major == 1 else struct.unpack("<I", f.read(4))[0]
        if hl > (1 << 16):
            raise ValueError(f"npy header of {hl} bytes is too large")
        header = ast.literal_eval(f.read(hl).decode("utf-8" if major >= 3 else "latin-1").strip())
        descr = repr(header.get("descr", "")) if isinstance(header, dict) else ""
        is_object = bool(re.search(r"'[|<>=]?O\d*'", descr))
    except Exception as exc:
        r.findings.append(Finding("suspicious", "parse-error", f"npy header: {type(exc).__name__}: {exc}"))
        return r
    if is_object:
        _scan_stream(f, r, allow)
    else:
        r.findings.append(Finding("info", "npy-no-object", "numeric .npy: contains no pickle"))
    return r


def _scan_zip(fh, path, allow, max_member):
    reports = []
    with zipfile.ZipFile(fh) as z:
        for info in z.infolist():  # infolist() includes duplicate names; scan every one
            src = f"{path}::{info.filename}"
            lower = info.filename.lower()
            is_pkl = lower.endswith((".pkl", ".pickle"))
            is_npy = lower.endswith(".npy")
            if info.flag_bits & 0x1 and (is_pkl or is_npy):
                r = Report(source=src)
                r.findings.append(Finding("suspicious", "encrypted-member", "encrypted member cannot be scanned"))
                reports.append(r)
                continue
            if not (is_pkl or is_npy):
                with z.open(info) as zf:
                    head = zf.read(2)
                if head in _PICKLE_HEAD:
                    r = Report(source=src)
                    r.findings.append(Finding("info", "possible-pickle", "member looks like a pickle but has no .pkl name; not scanned"))
                    reports.append(r)
                continue
            with z.open(info) as zf:
                data = zf.read(max_member + 1)
            if len(data) > max_member:
                r = Report(source=src)
                r.findings.append(Finding("suspicious", "too-large", f"member exceeds {max_member} bytes; not scanned"))
                reports.append(r)
            elif is_pkl:
                reports.append(scan_bytes(data, src, allow))
            else:
                r = _scan_npy(_Capped(io.BytesIO(data), len(data)), src, allow)
                r.sha256 = hashlib.sha256(data).hexdigest()
                reports.append(r)
    if not reports:
        r = Report(source=str(path))
        r.findings.append(Finding("info", "no-pickle", "archive has no pickle members"))
        reports.append(r)
    return reports


def _sha256_handle(fh):
    fh.seek(0)
    h = hashlib.sha256()
    for chunk in iter(lambda: fh.read(1 << 20), b""):
        h.update(chunk)
    fh.seek(0)
    return h.hexdigest()


def _changed(path, sha):
    """True if what `path` names no longer has the bytes that were hashed (rewritten or replaced)."""
    with open(path, "rb") as fh:
        return _sha256_handle(fh) != sha


def _is_lfs_pointer(path):
    """True for a genuine Git LFS pointer: under 1 KiB, and 'version https://git-lfs...' then 'oid sha256:' lines."""
    try:
        if os.path.getsize(path) > 1024:
            return False
        with open(path, "rb") as fh:
            text = fh.read(1025)
    except OSError:
        return False
    return (text.startswith(b"version https://git-lfs.github.com/spec/v1\n")
            and b"\noid sha256:" in text and text.rstrip().rsplit(b"\n", 1)[-1].startswith(b"size "))


def _explain_safetensors(path, report):
    """A strictly valid safetensors file is not a pickle, so its 'parse-error' is not a finding.

    The pickle scan has already run. Only the parse-error is replaced; anything else the scan found
    (a dangerous global, say) is kept, so a file that is both is still reported.
    """
    if not any(f.kind == "parse-error" for f in report.findings):
        return
    if _is_lfs_pointer(path):
        # a validated pointer is a few lines of text that cannot be loaded as a pickle, so the
        # heuristic probe's matches on its URL and hash are noise too
        report.findings[:] = []
        report.findings.append(Finding("info", "git-lfs-pointer",
                                       "Git LFS pointer (a few lines of text), not the model; fetch the real file and scan that"))
        return
    from .safetensors_io import SafetensorsError, read_header
    try:
        read_header(path)
    except (SafetensorsError, OSError, ValueError):
        return
    report.findings[:] = [f for f in report.findings if f.kind != "parse-error"]
    report.findings.append(Finding("info", "safetensors", "valid safetensors file; it holds tensors and no pickle"))


def _scan_open(fh, path, sha, allow, max_member):
    is_zip = zipfile.is_zipfile(fh)
    fh.seek(0)
    if is_zip:
        reports = _scan_zip(fh, path, allow, max_member)
        for r in reports:
            r.sha256 = r.sha256 or sha
        return reports
    head = fh.read(8)
    fh.seek(0)
    report = Report(source=path, sha256=sha)
    for magic, label in _COMPRESSED.items():
        if head.startswith(magic):
            report.findings.append(Finding(
                "suspicious", "compressed-container", f"{label}-compressed file; decompress and scan the contents"))
            return [report]
    size = os.fstat(fh.fileno()).st_size
    if size == 0:
        report.findings.append(Finding("info", "empty-file", "file is empty; no pickle to scan"))
        return [report]
    # mmap: streamed by the OS page cache (no whole-file read), and without the
    # per-opcode tell() system call that pickletools would make on a real file object.
    with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        f = _Capped(mm, size)
        if head.startswith(b"\x93NUMPY"):
            r = _scan_npy(f, path, allow)
            r.sha256 = sha
            return [r]
        _scan_stream(f, report, allow)
    _explain_safetensors(path, report)
    return [report]


def scan_file(path, allow=None, max_member=DEFAULT_MAX_MEMBER):
    """Scan a pickle, a PyTorch/NumPy zip, or a .npy file. Never raises on bad input.

    The file is opened once and hashed and scanned through that handle, then checked again, so the
    sha256 in the report describes the bytes that were scanned.
    """
    path = os.fspath(path)
    try:
        with open(path, "rb") as fh:
            sha = _sha256_handle(fh)
            reports = _scan_open(fh, path, sha, allow, max_member)
            if _changed(path, sha):
                reports[0].findings.append(Finding(
                    "suspicious", "changed-during-scan",
                    "the file was modified or replaced while it was being scanned; scan it again"))
        return reports
    except Exception as exc:
        r = Report(source=path)
        r.findings.append(Finding("suspicious", "io-error", f"{type(exc).__name__}: {exc}"))
        return [r]
