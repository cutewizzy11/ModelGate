"""Scan-then-load in one step, on the very same bytes.

    obj, report = load_verified("model.pkl")

What it guarantees, and what it does not
----------------------------------------
* The file is read ONCE, into memory, with a size cap. The scan, the optional sha256 check and the
  load all use those same bytes, so the file cannot be swapped between "checked" and "loaded".
* Loading goes through the allow-list unpickler, using the same allow list the scanner used. So
  even if the scanner missed something, a global outside the list still cannot be built.
* Anything that is not clean is refused, with the report attached.
* It does NOT bound CPU time or memory during the load itself (see SECURITY.md). The size cap and the
  scanner's memo-index check cover the known cases; for hostile input, load in a throw-away
  process or container.
* Only plain pickle files are loaded. Containers that need other software (PyTorch zips, .npy)
  are refused with an explanation: scan them with ModelGate and load them with that library's own
  safe mode (for example torch.load(..., weights_only=True), numpy.load(..., allow_pickle=False)).
"""
import hashlib
import hmac
import os

from .safeload import safe_loads
from .scanner import Report, scan_bytes

DEFAULT_MAX_BYTES = 512 * 1024 * 1024


class LoadRefused(Exception):
    """The file was not loaded. `report` holds the scan (it may be None for early refusals)."""

    def __init__(self, message, report=None, code=1):
        super().__init__(message)
        self.report = report
        self.code = code        # 1 = suspicious/other refusal, 2 = unsafe


_CONTAINERS = (
    (b"PK\x03\x04", "a zip container (PyTorch checkpoint?). Scan it with ModelGate, then load it with "
                    "torch.load(path, weights_only=True)"),
    (b"\x93NUMPY", "a NumPy .npy file. Load it with numpy.load(path, allow_pickle=False)"),
    (b"\x1f\x8b", "gzip-compressed data. Decompress it yourself and scan the result"),
    (b"BZh", "bzip2-compressed data. Decompress it yourself and scan the result"),
    (b"\xfd7zXZ", "xz-compressed data. Decompress it yourself and scan the result"),
    (b"\x28\xb5\x2f\xfd", "zstd-compressed data. Decompress it yourself and scan the result"),
)


def _read_capped(path, max_bytes):
    try:
        with open(path, "rb") as fh:
            size = os.fstat(fh.fileno()).st_size
            if size > max_bytes:
                raise LoadRefused(f"file is {size} bytes, over the {max_bytes} byte limit")
            # Read the real size (+1 catches a file that grew while we read). Asking read() for
            # max_bytes + 1 would allocate the whole cap up front, even for a tiny file.
            data = fh.read(min(size, max_bytes) + 1)
    except OSError as exc:
        raise LoadRefused(f"cannot read file: {exc.strerror or exc}") from exc
    if len(data) > max_bytes:
        raise LoadRefused(f"file is over the {max_bytes} byte limit")
    if not data:
        raise LoadRefused("file is empty")
    return data


def verify_bytes(data, source="<bytes>", allow=None, expect_sha256=None, allow_suspicious=False):
    """Scan `data` and return its Report, or raise LoadRefused. Never loads anything."""
    digest = hashlib.sha256(data).hexdigest()
    if expect_sha256 is not None and not hmac.compare_digest(digest, expect_sha256.strip().lower()):
        raise LoadRefused(f"sha256 mismatch: expected {expect_sha256.strip().lower()}, got {digest}")
    for magic, what in _CONTAINERS:
        if data.startswith(magic):
            raise LoadRefused(f"{source} is {what}.")
    report = scan_bytes(data, source=source, allow=allow)
    if report.verdict == "unsafe":
        raise LoadRefused("scan verdict: unsafe", report, code=2)
    if any(f.kind == "memo-bomb" for f in report.findings):
        # A resource trap, not a judgment call: CPython's loader stalls for minutes on it, so
        # allow_suspicious cannot override this.
        raise LoadRefused("scan found a memo-bomb (a huge memo index that stalls the loader); "
                          "this cannot be overridden", report, code=1)
    if report.verdict == "suspicious" and not allow_suspicious:
        raise LoadRefused("scan verdict: suspicious (use allow_suspicious=True only if you have "
                          "reviewed the findings)", report, code=1)
    return report


def load_verified(path, allow=None, max_bytes=DEFAULT_MAX_BYTES, expect_sha256=None,
                  allow_suspicious=False, limits=None):
    """Read, scan and load a pickle file. Returns (object, report) or raises LoadRefused.

    `allow` extends the allow list for BOTH the scan and the load (see parse_allow).
    `expect_sha256` pins the exact file you reviewed or were told to expect.
    `limits` (a modelgate.sandbox.Limits) loads inside a child process with memory, CPU and wall-clock
    limits; see modelgate.sandbox for what that does and does not protect against.
    """
    data = _read_capped(path, max_bytes)
    report = verify_bytes(data, source=str(path), allow=allow, expect_sha256=expect_sha256,
                          allow_suspicious=allow_suspicious)
    if limits is not None:
        from .sandbox import sandboxed_loads
        try:
            return sandboxed_loads(data, allow=allow, limits=limits), report
        except LoadRefused as exc:
            if exc.report is None:
                exc.report = report
            raise
    try:
        obj = safe_loads(data, allow=allow)
    except Exception as exc:                      # blocked global, truncated data, bad opcode...
        raise LoadRefused(f"safe loader refused the file: {type(exc).__name__}: {exc}", report, code=2) from exc
    return obj, report


__all__ = ["load_verified", "verify_bytes", "LoadRefused", "DEFAULT_MAX_BYTES", "Report"]
