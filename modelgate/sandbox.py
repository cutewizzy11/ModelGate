"""Load a pickle inside a resource-limited child process.

The allow-list unpickler stops code execution, but not denial of service: a few hundred megabytes of
perfectly legal pickle can still ask for gigabytes of memory or minutes of CPU. This module runs the
unpickling in a separate process with hard limits, so a hostile or merely huge file can only take down
that child.

How it works
  1. The parent has already scanned the bytes (verified.verify_bytes). It starts a child Python in
     isolated mode (-I) with a scrubbed environment and an empty working folder.
  2. Limits: memory and CPU time, set by the child on itself before it reads any input (Linux, macOS),
     or by a Windows job object the parent attaches before it sends any input. A wall-clock limit is
     enforced by the parent, which kills the child (and anything it started) when it runs over.
  3. The child unpickles with the same allow-list unpickler, then pickles the result again with the
     standard pickler and writes those bytes back (capped in size). While it does, file writes, reads
     outside Python's import folders, the network, new processes and native library loading are
     blocked (guard.py), and any attempt refuses the load.
  4. The parent scans the returned bytes, refuses anything that is not clean, and unpickles them with
     the allow-list unpickler. The parent therefore never sees bytes the hostile file controls, only
     bytes a pickler wrote from objects of allow-listed classes.

What it does NOT do: the blocking is a Python audit hook, not an operating-system sandbox, so it is
defence in depth against an allow-listed class being misused, not against arbitrary native code. Memory
limits are not enforced on macOS (the OS ignores RLIMIT_AS); CPU and wall-clock limits are.

The result must be picklable: a result nested deeper than Python's recursion limit, or holding objects
that cannot be pickled, is refused by the sandboxed path even though an in-process load would work.
"""
import io
import json
import os
import pickle
import struct
import subprocess
import sys
import tempfile
import time

from .guard import Guard
from .policy import ALLOWED
from .safeload import RestrictedUnpickler
from .scanner import scan_bytes
from .verified import LoadRefused

MIB = 1024 * 1024
_HEADER = struct.Struct(">Q")


class Limits:
    """Resource limits for a sandboxed load. All three are hard limits."""

    def __init__(self, memory_mb=1024, cpu_seconds=30, wall_seconds=60, max_output_mb=256):
        if not (64 <= memory_mb <= 1 << 20):
            raise ValueError("memory_mb must be between 64 and 1048576")
        if not (1 <= cpu_seconds <= 86400 and 1 <= wall_seconds <= 86400):
            raise ValueError("cpu_seconds and wall_seconds must be between 1 and 86400")
        if not (1 <= max_output_mb <= 1 << 20):
            raise ValueError("max_output_mb must be between 1 and 1048576")
        self.memory_mb, self.cpu_seconds = int(memory_mb), int(cpu_seconds)
        self.wall_seconds, self.max_output_mb = float(wall_seconds), int(max_output_mb)

    def describe(self):
        return f"{self.memory_mb} MiB memory, {self.cpu_seconds} s CPU, {self.wall_seconds:g} s wall clock"


# ---- child -------------------------------------------------------------------------------------
# The child runs this code. It is a module constant so tests can replace it with a misbehaving child.
_CHILD_CODE = (
    "import sys; sys.path.insert(0, sys.argv[1]); "
    "import modelgate.sandbox as s; s._child_main(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))"
)


def _apply_self_limits(memory_bytes, cpu_seconds):
    """Linux and macOS: the child limits itself before reading anything from the parent."""
    try:
        import resource
    except ImportError:                              # Windows: the parent attaches a job object instead
        return
    for name, soft, hard in (("RLIMIT_AS", memory_bytes, memory_bytes),
                             ("RLIMIT_CPU", cpu_seconds, cpu_seconds + 1),
                             ("RLIMIT_CORE", 0, 0), ("RLIMIT_NOFILE", 64, 64)):
        if hasattr(resource, name):
            try:
                resource.setrlimit(getattr(resource, name), (soft, hard))
            except (ValueError, OSError):            # e.g. macOS refuses RLIMIT_AS; keep the others
                pass


def _read_exact(stream, n):
    data = stream.read(n)
    if len(data) != n:
        raise EOFError("short read from parent")
    return data


class _ChildUnpickler(RestrictedUnpickler):
    def __init__(self, file, guard, **kw):
        super().__init__(file, **kw)
        self._guard = guard

    def find_class(self, module, name):
        self._guard.importing += 1                   # importing an allow-listed module may read and load
        try:
            return super().find_class(module, name)
        finally:
            self._guard.importing -= 1


def _child_main(memory_bytes, cpu_seconds, max_output):
    out = sys.stdout.buffer
    sys.stdout = open(os.devnull, "w")               # nothing may write to the result pipe by accident
    _apply_self_limits(memory_bytes, cpu_seconds)
    stdin = sys.stdin.buffer
    status, body = b"E", b"sandbox protocol error"
    guard = None
    try:
        (n,) = _HEADER.unpack(_read_exact(stdin, _HEADER.size))
        config = json.loads(_read_exact(stdin, n).decode("utf-8"))
        payload = stdin.read()
        allow = config["allow"]
        table = ALLOWED if allow is None else {m: set(names) for m, names in allow.items()}
        # the folder holding the package was added to sys.path only to import it; keep it unreadable
        guard = Guard(exclude=[sys.argv[1]])
        guard.install()
        obj = _ChildUnpickler(io.BytesIO(payload), guard, allow=table).load()
        del payload
        result = pickle.dumps(obj, protocol=4)
        if len(result) > max_output:
            status, body = b"L", b""
        else:
            status, body = b"O", result
    except MemoryError:
        status, body = b"M", b""
    except BaseException as exc:                     # blocked global, truncated data, recursion, ...
        status, body = b"E", f"{type(exc).__name__}: {exc}".encode("utf-8", "replace")[:500]
    if guard and guard.violation:                    # whatever happened next, say what was attempted
        status, body = b"B", guard.violation.encode("utf-8", "replace")[:500]
    try:
        out.write(status + body)
        out.flush()
    except OSError:
        pass
    sys.stdout.close()
    os._exit(0)                                      # skip interpreter teardown of a possibly huge object graph


# ---- Windows job object ------------------------------------------------------------------------
class _WindowsJob:
    """A job object that caps memory and CPU time and kills everything in it when closed."""

    def __init__(self, limits):
        import ctypes
        from ctypes import wintypes
        self.k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32 = self.k32

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [(n, ctypes.c_ulonglong) for n in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class BASIC(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class EXTENDED(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", BASIC), ("IoInfo", IO_COUNTERS),
                        ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k32.TerminateJobObject.argtypes = [wintypes.HANDLE, ctypes.c_uint]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = k32.CreateJobObjectW(None, None)
        if not handle:
            raise OSError(ctypes.get_last_error(), "CreateJobObject failed")
        info = EXTENDED()
        basic = info.BasicLimitInformation
        # PROCESS_MEMORY 0x100, PROCESS_TIME 0x2, ACTIVE_PROCESS 0x8, KILL_ON_JOB_CLOSE 0x2000
        basic.LimitFlags = 0x100 | 0x2 | 0x8 | 0x2000
        basic.PerProcessUserTimeLimit = limits.cpu_seconds * 10_000_000          # 100 ns units
        basic.ActiveProcessLimit = 2                  # a virtualenv's python.exe starts the real one as a child
        info.ProcessMemoryLimit = limits.memory_mb * MIB
        if not k32.SetInformationJobObject(handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
            err = ctypes.get_last_error()
            k32.CloseHandle(handle)
            raise OSError(err, "SetInformationJobObject failed")
        self.handle = handle

    def attach(self, popen):
        if not self.k32.AssignProcessToJobObject(self.handle, int(popen._handle)):
            raise OSError("AssignProcessToJobObject failed")

    def kill(self):
        self.k32.TerminateJobObject(self.handle, 1)

    def close(self):
        if self.handle:
            self.k32.CloseHandle(self.handle)            # KILL_ON_JOB_CLOSE ends anything still running
            self.handle = None


# ---- parent ------------------------------------------------------------------------------------
def _child_env():
    """A scrubbed environment: no tokens, no PYTHON* settings, one thread per math library."""
    keep = ("SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "LANG", "LC_ALL", "LC_CTYPE") if os.name == "nt" else \
           ("LANG", "LC_ALL", "LC_CTYPE", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH")   # some Pythons need their libs
    env = {k: os.environ[k] for k in keep if k in os.environ}
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[var] = "1"
    return env


def _serialise_table(allow):
    if allow is None:
        return None
    return {module: sorted(names) for module, names in allow.items()}


def sandboxed_loads(data, allow=None, limits=None):
    """Unpickle `data` in a limited child process and return the object.

    `data` should already have been scanned (see verified.verify_bytes). Raises LoadRefused if the child
    exceeds a limit, is killed, refuses the data, or returns anything that does not scan clean.
    """
    limits = limits or Limits()
    config = json.dumps({"allow": _serialise_table(allow)}).encode("utf-8")
    payload = _HEADER.pack(len(config)) + config + data
    package_parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cmd = [sys.executable, "-I", "-c", _CHILD_CODE, package_parent, str(limits.memory_mb * MIB),
           str(limits.cpu_seconds), str(limits.max_output_mb * MIB)]
    job = _WindowsJob(limits) if os.name == "nt" else None
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="modelgate-sandbox-") as workdir:
        kwargs = {"start_new_session": True} if os.name != "nt" else {}
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                    env=_child_env(), cwd=workdir, close_fds=True, **kwargs)
        except OSError as exc:
            if job:
                job.close()
            raise LoadRefused(f"cannot start the sandboxed loader: {exc}") from exc
        try:
            if job:
                job.attach(proc)                       # the child is blocked on stdin until we send the payload
            try:
                stdout, _ = proc.communicate(input=payload, timeout=limits.wall_seconds)
            except subprocess.TimeoutExpired:
                _kill(proc, job)
                _drain(proc)
                raise LoadRefused(f"sandboxed loader exceeded the wall-clock limit "
                                  f"({limits.wall_seconds:g} s) and was killed", code=1) from None
            except OSError as exc:
                _kill(proc, job)
                raise LoadRefused(f"sandboxed loader failed: {exc}") from exc
        finally:
            _kill(proc, job)
            if job:
                job.close()
    elapsed = time.monotonic() - started
    return _interpret(stdout, proc.returncode, elapsed, limits, allow)


def _drain(proc):
    """Collect what is left on the pipes after a kill, but never wait on them forever."""
    try:
        proc.communicate(timeout=10)
    except (subprocess.TimeoutExpired, OSError, ValueError):
        pass


def _kill(proc, job):
    if proc.poll() is not None:
        return
    try:
        if job:
            job.kill()
        elif os.name != "nt":
            import signal
            os.killpg(proc.pid, signal.SIGKILL)
        proc.kill()
    except (OSError, ProcessLookupError):
        pass
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass


def _interpret(stdout, returncode, elapsed, limits, allow):
    if not stdout:
        hint = ("It was killed or crashed, most likely for exceeding the memory or CPU limit "
                f"({limits.describe()}).")
        raise LoadRefused(f"sandboxed loader produced no result (exit code {returncode}, {elapsed:.1f} s). {hint}")
    status, body = stdout[:1], stdout[1:]
    if status == b"M":
        raise LoadRefused(f"sandboxed loader ran out of memory (limit {limits.memory_mb} MiB)")
    if status == b"L":
        raise LoadRefused(f"the loaded object is larger than the output limit ({limits.max_output_mb} MiB when pickled)")
    if status == b"B":
        raise LoadRefused(f"the file made the loader do something the sandbox blocked: "
                          f"{body.decode('utf-8', 'replace')}", code=2)
    if status == b"E":
        raise LoadRefused(f"safe loader refused the file: {body.decode('utf-8', 'replace')}", code=2)
    if status != b"O":
        raise LoadRefused("sandboxed loader returned an unrecognised reply", code=2)
    # Defence in depth: the reply must itself scan clean before the parent unpickles it.
    report = scan_bytes(body, source="<sandbox result>", allow=allow)
    if report.verdict != "no-issues-found":
        kinds = ", ".join(sorted({f.kind for f in report.findings})) or report.verdict
        raise LoadRefused(f"the sandbox result did not scan clean ({kinds}); refusing it", report, code=2)
    try:
        table = ALLOWED if allow is None else allow
        return RestrictedUnpickler(io.BytesIO(body), allow=table).load()
    except Exception as exc:
        raise LoadRefused(f"cannot read the sandbox result: {type(exc).__name__}: {exc}", code=2) from exc


__all__ = ["Limits", "sandboxed_loads"]
