"""Block file, network and process access while the sandboxed child loads a pickle.

This uses a Python audit hook, which sees what Python code asks the interpreter to do. It stops an
allow-listed class from misusing the arguments a hostile file hands it. It is NOT an operating-system
sandbox: code that already runs arbitrary instructions, or a native extension calling the OS directly,
can get past it.

Module imports done by the unpickler's find_class are not restricted: those modules are on the allow
list, and importing them already trusts their code. Everything else is.
"""
import os
import sys

# Audit events (and families, ending in ".") that loading a model never needs.
_DENIED = (
    "socket.", "subprocess.", "ctypes.", "shutil.", "winreg.", "_winapi.", "webbrowser.", "urllib.",
    "http.client.", "ftplib.", "smtplib.", "poplib.", "imaplib.", "sqlite3.",
    "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.fork", "os.forkpty", "os.startfile",
    "os.kill", "os.killpg", "os.remove", "os.rename", "os.rmdir", "os.mkdir", "os.chmod", "os.chown",
    "os.link", "os.symlink", "os.truncate", "os.utime", "os.putenv", "os.unsetenv", "os.chdir",
)
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND


def _resolve(path):
    return os.path.normcase(os.path.realpath(os.fsdecode(path)))


class Guard:
    def __init__(self, exclude=()):
        """Readable afterwards: what Python imports from (sys.path), minus `exclude`, plus ModelGate."""
        excluded = {_resolve(p) for p in exclude}
        roots = {_resolve(p) for p in sys.path if p} - excluded
        roots.add(_resolve(os.path.dirname(os.path.abspath(__file__))))
        self._roots = tuple(roots)
        self.importing = 0
        self.violation = None

    def install(self):
        sys.addaudithook(self._hook)          # cannot be removed for the life of the process

    def _readable(self, path):
        path = _resolve(path)
        return any(path == root or path.startswith(root.rstrip(os.sep) + os.sep) for root in self._roots)

    def _deny(self, what):
        self.violation = self.violation or what      # remembered, in case the caller swallows the error
        raise PermissionError(f"blocked by the sandbox: {what}")

    def _hook(self, event, args):
        if self.importing:
            return
        if event == "open":
            path, _, flags = args
            if isinstance(path, int):                # an already open descriptor
                return
            if flags & _WRITE_FLAGS:
                self._deny("writing a file")
            if not self._readable(path):
                self._deny("reading a file outside Python's import folders")
        elif event in ("os.listdir", "os.scandir"):
            if not isinstance(args[0], int) and not self._readable(args[0] or "."):
                self._deny("listing a folder outside Python's import folders")
        elif event.startswith(_DENIED):
            self._deny(event)
