"""Import policy: which (module, name) pairs a pickle may reference.

Two ideas, both from the standard guidance on pickle security:
  * a DENY list of well-known code-execution primitives (reported as "dangerous"),
  * an ALLOW list of what ordinary ML checkpoints need (everything else is "suspicious").

The allow list is deliberately small. Extend it with --allow module:name or parse_allow().
The deny list only decides severity; the allow list is what makes the policy default-deny.
"""

try:  # CPython's own Python 2 -> 3 name tables (used by Unpickler when fix_imports is on)
    from _compat_pickle import IMPORT_MAPPING, NAME_MAPPING
except ImportError:  # pragma: no cover
    IMPORT_MAPPING, NAME_MAPPING = {}, {}

# Top-level modules whose members give code execution, file, network, import or process access.
DANGEROUS_MODULES = {
    "os", "posix", "nt", "subprocess", "sys", "socket", "shutil", "pty", "runpy",
    "ctypes", "importlib", "webbrowser", "urllib", "http", "ftplib", "smtplib",
    "telnetlib", "marshal", "pickle", "_pickle", "cPickle", "code", "codeop",
    "pdb", "bdb", "pydoc", "multiprocessing", "threading", "_thread", "signal",
    "tempfile", "platform", "commands", "popen2", "asyncio", "requests",
    "timeit", "cProfile", "profile", "trace", "pip", "setuptools", "distutils",
    "lib2to3", "idlelib", "doctest", "unittest", "ensurepip", "venv", "zipapp",
    "uuid", "_osx_support", "io", "_io", "pathlib", "glob", "fileinput", "linecache",
    "zipfile", "tarfile", "sqlite3", "xmlrpc", "ssl", "select", "selectors", "mmap",
    "resource", "fcntl", "shelve", "dbm", "logging", "cgi", "wsgiref", "imp",
    "pkgutil", "site", "sysconfig", "inspect", "gc", "dill", "cloudpickle", "joblib",
}

# Dotted prefixes of third-party code-running or code-loading entry points.
DANGEROUS_PREFIXES = (
    "torch.hub", "torch.utils.bottleneck", "torch.utils.cpp_extension",
    "numpy.f2py", "numpy.testing", "numpy.distutils",
)

# Specific callables that are dangerous even though their module is common.
DANGEROUS_CALLABLES = {
    ("builtins", "eval"), ("builtins", "exec"), ("builtins", "compile"),
    ("builtins", "open"), ("builtins", "__import__"), ("builtins", "input"),
    ("builtins", "breakpoint"), ("builtins", "globals"), ("builtins", "locals"),
    ("codecs", "open"),
    # nested deserialisers: loading data inside the data
    ("torch", "load"), ("torch.serialization", "load"), ("torch.jit", "load"),
    ("torch.storage", "_load_from_bytes"), ("numpy", "load"), ("numpy.lib.npyio", "load"),
    ("pandas", "read_pickle"),
}

# Indirection helpers: harmless alone, but used to build a call to something
# that is not visible as a plain import.
INDIRECTION_CALLABLES = {
    ("builtins", "getattr"), ("builtins", "setattr"), ("builtins", "delattr"),
    ("builtins", "vars"), ("builtins", "type"),
    ("operator", "attrgetter"), ("operator", "methodcaller"), ("operator", "itemgetter"),
    ("functools", "partial"), ("functools", "reduce"),
    ("types", "FunctionType"), ("types", "CodeType"), ("types", "MethodType"),
}

# Attribute names that walk out of an object into the interpreter.
DANGEROUS_ATTRS = {
    "__globals__", "__builtins__", "__subclasses__", "__bases__", "__mro__", "__class__",
    "__dict__", "__code__", "__closure__", "__import__", "__loader__", "__spec__",
    "__getattribute__", "__reduce__", "__reduce_ex__", "__init__", "__new__",
}

# What a typical PyTorch / NumPy checkpoint needs.
ALLOWED = {
    "collections": {"OrderedDict", "defaultdict", "deque"},
    "builtins": {"set", "frozenset", "list", "dict", "tuple", "int", "float",
                 "complex", "bool", "bytes", "bytearray", "str", "slice", "range"},
    "_codecs": {"encode"},
    "torch": {"FloatStorage", "DoubleStorage", "HalfStorage", "BFloat16Storage",
              "LongStorage", "IntStorage", "ShortStorage", "CharStorage",
              "ByteStorage", "BoolStorage", "Size", "Tensor", "device", "dtype"},
    "torch._utils": {"_rebuild_tensor", "_rebuild_tensor_v2", "_rebuild_parameter",
                     "_rebuild_parameter_with_state"},
    "torch.nn.parameter": {"Parameter"},
    "numpy": {"dtype", "ndarray"},
    "numpy.core.multiarray": {"_reconstruct", "scalar"},
    "numpy._core.multiarray": {"_reconstruct", "scalar"},
    # protocol 5 pickles of ndarrays (out-of-band buffer path)
    "numpy.core.numeric": {"_frombuffer"},
    "numpy._core.numeric": {"_frombuffer"},
}


def normalise(module: str, name: str, proto=None):
    """Canonicalise a (module, name) pair the way CPython's Unpickler does.

    For pickle protocols below 3 CPython maps Python 2 names (``__builtin__``, ``copy_reg``,
    ``commands`` ...) to their Python 3 homes. With ``proto=None`` the mapping is always
    applied, which is the conservative choice for the safe loader.
    """
    if proto is None or proto < 3:
        if (module, name) in NAME_MAPPING:
            return NAME_MAPPING[(module, name)]
        if module in IMPORT_MAPPING:
            module = IMPORT_MAPPING[module]
    return module, name


def parse_allow(specs):
    """Build an allow table from 'module:name' strings (use 'module:*' for a whole module).

    Returns a new dict that extends the default ALLOWED table.
    """
    table = {m: set(n) for m, n in ALLOWED.items()}
    for spec in specs or ():
        module, sep, name = spec.partition(":")
        if not sep or not module or not name:
            raise ValueError(f"bad allow spec {spec!r}; expected module:name")
        table.setdefault(module, set()).add(name)
    return table


def _has_prefix(module):
    return any(module == p or module.startswith(p + ".") for p in DANGEROUS_PREFIXES)


def classify(module: str, name: str, allow=None):
    """Return (severity, reason). severity is 'dangerous', 'suspicious' or 'ok'."""
    allow = ALLOWED if allow is None else allow
    top = module.split(".")[0]
    if (module, name) in DANGEROUS_CALLABLES:
        return "dangerous", f"{module}.{name} gives code execution, file access or nested loading"
    if top in DANGEROUS_MODULES or _has_prefix(module):
        return "dangerous", f"module '{module}' gives system, process, network or import access"
    if (module, name) in INDIRECTION_CALLABLES:
        return "suspicious", f"{module}.{name} can be used to reach a callable indirectly"
    if "." in name:
        parts = name.split(".")
        for part in parts:
            if part in DANGEROUS_MODULES or part in DANGEROUS_ATTRS:
                return "dangerous", f"attribute path '{name}' reaches '{part}'"
        return "suspicious", f"dotted attribute path '{name}' resolves through attributes"
    names = allow.get(module, ())
    if name in names or "*" in names:
        return "ok", "on the allow list"
    return "suspicious", f"{module}.{name} is not on the allow list"
