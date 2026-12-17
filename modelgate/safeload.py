"""Allow-list unpickler: the mitigation recommended in the Python docs.

SECURITY NOTE: this module intentionally contains an Unpickler. It is safe to use on
untrusted bytes only because find_class() refuses every global that is not on the allow
list, and persistent_load() is disabled. Unlike a scanner it does not try to recognise bad
pickles, so unknown tricks fail closed.

It does NOT stop denial of service (huge allocations, deep nesting). Limit input size yourself.
"""
import io
import pickle

from .policy import ALLOWED, normalise


class RestrictedUnpickler(pickle.Unpickler):
    def __init__(self, file, allow=None, **kw):
        # fix_imports=False: we canonicalise Python 2 names ourselves, once, before the check,
        # so the name that is approved is exactly the name that is resolved.
        kw.setdefault("fix_imports", False)
        super().__init__(file, **kw)
        self._allow = allow if allow is not None else ALLOWED

    def find_class(self, module, name):
        module, name = normalise(module, name)
        names = self._allow.get(module, ())
        if name in names or "*" in names:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global: {module}.{name}")

    def persistent_load(self, pid):
        raise pickle.UnpicklingError("persistent ids are not allowed")


def safe_load(fileobj, allow=None):
    return RestrictedUnpickler(fileobj, allow=allow).load()


def safe_loads(data: bytes, allow=None):
    return safe_load(io.BytesIO(data), allow=allow)
