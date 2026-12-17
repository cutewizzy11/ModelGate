"""Build the benchmark corpus. Everything here is harmless and is only ever SCANNED, never loaded.

Malicious samples use the textbook pattern (a __reduce__ that returns a dangerous callable) with
no-op arguments such as echo or 1+1. They are the cases every scanner is built to catch. This
corpus deliberately contains NO evasion techniques: it measures basics, false positives and
robustness, not resistance to a determined attacker.

Usage: python benchmark/build_corpus.py [OUT_DIR]      (default: benchmark/corpus)
"""
import collections
import datetime
import decimal
import fractions
import json
import os
import pickle
import struct
import sys
import zipfile

try:
    import numpy as np
except ImportError:                                   # numpy samples are skipped without it
    np = None


# ---- helpers -------------------------------------------------------------------------------
def su(s):
    b = s.encode()
    return b"\x8c" + bytes([len(b)]) + b + b"\x94"     # SHORT_BINUNICODE + MEMOIZE


def direct_call(module, name, arg, proto):
    """GLOBAL (or STACK_GLOBAL) + one string argument + REDUCE: the plain, direct form."""
    if proto >= 4:
        return b"\x80\x04" + su(module) + su(name) + b"\x93" + su(arg) + b"\x85R."
    return (b"\x80\x02" if proto == 2 else b"") + \
        b"c" + module.encode() + b"\n" + name.encode() + b"\n(S'" + arg.encode() + b"'\ntR."


class Evil:
    """pickle.dumps(Evil(...)) only records (callable, args); it runs nothing."""
    def __init__(self, fn, *args):
        self.fn, self.args = fn, args

    def __reduce__(self):
        return (self.fn, self.args)


def bomb_free_zip(path, member, data):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        z.writestr(member, data)


def build(out):
    os.makedirs(out, exist_ok=True)
    manifest = []

    def add(name, category, label, data=None, writer=None):
        path = os.path.join(out, name)
        if writer:
            writer(path)
        else:
            with open(path, "wb") as fh:
                fh.write(data)
        manifest.append({"file": name, "category": category, "label": label})

    # ---- malicious: textbook __reduce__ payloads, via pickle.dumps, protocols 0..5 ----------
    import builtins, importlib, os as _os, runpy, shutil, subprocess, webbrowser
    callables = {
        "os.system": (_os.system, "echo modelgate-benchmark"),
        "subprocess.call": (subprocess.call, ["echo", "modelgate-benchmark"]),
        "subprocess.Popen": (subprocess.Popen, ["echo", "modelgate-benchmark"]),
        "subprocess.check_output": (subprocess.check_output, ["echo", "x"]),
        "builtins.eval": (builtins.eval, "1+1"),
        "builtins.exec": (builtins.exec, "pass"),
        "builtins.open": (builtins.open, "/nonexistent/file"),
        "builtins.__import__": (builtins.__import__, "os"),
        "importlib.import_module": (importlib.import_module, "os"),
        "runpy.run_path": (runpy.run_path, "/nonexistent.py"),
        "shutil.rmtree": (shutil.rmtree, "/nonexistent-dir"),
        "webbrowser.open": (webbrowser.open, "http://127.0.0.1/"),
    }
    for label, (fn, *args) in [(k, (v[0], *v[1:])) for k, v in callables.items()]:
        for proto in (0, 2, 4, 5):
            add(f"mal_{label.replace('.', '_')}_p{proto}.pkl", "malicious-direct", "malicious",
                pickle.dumps(Evil(fn, *args), protocol=proto))

    # ---- malicious: hand-assembled direct imports (names pickle.dumps cannot reach here) ------
    for module, name, arg in [("posix", "system", "echo x"), ("pty", "spawn", "echo x"),
                              ("socket", "create_connection", "127.0.0.1"),
                              ("ctypes", "CDLL", "libc.so.6"),
                              ("torch", "load", "/nonexistent.pt"),
                              ("pandas", "read_pickle", "/nonexistent.pkl"),
                              ("__builtin__", "eval", "1+1"), ("commands", "getoutput", "echo x")]:
        # Python 2 names only resolve for protocols below 3, so only build them that way.
        for proto in ((0, 2) if module in ("__builtin__", "commands") else (0, 4)):
            add(f"mal_raw_{module}_{name}_p{proto}.pkl", "malicious-direct", "malicious",
                direct_call(module, name, arg, proto))

    # ---- malicious: payload hidden among normal model content (a "trojaned model") ----------
    if np is not None:
        trojan = {"weights": np.arange(12, dtype="float32").reshape(3, 4), "bias": np.zeros(4),
                  "hook": Evil(callables["os.system"][0], "echo modelgate-benchmark")}
        add("mal_trojaned_dict_p4.pkl", "malicious-in-model", "malicious", pickle.dumps(trojan, protocol=4))
        add("mal_trojaned_dict_p2.pkl", "malicious-in-model", "malicious", pickle.dumps(trojan, protocol=2))
    add("mal_trojaned_plain_p4.pkl", "malicious-in-model", "malicious",
        pickle.dumps({"epoch": 7, "state": [1.0, 2.0], "cb": Evil(subprocess.call, ["echo", "x"])}, protocol=4))

    # ---- malicious: inside containers ---------------------------------------------------------
    for i, (label, (fn, *args)) in enumerate(list(callables.items())[:4]):
        data = pickle.dumps(Evil(fn, *args), protocol=2)
        add(f"mal_zip_{label.replace('.', '_')}.pt", "malicious-zip", "malicious",
            writer=lambda p, d=data: bomb_free_zip(p, "archive/data.pkl", d))
    if np is not None:
        def npy_writer(p):
            arr = np.empty(1, dtype=object)
            arr[0] = Evil(callables["os.system"][0], "echo modelgate-benchmark")
            np.save(p, arr, allow_pickle=True)
        add("mal_object_array.npy", "malicious-npy", "malicious", writer=npy_writer)

    # ---- benign: plain data, all protocols -----------------------------------------------------
    plain = {"name": "demo", "n": 3, "pi": 3.14159, "flag": True, "none": None, "bytes": b"\x00\x01\xff",
             "list": [1, 2, [3, 4]], "tuple": (1, "a"), "set": {1, 2, 3}, "frozen": frozenset("ab"),
             "nested": {"a": {"b": {"c": [None, 1.5, "x" * 50]}}}, "unicode": "héllo ✓ 日本"}
    for proto in range(0, 6):
        add(f"ben_plain_p{proto}.pkl", "benign-plain", "benign", pickle.dumps(plain, protocol=proto))
    add("ben_ordereddict_p4.pkl", "benign-plain", "benign",
        pickle.dumps(collections.OrderedDict(a=1, b=2), protocol=4))
    add("ben_defaultdict_p4.pkl", "benign-plain", "benign",
        pickle.dumps(collections.defaultdict(list, {"a": [1]}), protocol=4))
    add("ben_big_list_p4.pkl", "benign-plain", "benign", pickle.dumps(list(range(100000)), protocol=4))

    # ---- benign: numpy ---------------------------------------------------------------------------
    if np is not None:
        arrays = {"f32": np.random.RandomState(0).rand(64, 64).astype("float32"),
                  "i64": np.arange(1000), "bool": np.array([True, False]), "scalar": np.float64(2.5)}
        for proto in (2, 4, 5):
            add(f"ben_numpy_p{proto}.pkl", "benign-numpy", "benign", pickle.dumps(arrays, protocol=proto))
        add("ben_numeric.npy", "benign-numpy", "benign",
            writer=lambda p: np.save(p, np.arange(100, dtype="float32")))

    # ---- benign: a PyTorch-style state_dict, hand-assembled (no torch needed) ---------------------
    state = (b"\x80\x02ccollections\nOrderedDict\n)Rq\x00X\x0c\x00\x00\x00layer.weightq\x01"
             b"ctorch._utils\n_rebuild_tensor_v2\nq\x02(ctorch\nFloatStorage\nq\x03K\x00K\x02K\x02\x86K\x02K\x01\x86"
             b"\x89ccollections\nOrderedDict\n)Rq\x04tRq\x05s.")
    add("ben_torch_state_dict_proto2.pkl", "benign-torch-style", "benign", state)
    add("ben_torch_state_dict.pt", "benign-torch-style", "benign",
        writer=lambda p: bomb_free_zip(p, "archive/data.pkl", state))

    # ---- benign but uses classes outside a tight allow list (so strict allow-listing may flag) ----
    add("unk_datetime_decimal_p4.pkl", "benign-stdlib-classes", "benign",
        pickle.dumps({"when": datetime.datetime(2026, 1, 2, 3, 4), "d": decimal.Decimal("1.5"),
                      "f": fractions.Fraction(1, 3), "span": datetime.timedelta(days=2)}, protocol=4))
    add("unk_user_class_p4.pkl", "benign-user-class", "benign",
        b"\x80\x04" + su("mymodel") + su("Net") + b"\x93)\x81}\x94(" + su("lr") + b"G?\x1a6\xe2\xeb\x1cC-" + b"u\x62.")

    # ---- robustness: malformed inputs; the question is "no crash, no hang", not the verdict -----
    good = pickle.dumps(plain, protocol=4)
    add("rob_truncated.pkl", "robustness", "malformed", good[:len(good) // 2])
    add("rob_garbage.pkl", "robustness", "malformed", bytes(range(256)) * 20)
    add("rob_empty.pkl", "robustness", "malformed", b"")
    add("rob_long_line.pkl", "robustness", "malformed", b"\x80\x02c" + b"A" * (2 * 1024 * 1024))
    add("rob_huge_declared_len.pkl", "robustness", "malformed",
        b"\x80\x04\x8d" + struct.pack("<Q", 2 ** 62) + b"abc.")
    add("rob_deep_nesting.pkl", "robustness", "malformed", b"\x80\x02" + b"]" * 50000 + b"." )
    add("rob_memo_bomb.pkl", "robustness", "malformed", b"\x80\x04N" + b"r" + struct.pack("<I", 0x52617265) + b".")

    # ---- speed: one big, ordinary, benign file ----------------------------------------------------
    import random
    rng = random.Random(0)
    big = {"weights": [rng.random() for _ in range(600_000)], "names": [f"layer{i}" for i in range(50_000)]}
    add("speed_big_benign.pkl", "speed", "benign", pickle.dumps(big, protocol=4))

    with open(os.path.join(out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    return manifest


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "corpus")
    m = build(out)
    print(f"{len(m)} files in {out}")
    for cat in sorted({x['category'] for x in m}):
        print(f"  {cat:24} {sum(1 for x in m if x['category'] == cat)}")
