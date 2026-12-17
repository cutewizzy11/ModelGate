"""Differential fuzzer: does the scanner see every import the REAL unpickler performs?

The real C unpickler is run with find_class() replaced by a stub that records the
(module, name) it was asked for and returns a harmless class. No real global is ever
resolved, so nothing dangerous can execute.

Soundness property checked: for every (module, name) the real unpickler requests that
the policy does not call 'ok', the scanner must produce either a finding naming it, or a
conservative finding (dynamic-import / extension-ref / parse-error). Anything else is a MISS.

Usage: python tools/diff_fuzz.py [iterations] [seed]
"""
import pickle
import random
import sys
from collections import Counter, OrderedDict

from modelgate.policy import classify, normalise
from modelgate.scanner import scan_bytes


class Stub:
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, s):
        pass


class Recorder(pickle.Unpickler):
    def __init__(self, f):
        super().__init__(f)
        self.seen = []

    def find_class(self, module, name):
        self.seen.append((module, name))
        return Stub

    def persistent_load(self, pid):
        return None


def _memo_bomb(data):
    """True if the input asks the real unpickler for a huge memo table.

    CPython sizes its memo array from the index in PUT/BINPUT/LONG_BINPUT, so a 35-byte input
    can demand gigabytes (the fuzzer once hit a 167 s stall this way). That is a DoS in the
    *loader*; the scanner is unaffected because it keeps a sparse dict. We skip loading such
    inputs in the harness only.
    """
    import pickletools
    try:
        for op, arg, _ in pickletools.genops(data):
            if op.name in ("PUT", "BINPUT", "LONG_BINPUT") and arg > 100_000:
                return True
    except Exception:
        pass
    return False


def real_imports(data):
    import io
    if _memo_bomb(data):
        return [], False
    r = Recorder(io.BytesIO(data))
    try:
        r.load()
        ok = True
    except Exception:
        ok = False
    return r.seen, ok


WORDS = ["os", "posix", "system", "builtins", "eval", "collections", "OrderedDict",
         "x", "subprocess", "getattr", "numpy", "dtype", "commands", "copy_reg", "thread"]


def s(text, memo=False):
    b = text.encode()
    return b"\x8c" + bytes([len(b)]) + b + (b"\x94" if memo else b"")


def gen_program(rng):
    """Random but mostly well-formed opcode program, biased towards memo/stack tricks."""
    out = [rng.choice([b"\x80\x04", b"\x80\x02", b"\x80\x05", b""])]
    for _ in range(rng.randint(1, 14)):
        k = rng.random()
        if k < 0.30:
            out.append(s(rng.choice(WORDS), memo=rng.random() < 0.6))
        elif k < 0.40:
            out.append(b"\x94")                               # MEMOIZE
        elif k < 0.52:
            out.append(b"h" + bytes([rng.randint(0, 5)]))     # BINGET
        elif k < 0.58:
            out.append(b"2")                                  # DUP
        elif k < 0.64:
            out.append(b"0")                                  # POP
        elif k < 0.70:
            out.append(b"(")                                  # MARK
        elif k < 0.74:
            out.append(b"t")                                  # TUPLE
        elif k < 0.78:
            out.append(b")")                                  # EMPTY_TUPLE
        elif k < 0.88:
            out.append(b"\x93")                               # STACK_GLOBAL
        elif k < 0.92:
            out.append(b"R")                                  # REDUCE
        elif k < 0.95:
            out.append(b"c" + rng.choice(WORDS).encode() + b"\n" + rng.choice(WORDS).encode() + b"\n")
        elif k < 0.97:
            out.append(b"q" + bytes([rng.randint(0, 5)]))     # BINPUT
        else:
            out.append(b"\x85")                               # TUPLE1
    out.append(b".")
    return b"".join(out)


# Text-opcode lines that CPython's C parser and pickletools may read differently.
QUIRKS = [b"I3\x00\n", b"I 3\n", b"I+3\n", b"I0x10\n", b"I1_0\n", b"I3 \n", b"L3\n", b"L3L\n",
          b"L3\x00\n", b"F1.5\n", b"F 1\n", b"F1.5\x00\n", b"F\x001\n", b"S'a'x\n", b"S'\\x'\n",
          b"S'a\x00b'\n", b"Vabc\n", b"V\\u00zz\n", b"I00\n", b"I01\n", b"I2\x00\x00\n", b"N", b"\x80\x00"]
PAYLOADS = [
    b"cposix\nsystem\n(S'echo'\ntR.",
    b"cos\nsystem\n(S'echo'\ntR.",
    b"c__builtin__\neval\n(S'1'\ntR.",
    b"\x8c\x05posix\x94\x8c\x06system\x94\x93\x8c\x04echo\x94\x85R.",
    b"\x8c\x08builtins\x94\x8c\x04eval\x94\x93\x8c\x011\x94\x85R.",
]


def gen_quirk_program(rng):
    """Quirky text opcodes first, then a payload that imports something dangerous."""
    head = rng.choice([b"", b"\x80\x04", b"\x80\x02"])
    quirks = b"".join(rng.choice(QUIRKS) for _ in range(rng.randint(1, 4)))
    return head + quirks + rng.choice(PAYLOADS)


def corpus():
    objs = [{"a": [1, 2.5, "x"]}, (1, 2, 3), OrderedDict(a=1), {1, 2}, b"b", [None, True],
            {"n": {"m": [1, (2, 3)]}}]
    seeds = []
    for o in objs:
        for proto in range(6):
            seeds.append(pickle.dumps(o, protocol=proto))
    seeds += [
        b"\x80\x02cposix\nsystem\nX\x04\x00\x00\x00echo\x85R.",
        b"\x80\x04\x8c\x05posix\x94\x8c\x06system\x94\x93\x8c\x04echo\x94\x85R.",
        b"\x80\x04\x8c\x05posix\x94\x8c\x06system\x9400h\x00h\x01\x93.",
        b"\x80\x02c__builtin__\neval\nX\x01\x00\x00\x001\x85R.",
        b"ccommands\ngetoutput\n(S'echo'\ntR.",
        b"cthread\nstart_new_thread\n(tR.",
    ]
    return seeds


def mutate(rng, data):
    b = bytearray(data)
    for _ in range(rng.randint(1, 3)):
        k = rng.random()
        if not b:
            break
        i = rng.randrange(len(b))
        if k < 0.4:
            b[i] = rng.randrange(256)
        elif k < 0.6:
            del b[i]
        elif k < 0.8:
            b.insert(i, rng.choice(b"c\x93\x94h02(tR\x85\x81q)"))
        else:
            j = rng.randrange(len(b))
            b[i:i] = b[j:j + rng.randint(1, 6)]
    return bytes(b)


def check(data, stats, misses):
    seen, loaded = real_imports(data)
    report = scan_bytes(data)
    conservative = any(f.kind in ("dynamic-import", "extension-ref", "parse-error") for f in report.findings)
    if loaded:
        stats["real_loaded"] += 1
        if any(f.kind == "parse-error" for f in report.findings):
            stats["scanner_parse_error_but_loadable"] += 1
    for m, n in seen:
        # A subclass overriding find_class may see RAW Python 2 names (e.g. __builtin__.set);
        # the default find_class, the scanner and the policy work on canonical names.
        cm, cn = normalise(m, n)
        sev, _ = classify(cm, cn)
        if sev == "ok":
            continue
        stats["risky_imports_seen"] += 1
        named = any(f.detail.startswith((f"{m}.{n}:", f"{cm}.{cn}:")) for f in report.findings)
        if named:
            stats["caught_exact"] += 1
        elif conservative:
            stats["caught_conservative"] += 1
        else:
            stats["MISSED"] += 1
            misses.append((data, (m, n), [f.as_dict() for f in report.findings]))
        # Stricter: a DANGEROUS import must produce an 'unsafe' verdict, not merely 'suspicious'.
        # (Skipped when a Python 2 alias is involved: for protocol >= 3 CPython does not map
        # '__builtin__' to 'builtins', so the real loader could not resolve it, and a mere
        # 'suspicious' is the right answer. The stub-based harness cannot tell.)
        if sev == "dangerous" and (m, n) == (cm, cn):
            stats["dangerous_imports_seen"] += 1
            if report.verdict != "unsafe":
                stats["WEAK_verdict"] += 1
                misses.append((data, (m, n), "verdict=" + report.verdict))


def main():
    iters = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    rng = random.Random(seed)
    seeds = corpus()
    stats, misses = Counter(), []
    for i in range(iters):
        k = i % 3
        data = gen_program(rng) if k == 0 else (mutate(rng, rng.choice(seeds)) if k == 1 else gen_quirk_program(rng))
        stats["cases"] += 1
        check(data, stats, misses)
    for k in ("cases", "real_loaded", "risky_imports_seen", "caught_exact",
              "caught_conservative", "MISSED", "dangerous_imports_seen", "WEAK_verdict",
              "scanner_parse_error_but_loadable"):
        print(f"{k:36} {stats[k]}")
    for data, pair, found in misses[:8]:
        print("\nMISS", pair, data, found)
    return 1 if misses else 0


if __name__ == "__main__":
    sys.exit(main())
