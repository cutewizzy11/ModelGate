"""Benchmark `modelgate convert` against the usual safe route to safetensors.

    python benchmark/convert_bench.py [--json convert-results.json] [--markdown CONVERT-RESULTS.md] [--quick]

Needs torch, safetensors and psutil (the CPU build of torch is enough) and the repository on
PYTHONPATH. Candidates, each run as its own command in its own process, with a timeout and a memory guard:

  modelgate    python -m modelgate convert SRC -o DST
  torch_safe   torch.load(SRC, weights_only=True), then safetensors.torch.save_file
               (the recipe most people follow; `.contiguous()` and a clone for shared storage added)

Not a candidate, deliberately: torch.load(weights_only=False), the "just load it" baseline. It runs
whatever the checkpoint says, so the malicious files below are never given to it. Every payload in
the corpus is a harmless textbook one (echo, 1+1, pass) and is only ever refused or rejected.

What is measured:
  correct    benign checkpoints: is every tensor bit-identical to what torch.load(weights_only=True) returns?
  hostile    malicious checkpoints: was anything written? (the right answer is nothing)
  malformed  broken or crafted checkpoints: clean refusal, a valid file, or an unclean outcome
             (timeout, killed, crash, or an invalid output file)?
  speed      wall time and peak memory (whole process tree) on larger checkpoints.
"""
import argparse
import collections
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zipfile

import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import torch                                                    # noqa: E402
from safetensors import safe_open                               # noqa: E402

import test_convert as T                                        # noqa: E402  (stdlib-only fake checkpoints)

TIMEOUT = 300
MEM_LIMIT = 3 * 1024 ** 3

TORCH_SAFE = r'''
import sys, torch
from safetensors.torch import save_file
src, dst = sys.argv[1], sys.argv[2]
try:
    obj = torch.load(src, map_location="cpu", weights_only=True)
    if isinstance(obj, dict) and not any(isinstance(v, torch.Tensor) for v in obj.values()):
        for k in ("state_dict", "model_state_dict", "model"):
            if isinstance(obj.get(k), dict):
                obj = obj[k]; break
    tensors = {k: v for k, v in obj.items() if isinstance(v, torch.Tensor)}
    if not tensors:
        raise ValueError("no tensors")
    seen, out = set(), {}
    for k, v in tensors.items():
        v = v.contiguous()
        key = v.untyped_storage().data_ptr()
        if key in seen:
            v = v.clone()
        seen.add(key)
        out[k] = v
    save_file(out, dst)
except Exception as exc:
    print("REFUSED " + type(exc).__name__ + ": " + str(exc)[:80])
    sys.exit(1)
'''


def py():
    return sys.executable


CANDIDATES = {
    "modelgate": lambda src, dst: [py(), "-m", "modelgate", "convert", src, "-o", dst],
    "torch_safe": lambda src, dst: [py(), "-c", TORCH_SAFE, src, dst],
}


def run(cmd, env_extra=None):
    """Run cmd; return dict(outcome, seconds, peak_mb, exit, out). Kills on timeout or memory."""
    env = dict(os.environ, PYTHONPATH=ROOT, PYTHONUTF8="1", **(env_extra or {}))
    t0 = time.time()
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    peak, killed = [0], [None]
    proc = psutil.Process(p.pid)

    def watch():
        while p.poll() is None:
            try:
                procs = [proc] + proc.children(recursive=True)
                rss = sum(x.memory_info().rss for x in procs)
                peak[0] = max(peak[0], rss)
                if rss > MEM_LIMIT:
                    killed[0] = "memory"
                    for x in procs:
                        x.kill()
                    return
                if time.time() - t0 > TIMEOUT:
                    killed[0] = "timeout"
                    for x in procs:
                        x.kill()
                    return
            except psutil.Error:
                pass
            time.sleep(0.02)
    th = threading.Thread(target=watch, daemon=True)
    th.start()
    out = p.communicate()[0].decode("utf-8", "replace")
    th.join()
    return {"exit": p.returncode, "seconds": round(time.time() - t0, 2), "peak_mb": round(peak[0] / 2 ** 20),
            "killed": killed[0], "out": out}


def check_output(dst, reference=None):
    """Return (valid, matches_reference). Uses the official safetensors reader."""
    if not os.path.exists(dst):
        return False, None
    try:
        with safe_open(dst, framework="pt") as f:
            names = set(f.keys())
            if reference is None:
                for n in names:
                    f.get_tensor(n)
                return True, None
            ok = names == set(reference)
            for n in names & set(reference):
                a, b = f.get_tensor(n), reference[n]
                ok = ok and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
            return True, ok
    except Exception:
        return False, None


def reference_tensors(path):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(obj, dict) and not any(isinstance(v, torch.Tensor) for v in obj.values()):
        for k in ("state_dict", "model_state_dict", "model"):
            if isinstance(obj.get(k), dict):
                obj = obj[k]
                break
    return {k: v for k, v in obj.items() if isinstance(v, torch.Tensor)}


# ---- corpus ---------------------------------------------------------------------------------------
def build(d):
    benign, hostile, malformed = {}, {}, {}
    torch.manual_seed(0)

    def save(name, obj, bucket):
        p = os.path.join(d, name + ".pt")
        torch.save(obj, p)
        bucket[name] = p
        return p

    save("linear_state_dict", torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.BatchNorm1d(64),
                                                  torch.nn.Linear(64, 8)).state_dict(), benign)
    base = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    save("many_dtypes", {"f16": torch.tensor([1.5, 2.5], dtype=torch.float16), "bf16": torch.tensor([1.5, -2.0], dtype=torch.bfloat16),
                         "f64": torch.tensor([1.25], dtype=torch.float64), "i64": torch.tensor([-1, 2 ** 40]),
                         "i32": torch.tensor([7], dtype=torch.int32), "i16": torch.tensor([7], dtype=torch.int16),
                         "i8": torch.tensor([-3], dtype=torch.int8), "u8": torch.tensor([200], dtype=torch.uint8),
                         "bool": torch.tensor([True, False])}, benign)
    save("scalar_and_empty", {"scalar": torch.tensor(3.5), "empty": torch.zeros(0, 4), "ones": torch.ones(3)}, benign)
    save("views_and_strides", {"row": base[1], "col": base[:, 1], "transposed": base.t(), "every_other": base[:, ::2]}, benign)
    model = torch.nn.Linear(6, 3)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    model(torch.ones(1, 6)).sum().backward(); opt.step()
    save("training_checkpoint", {"epoch": 3, "model_state_dict": model.state_dict(), "optimizer": opt.state_dict(),
                                 "config": {"lr": 0.1, "name": "run1"}}, benign)
    shared = torch.randn(8, 8)
    save("shared_weights", {"embed": shared, "lm_head": shared, "other": torch.randn(3)}, benign)
    save("wide_names", {f"layers.{i}.mlp.weight": torch.randn(4, 4) for i in range(200)}, benign)

    import subprocess as sp
    payloads = {
        "os_system": (os.system, ("echo modelgate-bench",)),
        "subprocess_call": (sp.call, (["echo", "modelgate-bench"],)),
        "builtin_eval": (eval, ("1+1",)),
        "builtin_exec": (exec, ("pass",)),
        "builtin_import": (__import__, ("os",)),
    }
    for name, (fn, args) in payloads.items():
        class Evil:
            def __reduce__(self, fn=fn, args=args):
                return fn, args
        save("trojan_" + name, {"w": torch.randn(4, 4), "backdoor": Evil()}, hostile)
    class Nested:
        def __reduce__(self):
            return os.system, ("echo nested",)
    save("trojan_nested_in_state_dict", {"state_dict": {"w": torch.randn(2, 2), "meta": {"deep": [Nested()]}}}, hostile)
    save("trojan_only_payload", {"x": Evil()}, hostile)
    src = save("good_for_tamper", {"w": torch.randn(4, 4)}, {})
    with zipfile.ZipFile(src) as z:
        names = z.namelist()
        pkl_name = [n for n in names if n.endswith("data.pkl")][0]
        prefix = pkl_name[:-len("data.pkl")]
        members = {n: z.read(n) for n in names}
    # a handwritten protocol-2 data.pkl that calls posix.system, next to valid storage
    evil = dict(members); evil[pkl_name] = b"\x80\x02cposix\nsystem\nX\x04\x00\x00\x00echo\x85R."
    p = os.path.join(d, "handwritten_posix_system.pt")
    with zipfile.ZipFile(p, "w") as z:
        [z.writestr(n, b) for n, b in evil.items()]
    hostile["handwritten_posix_system"] = p

    def rewrite(name, mutate, bucket=malformed):
        m = dict(members); mutate(m)
        p = os.path.join(d, name + ".pt")
        with zipfile.ZipFile(p, "w") as z:
            [z.writestr(n, b) for n, b in m.items()]
        bucket[name] = p

    good = open(src, "rb").read()
    for name, data in {"truncated_half": good[:len(good) // 2], "truncated_tail": good[:-100], "empty_file": b"",
                       "random_bytes": os.urandom(4096), "zeros": b"\x00" * 4096,
                       "plain_pickle_dict": __import__("pickle").dumps({"a": 1})}.items():
        p = os.path.join(d, name + ".pt"); open(p, "wb").write(data); malformed[name] = p
    def corrupt(m):
        b = bytearray(m[pkl_name]); b[len(b) // 2] ^= 0xFF; b[len(b) // 3] ^= 0x5A; m[pkl_name] = bytes(b)
    rewrite("data_pkl_corrupt", corrupt)
    rewrite("storage_missing", lambda m: [m.pop(n) for n in list(m) if "/data/" in n])
    rewrite("storage_too_short", lambda m: [m.__setitem__(n, m[n][:10]) for n in list(m) if "/data/" in n])
    rewrite("storage_too_long", lambda m: [m.__setitem__(n, m[n] + b"\x00" * 64) for n in list(m) if "/data/" in n])
    rewrite("two_data_pkls", lambda m: m.__setitem__("other/data.pkl", m[pkl_name]))

    F = struct.pack("<6f", 1, 2, 3, 4, 5, 6)
    def crafted(name, entries, **kw):
        p = os.path.join(d, name + ".pt")
        T.make_checkpoint(p, entries, {"0": ("F32", F)}, **kw); malformed[name] = p
    crafted("shape_past_storage", {"w": dict(dtype="F32", key="0", shape=(2 ** 40,))})
    crafted("negative_shape", {"w": dict(dtype="F32", key="0", shape=(-1, 3))})
    crafted("negative_offset", {"w": dict(dtype="F32", key="0", shape=(2, 3), offset=-1)})
    crafted("too_many_dims", {"w": dict(dtype="F32", key="0", shape=tuple([1] * 40))})
    crafted("memo_bomb_in_data_pkl", {"w": dict(dtype="F32", key="0", shape=(2, 3))},
            data_pkl=b"\x80\x02}r\xff\xff\xff\x7fX\x01\x00\x00\x00aK\x01u.")
    crafted("stride_zero_expand_128M", {"w": dict(dtype="F32", key="0", shape=(2 ** 27,), stride=(0,))})
    return benign, hostile, malformed


def perf_corpus(d, quick):
    out = {}
    def make(name, tensors):
        p = os.path.join(d, name + ".pt"); torch.save(tensors, p); out[name] = p
    make("64MB_as_64_tensors", {f"t{i}": torch.randn(262144) for i in range(64)})
    if not quick:
        make("512MB_as_8_tensors", {f"t{i}": torch.randn(16 * 1024 * 1024) for i in range(8)})
        make("512MB_single_tensor", {"w": torch.randn(128 * 1024 * 1024)})
    return out


def classify(name, bucket, cand, res, dst, ref):
    valid, same = check_output(dst, ref if bucket == "benign" else None)
    wrote = os.path.exists(dst)
    if res["killed"]:
        outcome = "killed:" + res["killed"]
    elif wrote and not valid:
        outcome = "INVALID_OUTPUT"
    elif wrote:
        outcome = "converted" if (bucket != "benign" or same) else "WRONG_VALUES"
    elif res["exit"] in (1, 2, 3) and "Traceback" not in res["out"]:
        outcome = "refused"
    else:
        outcome = "crash"
    return outcome


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=os.path.join(HERE, "convert-results.json"))
    ap.add_argument("--markdown", default=os.path.join(HERE, "CONVERT-RESULTS.md"))
    ap.add_argument("--quick", action="store_true")
    ns = ap.parse_args()
    import modelgate
    d = tempfile.mkdtemp(prefix="mgconv-")
    try:
        benign, hostile, malformed = build(d)
        buckets = {"benign": benign, "hostile": hostile, "malformed": malformed}
        results = collections.OrderedDict()
        for bucket, files in buckets.items():
            for name, src in files.items():
                ref = reference_tensors(src) if bucket == "benign" else None
                for cand, mk in CANDIDATES.items():
                    dst = os.path.join(d, f"{cand}-{name}.safetensors")
                    res = run(mk(src, dst))
                    oc = classify(name, bucket, cand, res, dst, ref)
                    results[(bucket, name, cand)] = {"outcome": oc, "seconds": res["seconds"], "peak_mb": res["peak_mb"]}
                    if os.path.exists(dst):
                        os.remove(dst)
                    print(f"{bucket:9} {name:32} {cand:11} {oc:18} {res['seconds']:6.2f}s {res['peak_mb']:5}MB", flush=True)
        perf = collections.OrderedDict()
        for name, src in perf_corpus(d, ns.quick).items():
            size = round(os.path.getsize(src) / 2 ** 20)
            for cand, mk in CANDIDATES.items():
                runs = []
                for _ in range(3):
                    dst = os.path.join(d, f"perf-{cand}.safetensors")
                    res = run(mk(src, dst)); ok, _ = check_output(dst); runs.append((res, ok))
                    if os.path.exists(dst):
                        os.remove(dst)
                secs = sorted(r["seconds"] for r, _ in runs)
                perf[(name, cand)] = {"size_mb": size, "median_s": secs[1], "peak_mb": max(r["peak_mb"] for r, _ in runs),
                                      "all_valid": all(ok for _, ok in runs)}
                print(f"perf {name:24} {cand:11} median {secs[1]:6.2f}s peak {perf[(name, cand)]['peak_mb']}MB valid={perf[(name, cand)]['all_valid']}", flush=True)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    write_reports(ns, results, perf, modelgate.__version__)


def write_reports(ns, results, perf, mg_version):
    env = {"python": platform.python_version(), "os": platform.system(), "torch": torch.__version__.split("+")[0],
           "modelgate": mg_version, "cpus": os.cpu_count()}
    import safetensors
    env["safetensors"] = safetensors.__version__
    data = {"environment": env,
            "cases": [{"bucket": b, "case": n, "tool": c, **v} for (b, n, c), v in results.items()],
            "speed": [{"case": n, "tool": c, **v} for (n, c), v in perf.items()]}
    with open(ns.json, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1)
    tools = list(CANDIDATES)
    lines = ["# Converter benchmark results", "",
             f"ModelGate {env['modelgate']}, torch {env['torch']} (CPU), safetensors {env['safetensors']}, "
             f"Python {env['python']}, {env['os']}, {env['cpus']} CPUs. See `convert_bench.py` for what is measured and the limits.", ""]
    def count(bucket, tool, *outcomes):
        return sum(1 for (b, n, c), v in results.items() if b == bucket and c == tool and v["outcome"] in outcomes)
    total = {b: len({n for (bb, n, c) in results if bb == b}) for b in ("benign", "hostile", "malformed")}
    lines += ["## Summary", "", "| | " + " | ".join(tools) + " |", "|---|" + "---|" * len(tools)]
    lines.append(f"| Benign checkpoints converted bit-exactly (of {total['benign']}) | " + " | ".join(str(count('benign', t, 'converted')) for t in tools) + " |")
    lines.append(f"| Benign: wrong values or invalid output | " + " | ".join(str(count('benign', t, 'WRONG_VALUES', 'INVALID_OUTPUT')) for t in tools) + " |")
    lines.append(f"| Malicious checkpoints refused, nothing written (of {total['hostile']}) | " + " | ".join(str(count('hostile', t, 'refused')) for t in tools) + " |")
    lines.append(f"| Malicious checkpoints that produced an output file | " + " | ".join(str(count('hostile', t, 'converted')) for t in tools) + " |")
    lines.append(f"| Malformed: clean refusal (of {total['malformed']}) | " + " | ".join(str(count('malformed', t, 'refused')) for t in tools) + " |")
    lines.append(f"| Malformed: valid file produced | " + " | ".join(str(count('malformed', t, 'converted')) for t in tools) + " |")
    lines.append(f"| Malformed: unclean (crash, timeout, killed, invalid output) | " + " | ".join(str(count('malformed', t, 'crash', 'INVALID_OUTPUT', 'killed:memory', 'killed:timeout')) for t in tools) + " |")
    lines += ["", "## Every case", "", "| Bucket | Case | " + " | ".join(tools) + " |", "|---|---|" + "---|" * len(tools)]
    for (b, n) in dict.fromkeys((b, n) for (b, n, c) in results):
        lines.append(f"| {b} | {n} | " + " | ".join(results[(b, n, t)]["outcome"] for t in tools) + " |")
    lines += ["", "## Speed and memory (median of 3 runs; peak memory is the maximum over the process tree)", "",
              "| Checkpoint | Size | " + " | ".join(f"{t} time | {t} peak MB" for t in tools) + " |", "|---|---|" + "---|---|" * len(tools)]
    for n in dict.fromkeys(n for (n, c) in perf):
        row = f"| {n} | {perf[(n, tools[0])]['size_mb']} MB | "
        row += " | ".join(f"{perf[(n, t)]['median_s']} s | {perf[(n, t)]['peak_mb']}" + ("" if perf[(n, t)]['all_valid'] else " (INVALID)") for t in tools) + " |"
        lines.append(row)
    with open(ns.markdown, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote", os.path.basename(ns.json), "and", os.path.basename(ns.markdown))


if __name__ == "__main__":
    main()
