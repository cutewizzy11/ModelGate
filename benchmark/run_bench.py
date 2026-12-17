"""Run ModelGate, picklescan, fickling and ModelScan over the corpus and tabulate the results.

    python benchmark/run_bench.py [--corpus DIR] [--json results.json] [--markdown BENCHMARK-results.md]

Nothing in the corpus is ever unpickled: every tool is run in static-scan mode only. Each tool is
run as its own command-line program, one file at a time, with stdin closed and a timeout, exactly
as a user or CI job would run it.

Verdict mapping (per file):
  clean     exit 0, no traceback
  flagged   exit 1 (ModelGate: 1 = suspicious, 2 = unsafe)
  error     any other exit code, or a Python traceback in the output
  timeout   exceeded the time limit
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TIMEOUT = 240


def tool_commands(bindir):
    exe = lambda n: os.path.join(bindir, n + (".exe" if os.name == "nt" else ""))
    return {
        "modelgate": lambda f: [sys.executable, "-m", "modelgate", "scan", f],
        "picklescan": lambda f: [exe("picklescan"), "-p", f],
        "fickling": lambda f: [exe("fickling"), "--check-safety", f],
        "modelscan": lambda f: [exe("modelscan"), "-p", f],
    }


FICKLING_UNSAFE = {"LIKELY_UNSAFE", "LIKELY_OVERTLY_MALICIOUS", "OVERTLY_MALICIOUS"}


def run_one(tool, cmd, path):
    argv = cmd(path)
    jpath = None
    if tool == "fickling":      # fickling writes a results file into the cwd unless told otherwise
        fd, jpath = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        argv = argv[:-1] + ["--json-output", jpath, argv[-1]]
    env = dict(os.environ, PYTHONUTF8="1", PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    t0 = time.time()
    try:
        p = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=TIMEOUT, env=env)
    except subprocess.TimeoutExpired:
        return {"verdict": "timeout", "rc": None, "seconds": TIMEOUT, "note": ""}
    finally:
        severity_name = None
        if jpath:
            try:
                with open(jpath, encoding="utf-8") as fh:
                    severity_name = json.load(fh).get("severity")
            except (OSError, ValueError):
                pass
            try:
                os.remove(jpath)
            except OSError:
                pass
    dt = time.time() - t0
    out = (p.stdout or "") + (p.stderr or "")
    tb = "Traceback (most recent call last)" in out
    if tb:
        verdict = "error"
    elif p.returncode == 0:
        verdict = "clean"
    elif p.returncode == 1:
        verdict = "flagged"
    elif tool == "modelgate" and p.returncode == 2:
        verdict = "flagged"
    else:
        verdict = "error"
    res = {"verdict": verdict, "rc": p.returncode, "seconds": round(dt, 2),
           "note": "traceback" if tb else ""}      # raw output is not saved: it contains local paths
    if severity_name:
        res["severity"] = severity_name
    return res


def version_of(bindir, tool):
    if tool == "modelgate":
        sys.path.insert(0, ROOT)
        import modelgate
        return modelgate.__version__
    py = os.path.join(bindir, "python" + (".exe" if os.name == "nt" else ""))
    r = subprocess.run([py, "-m", "pip", "show", tool], capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if line.startswith("Version:"):
            return line.split(":", 1)[1].strip()
    return "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=os.path.join(HERE, "corpus"))
    ap.add_argument("--bindir", default=os.path.dirname(sys.executable), help="folder holding the tool executables")
    ap.add_argument("--json", default=os.path.join(HERE, "results.json"))
    ap.add_argument("--markdown", default=os.path.join(HERE, "RESULTS.md"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tools", default="modelgate,picklescan,fickling,modelscan")
    ns = ap.parse_args()

    manifest = json.load(open(os.path.join(ns.corpus, "manifest.json")))
    tools = {t: c for t, c in tool_commands(ns.bindir).items() if t in ns.tools.split(",")}
    versions = {t: version_of(ns.bindir, t) for t in tools}
    jobs = [(t, m) for m in manifest if m["category"] != "speed" for t in tools]
    results = {}

    def work(job):
        t, m = job
        return t, m["file"], run_one(t, tools[t], os.path.join(ns.corpus, m["file"]))

    print(f"running {len(jobs)} scans with {ns.workers} workers ...", flush=True)
    with ThreadPoolExecutor(ns.workers) as ex:
        for t, f, r in ex.map(work, jobs):
            results.setdefault(t, {})[f] = r
    # Speed file: one at a time, alone, so timings are not distorted by other scans.
    for m in manifest:
        if m["category"] == "speed":
            for t in tools:
                results.setdefault(t, {})[m["file"]] = run_one(t, tools[t], os.path.join(ns.corpus, m["file"]))
                print(f"  speed {t}: {results[t][m['file']]['seconds']} s", flush=True)

    json.dump({"versions": versions, "python": sys.version.split()[0], "results": results, "manifest": manifest},
              open(ns.json, "w"), indent=1)
    write_markdown(ns.markdown, versions, results, manifest)
    print("wrote", ns.json, "and", ns.markdown)


def add_fickling_strict_view(results, versions):
    """fickling's own exit code flags anything above LIKELY_SAFE (very strict). Also show the
    result when only LIKELY_UNSAFE or worse counts, so the comparison is not unfair to it."""
    if "fickling" not in results:
        return
    view = {}
    for f, r in results["fickling"].items():
        v = dict(r)
        if r["verdict"] == "flagged" and r.get("severity") and r["severity"] not in FICKLING_UNSAFE:
            v["verdict"] = "clean"
        view[f] = v
    results["fickling (>= likely unsafe)"] = view
    versions["fickling (>= likely unsafe)"] = versions["fickling"]


def write_markdown(path, versions, results, manifest):
    add_fickling_strict_view(results, versions)
    tools = list(results)
    by_cat = {}
    for m in manifest:
        by_cat.setdefault(m["category"], []).append(m)
    L = []
    L.append("## Results\n")
    L.append("Tools: " + ", ".join(f"{t} {versions[t]}" for t in tools) + f". Python {sys.version.split()[0]}.\n")

    def row(label, files, cell):
        return f"| {label} | {len(files)} | " + " | ".join(cell(t, files) for t in tools) + " |"

    head = "| | files | " + " | ".join(tools) + " |\n|---|---|" + "---|" * len(tools)
    L.append("### Detection of harmless textbook payloads (higher is better)\n")
    L.append(head)
    for cat in ("malicious-direct", "malicious-in-model", "malicious-zip", "malicious-npy"):
        files = [m["file"] for m in by_cat.get(cat, [])]
        if files:
            L.append(row(cat, files, lambda t, fs: f"{sum(results[t][f]['verdict'] == 'flagged' for f in fs)}/{len(fs)}"))
    mal = [m["file"] for m in manifest if m["label"] == "malicious"]
    L.append(row("**all malicious**", mal, lambda t, fs: f"**{sum(results[t][f]['verdict'] == 'flagged' for f in fs)}/{len(fs)}**"))

    L.append("\n### False alarms on benign files (lower is better)\n")
    L.append(head)
    for cat in ("benign-plain", "benign-numpy", "benign-torch-style", "benign-stdlib-classes", "benign-user-class"):
        files = [m["file"] for m in by_cat.get(cat, [])]
        if files:
            L.append(row(cat, files, lambda t, fs: f"{sum(results[t][f]['verdict'] == 'flagged' for f in fs)}/{len(fs)}"))

    L.append("\n### Robustness on malformed input (crashes, hangs)\n")
    L.append(head)
    rob = [m["file"] for m in by_cat.get("robustness", [])]
    L.append(row("errors or timeouts", rob, lambda t, fs: f"{sum(results[t][f]['verdict'] in ('error', 'timeout') for f in fs)}/{len(fs)}"))
    L.append(row("flagged as not clean", rob, lambda t, fs: f"{sum(results[t][f]['verdict'] == 'flagged' for f in fs)}/{len(fs)}"))

    L.append("\n### Per-file detail for malformed inputs\n")
    L.append("| file | " + " | ".join(tools) + " |\n|---|" + "---|" * len(tools))
    for f in rob:
        L.append(f"| {f} | " + " | ".join(results[t][f]["verdict"] for t in tools) + " |")

    L.append("\n### Speed on one 14 MB benign pickle (seconds, run alone)\n")
    sp = [m["file"] for m in by_cat.get("speed", [])]
    if sp:
        L.append("| " + " | ".join(tools) + " |\n|" + "---|" * len(tools))
        L.append("| " + " | ".join(str(results[t][sp[0]]["seconds"]) + (" (" + results[t][sp[0]]["verdict"] + ")") for t in tools) + " |")

    L.append("\n### Every miss and every false alarm, by file\n")
    L.append("| file | label | " + " | ".join(tools) + " |\n|---|---|" + "---|" * len(tools))
    for m in manifest:
        if m["label"] == "malformed" or m["category"] == "speed":
            continue
        verdicts = [results[t][m["file"]]["verdict"] for t in tools]
        wrong = [v != "flagged" for v in verdicts] if m["label"] == "malicious" else [v != "clean" for v in verdicts]
        if any(wrong):
            L.append(f"| {m['file']} | {m['label']} | " + " | ".join(verdicts) + " |")
    open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
