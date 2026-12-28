"""Command line: python -m modelgate scan PATH|hf:org/model [...] | load PATH  [options]

Exit codes: 0 nothing found / loaded, 1 suspicious / refused, 2 unsafe / refused as unsafe,
3 usage error or nothing scanned.
"""
import argparse
import json
import os
import sys

from . import __version__
from .policy import load_policy, parse_allow, PRESETS
from .scanner import scan_file

EXTS = (".pkl", ".pickle", ".pt", ".pth", ".bin", ".ckpt", ".npy", ".npz")
_WORST = {"unsafe": 2, "suspicious": 1, "no-issues-found": 0}


def clean(text):
    """Escape control characters so a hostile name cannot forge or hide terminal output."""
    return "".join(c if c.isprintable() else ascii(c)[1:-1] for c in str(text))


def _paths(args, all_files):
    for p in args:
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                for name in sorted(files):
                    if all_files or name.lower().endswith(EXTS):
                        yield os.path.join(root, name)
        else:
            yield p


def _describe(obj):
    """A short, safe description of a loaded object (never prints a huge or hostile repr)."""
    kind = type(obj).__module__ + "." + type(obj).__qualname__
    if isinstance(obj, dict):
        keys = [clean(k)[:40] for k in list(obj)[:8]]
        return f"{kind} with {len(obj)} keys, first: {keys}"
    if isinstance(obj, (list, tuple, set, frozenset)):
        return f"{kind} with {len(obj)} items"
    if isinstance(obj, (str, bytes)):
        return f"{kind} of length {len(obj)}"
    return kind


def _limits(ns):
    """Limits from --sandbox / --limit-* (or None when no sandbox was asked for). Raises ValueError."""
    if not (ns.sandbox or ns.limit_memory is not None or ns.limit_cpu is not None or ns.limit_time is not None):
        return None
    from .sandbox import Limits
    return Limits(memory_mb=ns.limit_memory if ns.limit_memory is not None else 1024,
                  cpu_seconds=ns.limit_cpu if ns.limit_cpu is not None else 30,
                  wall_seconds=ns.limit_time if ns.limit_time is not None else 60)


def _load(ns, allow):
    from .verified import LoadRefused, load_verified
    if len(ns.paths) != 1:
        print("modelgate: load takes exactly one file", file=sys.stderr)
        return 3
    path = ns.paths[0]
    try:
        limits = _limits(ns)
    except ValueError as exc:
        print(f"modelgate: {exc}", file=sys.stderr)
        return 3
    try:
        obj, rep = load_verified(path, allow=allow, max_bytes=int((ns.max_size or 512) * 1024 * 1024),
                                 expect_sha256=ns.expect_sha256, allow_suspicious=ns.allow_suspicious,
                                 limits=limits)
    except LoadRefused as exc:
        rep = exc.report
        if ns.json:
            print(json.dumps({"modelgate": __version__, "loaded": False, "reason": str(exc),
                              "report": rep.as_dict() if rep else None}, indent=2))
        else:
            print(f"REFUSED  {clean(path)}: {clean(exc)}")
            for f in (rep.findings if rep else []):
                print(f"    {f.severity:10} {f.kind:14} @{f.offset}: {clean(f.detail)}")
        return exc.code
    if ns.json:
        print(json.dumps({"modelgate": __version__, "loaded": True, "sha256": rep.sha256,
                          "verdict": rep.verdict, "sandbox": limits.describe() if limits else None,
                          "object": _describe(obj)}, indent=2))
    else:
        print(f"LOADED   {clean(path)}  sha256={rep.sha256}")
        if limits:
            print(f"    sandboxed: {limits.describe()}")
        print(f"    scan: {rep.verdict}; object: {_describe(obj)}")
    return 0


def _convert(ns, allow):
    from .convert import ConvertError, convert, parse_metadata
    if len(ns.paths) != 1 or not ns.output:
        print("modelgate: convert needs one input (a file, or a model folder) and -o OUTPUT (a .safetensors file, or a folder)", file=sys.stderr)
        return 3
    try:
        meta = parse_metadata(ns.metadata)
    except ValueError as exc:
        print(f"modelgate: {exc}", file=sys.stderr)
        return 3
    src = ns.paths[0]
    try:
        limits = _limits(ns)
    except ValueError as exc:
        print(f"modelgate: {exc}", file=sys.stderr)
        return 3
    kw = {}
    if os.path.isdir(src) and not ns.json:
        kw["progress"] = lambda i, n, name: print(f"[{i}/{n}] {clean(name)}", file=sys.stderr, flush=True)
    try:
        if kw:
            from .shards import convert_dir
            res = convert_dir(src, ns.output, allow=allow, allow_suspicious=ns.allow_suspicious, metadata=meta,
                              force=ns.force, max_bytes=int((ns.max_size or 8192) * 1024 * 1024), **kw)
        else:
            res = convert(src, ns.output, allow=allow, allow_suspicious=ns.allow_suspicious, key=ns.key,
                          metadata=meta, force=ns.force, max_bytes=int((ns.max_size or 8192) * 1024 * 1024),
                          limits=limits)
    except ConvertError as exc:
        rep = exc.report
        if ns.json:
            print(json.dumps({"modelgate": __version__, "converted": False, "reason": str(exc),
                              "report": rep.as_dict() if rep else None}, indent=2))
        else:
            print(f"REFUSED  {clean(src)}: {clean(exc)}")
            for f in (rep.findings if rep else []):
                print(f"    {f.severity:10} {f.kind:14} @{f.offset}: {clean(f.detail)}")
        return exc.code
    if ns.json:
        d = res.as_dict()
        d["skipped"] = [clean(x) for x in d["skipped"]]
        for sh in d.get("shards", []):
            sh["source"], sh["output"] = clean(sh["source"]), clean(sh["output"])
        print(json.dumps({"modelgate": __version__, "converted": True, "output": ns.output, **d}, indent=2))
    else:
        print(f"CONVERTED  {clean(src)} -> {clean(ns.output)}")
        print(f"    {res.tensors} tensors, {res.data_bytes} bytes of data, source {res.source_format}, scan: {res.scan}")
        if getattr(res, "shards", None):
            for sh in res.shards:
                print(f"    {clean(sh['source'])} -> {clean(sh['output'])}  ({sh['tensors']} tensors, {sh['data_bytes']} bytes)")
            if res.copied:
                print(f"    copied: {', '.join(res.copied)}")
            for item in res.not_copied:
                print(f"    NOT copied: {item['file']} ({item['reason']})")
            if res.needs_custom_code:
                print("    note: the config names custom Python code (auto_map). That code was not copied or "
                      "checked; do not load with trust_remote_code unless you have read it.")
            print("    sha256 of every source and output file is in modelgate-manifest.json")
        else:
            print(f"    source sha256 {res.source_sha256}")
            print(f"    output sha256 {res.output_sha256}")
        if res.skipped:
            shown = ", ".join(clean(x)[:40] for x in res.skipped[:10])
            more = f" and {len(res.skipped) - 10} more" if len(res.skipped) > 10 else ""
            print(f"    skipped {len(res.skipped)} non-tensor entries: {shown}{more}")
    return 0


def _imports(ns, allow):
    from .allowlist import draft, review
    reports = []
    for path in _paths(ns.paths, ns.all_files):
        if path.startswith("hf:") and not os.path.exists(path):
            print("modelgate: imports takes local files; download the model first", file=sys.stderr)
            return 3
        reports.extend(scan_file(path, allow=allow))
    if not reports:
        print("modelgate: no files were scanned", file=sys.stderr)
        return 3
    entries = review(reports, allow)
    # everything scan would report apart from the imports listed here: an allow list does not clear these
    others = [(r.source, f) for r in reports for f in r.findings if f.kind != "import" and f.severity != "info"]
    unsafe = any(r.verdict == "unsafe" for r in reports)

    if ns.json:
        print(json.dumps({"modelgate": __version__, "imports": entries,
                          "other_findings": [{"source": s, **f.as_dict()} for s, f in others]}, indent=2))
    else:
        if not entries:
            print("The scan found that this imports nothing.")
        for e in entries:
            print(f"{e['status'].upper():8} {clean(e['module'])}:{clean(e['name'])}  ({clean(e['reason'])})")
        for source, f in others:
            print(f"ALSO     {clean(source)}: {f.kind}: {clean(f.detail)}")
        if others:
            print("The list above may be incomplete, and adding to the allow list does not clear the ALSO lines.")
        if any(e["status"] == "review" for e in entries):
            print("Importing a name runs its module's code. Allow only modules you know and trust.")

    if ns.output:
        if unsafe:
            print("modelgate: the file is unsafe; no draft written", file=sys.stderr)
        else:
            if any(os.path.exists(ns.output) and os.path.exists(p) and os.path.samefile(ns.output, p)
                   for p in [r.source.split("::")[0] for r in reports]):
                print("modelgate: the draft cannot overwrite a file being checked", file=sys.stderr)
                return 3
            try:
                with open(ns.output, "w" if ns.force else "x", encoding="utf-8") as fh:
                    json.dump(draft(entries), fh, indent=2)
                    fh.write("\n")
            except OSError as exc:
                print(f"modelgate: cannot write {clean(ns.output)}: {clean(exc.strerror or exc)} "
                      "(--force overwrites)", file=sys.stderr)
                return 3
            print(f"Draft written to {clean(ns.output)}. It approves nothing: move the names you trust "
                  'from "review" to "allow" and delete "review", then pass it with --policy.', file=sys.stderr)

    if unsafe:
        return 2
    return 1 if others or any(e["status"] != "allowed" for e in entries) else 0


def _make_output_safe():
    """Never let a hostile name crash the report: escape what the console cannot encode.

    A file can put any Unicode in a module name or an error message; on a cp1252 Windows console
    printing it raised UnicodeEncodeError and the user saw a traceback instead of the verdict.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError):
            pass


def main(argv=None):
    _make_output_safe()
    ap = argparse.ArgumentParser(
        prog="modelgate",
        description="Pickle scanner (never unpickles) and verified loader. "
                    "'scan' checks files; 'load' scans then loads one file through the allow-list loader; "
                    "'imports' lists what files import and can draft an allow list for you to review.")
    ap.add_argument("command", choices=["scan", "load", "convert", "imports"])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--max-size", type=float, default=None, metavar="MIB",
                    help="load: refuse files larger than this many MiB (default 512); "
                         "convert: refuse checkpoints with more tensor data than this (default 8192); "
                         "scan hf:: total download limit (default 2048)")
    ap.add_argument("-o", "--output", metavar="FILE", help="convert: the .safetensors file to write, or the output folder when the input is a model folder; "
                         "imports: write a draft allow list here")
    ap.add_argument("--key", metavar="NAME", help="convert: take the tensors from this entry of the checkpoint dict")
    ap.add_argument("--metadata", action="append", default=[], metavar="KEY=VALUE",
                    help="convert: add a metadata entry to the safetensors header (repeatable)")
    ap.add_argument("--force", action="store_true", help="convert, imports: overwrite an existing output file")
    ap.add_argument("--sandbox", action="store_true",
                    help="load (and convert of a plain pickle): unpickle in a child process with memory, CPU and "
                         "time limits (defaults 1024 MiB, 30 s CPU, 60 s wall clock)")
    ap.add_argument("--limit-memory", type=int, default=None, metavar="MIB", help="sandbox memory limit in MiB (implies --sandbox)")
    ap.add_argument("--limit-cpu", type=int, default=None, metavar="SEC", help="sandbox CPU-time limit in seconds (implies --sandbox)")
    ap.add_argument("--limit-time", type=int, default=None, metavar="SEC", help="sandbox wall-clock limit in seconds (implies --sandbox)")
    ap.add_argument("--expect-sha256", metavar="HEX",
                    help="load: refuse unless the file has exactly this sha256")
    ap.add_argument("--allow-suspicious", action="store_true",
                    help="load: also load files whose verdict is only 'suspicious' (review findings first)")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument("--allow", action="append", default=[], metavar="MODULE:NAME",
                    help="extend the allow list (repeatable; MODULE:* allows a whole module)")
    ap.add_argument("--fail-on", choices=["suspicious", "unsafe"], default="suspicious",
                    help="lowest verdict that gives a non-zero exit code (default: suspicious)")
    ap.add_argument("--preset", action="append", default=[], metavar="NAME",
                    help="add a built-in opt-in allow list (repeatable): " + ", ".join(sorted(PRESETS)))
    ap.add_argument("--policy", metavar="FILE",
                    help='JSON policy file: {"presets": [...], "allow": ["module:name", ...]}')
    ap.add_argument("--sarif", metavar="FILE",
                    help="scan: also write SARIF 2.1.0 results to FILE ('-' = stdout instead of the normal output)")
    ap.add_argument("--all-files", action="store_true", help="when given a directory, scan every file")
    ap.add_argument("--version", action="version", version=__version__)
    ns = ap.parse_args(argv)

    try:
        if ns.policy:
            allow = load_policy(ns.policy, ns.allow, ns.preset)
        else:
            allow = parse_allow(ns.allow, ns.preset)
    except ValueError as exc:
        print(f"modelgate: {exc}", file=sys.stderr)
        return 3

    if ns.command == "load":
        return _load(ns, allow)
    if ns.command == "convert":
        return _convert(ns, allow)
    if ns.command == "imports":
        return _imports(ns, allow)

    reports = []
    for path in _paths(ns.paths, ns.all_files):
        if path.startswith("hf:") and not os.path.exists(path):
            from .hub import DEFAULT_MAX_BYTES, HubError, scan_hub
            budget = DEFAULT_MAX_BYTES if ns.max_size is None else int(ns.max_size * 1024 * 1024)
            try:
                found = scan_hub(path, EXTS, allow=allow, all_files=ns.all_files, max_bytes=budget)
            except HubError as exc:
                print(f"modelgate: {clean(exc)}", file=sys.stderr)
                return 3
            if not found:
                print(f"modelgate: {clean(path)} has no pickle-bearing files (--all-files scans everything)",
                      file=sys.stderr)
            reports.extend(found)
        else:
            reports.extend(scan_file(path, allow=allow))
    if not reports:
        print("modelgate: no files were scanned", file=sys.stderr)
        return 3

    if ns.sarif:
        from .sarif import to_sarif
        doc = json.dumps(to_sarif(reports, __version__), indent=2)
        if ns.sarif == "-":
            print(doc)
        else:
            with open(ns.sarif, "w", encoding="utf-8") as fh:
                fh.write(doc + "\n")
    if ns.sarif == "-":
        pass
    elif ns.json:
        print(json.dumps({"modelgate": __version__, "reports": [r.as_dict() for r in reports]}, indent=2))
    else:
        for r in reports:
            print(f"{r.verdict.upper():16} {clean(r.source)}  ({r.opcodes} opcodes)")
            for f in r.findings:
                flag = " [called]" if f.called else ""
                print(f"    {f.severity:10} {f.kind:14} @{f.offset}: {clean(f.detail)}{flag}")

    worst = max(_WORST[r.verdict] for r in reports)
    threshold = 1 if ns.fail_on == "suspicious" else 2
    return worst if worst >= threshold else 0


if __name__ == "__main__":
    sys.exit(main())
