"""Command line: python -m modelgate scan PATH [PATH ...] [options]

Exit codes: 0 nothing found, 1 suspicious, 2 unsafe, 3 usage error or nothing scanned.
"""
import argparse
import json
import os
import sys

from . import __version__
from .policy import parse_allow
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


def main(argv=None):
    ap = argparse.ArgumentParser(prog="modelgate", description="Static pickle scanner (never unpickles).")
    ap.add_argument("command", choices=["scan"])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument("--allow", action="append", default=[], metavar="MODULE:NAME",
                    help="extend the allow list (repeatable; MODULE:* allows a whole module)")
    ap.add_argument("--fail-on", choices=["suspicious", "unsafe"], default="suspicious",
                    help="lowest verdict that gives a non-zero exit code (default: suspicious)")
    ap.add_argument("--all-files", action="store_true", help="when given a directory, scan every file")
    ap.add_argument("--version", action="version", version=__version__)
    ns = ap.parse_args(argv)

    try:
        allow = parse_allow(ns.allow)
    except ValueError as exc:
        print(f"modelgate: {exc}", file=sys.stderr)
        return 3

    reports = []
    for path in _paths(ns.paths, ns.all_files):
        reports.extend(scan_file(path, allow=allow))
    if not reports:
        print("modelgate: no files were scanned", file=sys.stderr)
        return 3

    if ns.json:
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
