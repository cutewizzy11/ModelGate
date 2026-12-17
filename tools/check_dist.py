"""Fail if a built wheel or sdist contains anything it should not.

Usage: python tools/check_dist.py dist

Wheel: only modelgate/*.py (and py.typed) plus dist-info metadata. No tests, samples or tools.
Sdist: must not ship the 'evil' sample files (they are harmless, but antivirus tools flag them
and a package has no reason to carry them) and must not ship secrets, VCS data or build junk.
"""
import glob
import os
import sys
import tarfile
import zipfile

BAD_PARTS = (".git", ".github", ".env", "__pycache__", "samples", ".venv", "dist/", "fuzz_run")
BAD_SUFFIX = (".pkl", ".pickle", ".pt", ".pth", ".pem", ".key", ".pyc")


def bad(name):
    return any(p in name for p in BAD_PARTS) or name.endswith(BAD_SUFFIX)


def main(d):
    problems = []
    wheels = glob.glob(os.path.join(d, "*.whl"))
    sdists = glob.glob(os.path.join(d, "*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        sys.exit(f"expected exactly one wheel and one sdist in {d}, found {len(wheels)} and {len(sdists)}")
    for n in zipfile.ZipFile(wheels[0]).namelist():
        ok = n.startswith("modelgate/") or ".dist-info/" in n
        if not ok or bad(n):
            problems.append(f"wheel: unexpected file {n}")
    for n in tarfile.open(sdists[0]).getnames():
        if bad(n):
            problems.append(f"sdist: unexpected file {n}")
    if problems:
        sys.exit("\n".join(problems))
    print("dist contents OK:", os.path.basename(wheels[0]), os.path.basename(sdists[0]))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "dist")
