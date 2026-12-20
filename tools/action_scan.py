"""Entry point of the ModelGate GitHub Action. Standard library only.

Inputs arrive as environment variables (MG_*), never spliced into a shell command, and are validated here:
a value that looks like an option, or an output path that escapes the workspace, is refused.
Writes the step outputs and a job summary, prints ModelGate's own report, and exits with its exit code.
"""
import os
import re
import subprocess
import sys

FAIL_ON = ("suspicious", "unsafe")


def fail(message):
    print(f"::error title=ModelGate action::{message}")
    return 3


def words(value):
    return value.split() if value else []


def build_command(env):
    """Return (argv, sarif_path_or_None) or raise ValueError with a message for the user."""
    paths = words(env.get("MG_PATH", ".")) or ["."]
    fail_on = (env.get("MG_FAIL_ON") or "suspicious").strip()
    if fail_on not in FAIL_ON:
        raise ValueError(f"fail-on must be one of {', '.join(FAIL_ON)}, not {fail_on!r}")
    all_files = (env.get("MG_ALL_FILES") or "false").strip().lower()
    if all_files not in ("true", "false"):
        raise ValueError("all-files must be true or false")
    allow = words(env.get("MG_ALLOW", ""))
    policy = (env.get("MG_POLICY") or "").strip()
    sarif = (env.get("MG_SARIF") or "").strip()

    for label, values in (("path", paths), ("allow", allow), ("policy", [policy] if policy else []),
                          ("sarif-file", [sarif] if sarif else [])):
        for v in values:
            if v.startswith("-"):
                raise ValueError(f"{label} value {v!r} starts with '-', which is not allowed")
    for a in allow:
        if ":" not in a:
            raise ValueError(f"allow entry {a!r} must look like module:name or module:*")
    if sarif:
        norm = os.path.normpath(sarif)
        # isabs() alone misses '/x' and '\\x' on Windows, and drive-relative 'C:x'
        if (os.path.isabs(sarif) or sarif[0] in "/\\" or re.match(r"[A-Za-z]:", sarif)
                or norm == ".." or norm.startswith(".." + os.sep)):
            raise ValueError("sarif-file must be a path inside the workspace")

    argv = [sys.executable, "-m", "modelgate", "scan", "--fail-on", fail_on]
    if all_files == "true":
        argv.append("--all-files")
    for a in allow:
        argv += ["--allow", a]
    if policy:
        argv += ["--policy", policy]
    if sarif:
        argv += ["--sarif", sarif]
    return argv + ["--"] + paths, (sarif or None)


def append(path, text):
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(text)


def main(env=None):
    env = os.environ if env is None else env
    try:
        argv, sarif = build_command(env)
    except ValueError as exc:
        return fail(str(exc))
    proc = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", errors="replace")
    sys.stdout.write(proc.stdout)
    sys.stderr.write(proc.stderr)
    code = proc.returncode
    nothing = code == 3 and "no files were scanned" in proc.stderr
    if nothing:
        print("::notice title=ModelGate::No model or pickle files found in the given paths; nothing to scan.")

    verdict = {0: "no issues found", 1: "suspicious", 2: "unsafe"}.get(code, "nothing scanned" if nothing else "error")
    append(env.get("GITHUB_OUTPUT"), f"exit-code={code}\nsarif-file={sarif if sarif and os.path.exists(sarif) else ''}\n")
    summary = proc.stdout.strip()
    if len(summary) > 20000:
        summary = summary[:20000] + "\n... (truncated)"
    append(env.get("GITHUB_STEP_SUMMARY"), f"### ModelGate: {verdict}\n\n```\n{summary}\n```\n")
    if code in (1, 2):
        print(f"::error title=ModelGate::{verdict}; see the report above")
    return 0 if nothing else code


if __name__ == "__main__":
    sys.exit(main())
