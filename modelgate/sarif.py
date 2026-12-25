"""SARIF 2.1.0 output, so findings show up in GitHub code scanning and other SARIF viewers.

    python -m modelgate scan models/ --sarif results.sarif
"""
import hashlib
import os
import re
from urllib.parse import quote

SCHEMA = "https://json.schemastore.org/sarif-2.1.0.json"
INFO_URI = "https://github.com/cutewizzy11/ModelGate"

_LEVEL = {"dangerous": "error", "suspicious": "warning", "info": "note"}
_ORDER = {"info": 0, "suspicious": 1, "dangerous": 2}
_SECURITY_SEVERITY = {"dangerous": "9.0", "suspicious": "5.0", "info": "1.0"}

_RULES = {
    "import": "A pickle imports a global that is dangerous or not on the allow list.",
    "dynamic-import": "A pickle builds an import target at load time that cannot be resolved statically.",
    "extension-ref": "A pickle uses the extension registry, which hides the import target.",
    "parse-error": "The pickle stream could not be parsed (truncated, corrupt or deliberately malformed).",
    "import-in-unparsed-data": "An import was found in bytes the parser could not read.",
    "risky-token-in-unparsed-data": "A risky name was found in bytes the parser could not read.",
    "memo-bomb": "A pickle asks for an absurdly large memo table that can exhaust memory when loaded.",
    "compressed-container": "A compressed file: its contents were not scanned.",
    "encrypted-member": "An encrypted archive member: its contents were not scanned.",
    "too-large": "An archive member exceeded the scan size limit and was not scanned.",
    "io-error": "The file could not be read.",
    "trailing-data": "Unparsed data follows the last pickle.",
    "possible-pickle": "An archive member looks like a pickle but has an unexpected name.",
    "no-pickle": "The file contains no pickle.",
    "npy-no-object": "A NumPy file with no object arrays, so it holds no pickle.",
    "empty-file": "The file is empty.",
    "safetensors": "A valid safetensors file: it holds tensors and no pickle.",
    "changed-during-scan": "The file was modified or replaced while it was being scanned, so the result may not describe what is on disk. Scan it again.",
    "not-scanned": "A file in a remote repository was not downloaded and scanned in full, so nothing is known about it.",
    "argument-type": "A container class such as collections.OrderedDict is called with a string, bytes or another call's result. Pickle never writes that; the file may rely on the name being replaced by code that runs the argument.",
    "embedded-code": "A string inside the pickle is Python source code. A model file has no reason to carry code; it can be run through an overwritten module or a custom class.",
    "git-lfs-pointer": "A Git LFS pointer (a few lines of text), not the model itself; fetch and scan the real file.",
}

_MD = re.compile(r"([\\`*_{}\[\]<>()#+!|~])")


def _safe_text(text):
    """Make hostile names harmless in viewers that render markdown: escape control characters
    and markdown/HTML metacharacters."""
    text = "".join(c if c.isprintable() else ascii(c)[1:-1] for c in str(text))
    return _MD.sub(r"\\\1", text)


def _split_source(source):
    """'model.pt::archive/data.pkl' -> ('model.pt', 'archive/data.pkl')."""
    path, sep, member = str(source).partition("::")
    return path, (member if sep else None)


def _uri(path):
    """A relative, forward-slash, percent-encoded URI when the file is under the cwd.

    Relative on purpose: an absolute path would leak the local user name into a public upload."""
    p = os.path.abspath(path)
    try:
        rel = os.path.relpath(p, os.getcwd())
    except ValueError:                      # different drive on Windows
        rel = None
    if rel is None or rel.startswith(".."):
        return quote(p.replace("\\", "/"), safe="/:")
    return quote(rel.replace("\\", "/"), safe="/")


def to_sarif(reports, version):
    used = {}
    results = []
    for r in reports:
        path, member = _split_source(r.source)
        uri = _uri(path)
        for f in r.findings:
            rule_id = "modelgate/" + f.kind
            if _ORDER.get(f.severity, 1) >= _ORDER.get(used.get(f.kind), -1):
                used[f.kind] = f.severity     # the rule's level is the worst severity seen for it
            where = f" in archive member {_safe_text(member)}" if member else ""
            loc = {"artifactLocation": {"uri": uri}, "region": {"startLine": 1, "byteOffset": max(0, int(f.offset)), "byteLength": 1}}
            fp = hashlib.sha256(f"{r.source}|{r.sha256}|{f.kind}|{f.detail}|{f.offset}".encode("utf-8", "replace")).hexdigest()
            result = {
                "ruleId": rule_id,
                "level": _LEVEL.get(f.severity, "warning"),
                "message": {"text": f"{_safe_text(f.detail)} (byte offset {int(f.offset)}{where})"},
                "locations": [{"physicalLocation": loc}],
                "partialFingerprints": {"modelgateFinding/v1": fp},
            }
            if member:
                result["locations"][0]["logicalLocations"] = [{"name": _safe_text(member), "kind": "member"}]
            results.append(result)
    rules = []
    for kind in sorted(used):
        rules.append({
            "id": "modelgate/" + kind,
            "shortDescription": {"text": kind},
            "fullDescription": {"text": _RULES.get(kind, kind)},
            "defaultConfiguration": {"level": _LEVEL.get(used[kind], "warning")},
            "properties": {"tags": ["security", "pickle"], "security-severity": _SECURITY_SEVERITY.get(used[kind], "5.0")},
        })
    return {
        "$schema": SCHEMA,
        "version": "2.1.0",
        "runs": [{
            "tool": {"driver": {"name": "ModelGate", "version": version, "informationUri": INFO_URI, "rules": rules}},
            "results": results,
        }],
    }
