"""Scan a model on the Hugging Face Hub by name, without cloning it.

    modelgate scan hf:org/model
    modelgate scan hf:org/model@<branch, tag or commit>

The revision is resolved to a commit first, so the listing and every download come from the same
snapshot. Files are fetched one at a time into a temporary folder, scanned and deleted. Nothing is
unpickled. A file that cannot be fetched in full is reported as suspicious, never as clean.
Only public repositories: no token is read or sent.
"""
import hashlib
import http.client
import json
import os
import re
import tempfile
import urllib.parse
import urllib.request

from . import __version__
from .scanner import Finding, Report, scan_file

HOST = "https://huggingface.co"
DEFAULT_MAX_BYTES = 2 << 30          # total downloaded per repository
_MAX_API_BYTES = 20 * 1024 * 1024
_MAX_PAGES = 100
_PART = r"[A-Za-z0-9_][A-Za-z0-9_.\-]{0,95}"
_SPEC = re.compile(rf"hf:(?P<repo>{_PART}(?:/{_PART})?)(?:@(?P<rev>[A-Za-z0-9_][A-Za-z0-9_./\-]{{0,199}}))?")
_NETWORK_ERRORS = (OSError, http.client.HTTPException, ValueError)


class HubError(ValueError):
    """The repository could not be listed; nothing was scanned."""


class _HttpsOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.lower().startswith("https://"):
            raise OSError("refused a redirect to a non-https address")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def parse_spec(spec):
    """'hf:org/model@rev' -> ('org/model', 'rev'). Raises HubError."""
    m = _SPEC.fullmatch(spec)
    if not m or ".." in spec:
        raise HubError(f"not a Hugging Face model name: {spec!r} (expected hf:org/model or hf:org/model@revision)")
    return m["repo"], m["rev"] or "main"


def _open(opener, url):
    req = urllib.request.Request(url, headers={"User-Agent": f"modelgate/{__version__}"})
    return opener.open(req, timeout=60)


def _get_json(opener, url):
    with _open(opener, url) as resp:
        raw = resp.read(_MAX_API_BYTES + 1)
        link = resp.headers.get("Link") or ""
    if len(raw) > _MAX_API_BYTES:
        raise HubError("the Hub's answer is too large")
    nxt = re.search(r'<([^<>]+)>\s*;\s*rel="next"', link)
    return json.loads(raw), nxt[1] if nxt else None


def _list_files(opener, repo, rev):
    """Returns (commit sha, [{'path', 'size', 'sha256'}])."""
    try:
        info, _ = _get_json(opener, f"{HOST}/api/models/{repo}/revision/{urllib.parse.quote(rev, safe='')}")
        commit = info.get("sha") if isinstance(info, dict) else None
        if not (isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}", commit)):
            raise HubError("the Hub did not name a commit for that revision")
        url, files = f"{HOST}/api/models/{repo}/tree/{commit}?recursive=true", []
        for _ in range(_MAX_PAGES):
            page, url = _get_json(opener, url)
            for entry in page:
                if entry.get("type") != "file":
                    continue
                path, size = entry.get("path"), entry.get("size")
                if not isinstance(path, str) or not isinstance(size, int) or size < 0:
                    raise HubError("the Hub's file listing is malformed")
                oid = (entry.get("lfs") or {}).get("oid")
                files.append({"path": path, "size": size, "sha256": oid if isinstance(oid, str) else None})
            if url is None:
                return commit, files
            if not url.startswith(HOST + "/api/"):
                raise HubError("the Hub's next-page link points somewhere else")
        raise HubError("the repository has too many files to list")
    except HubError:
        raise
    except (AttributeError, TypeError, *_NETWORK_ERRORS) as exc:
        raise HubError(f"cannot list {repo}@{rev}: {type(exc).__name__}: {exc}") from exc


def _download(opener, url, dest, size):
    """Stream exactly `size` bytes to `dest`. Returns their sha256."""
    digest, got = hashlib.sha256(), 0
    with _open(opener, url) as resp, open(dest, "wb") as out:
        while got <= size:
            chunk = resp.read(min(1 << 20, size + 1 - got))
            if not chunk:
                break
            got += len(chunk)
            digest.update(chunk)
            out.write(chunk)
    if got != size:
        raise OSError(f"expected {size} bytes, got {'more' if got > size else got}")
    return digest.hexdigest()


def _unscanned(source, why):
    report = Report(source=source)
    report.findings.append(Finding("suspicious", "not-scanned", why))
    return report


def scan_hub(spec, extensions, allow=None, all_files=False, max_bytes=DEFAULT_MAX_BYTES, opener=None):
    """Scan the pickle-bearing files of a Hub model. Returns a list of Reports; raises HubError."""
    repo, rev = parse_spec(spec)
    opener = opener or urllib.request.build_opener(_HttpsOnly)
    commit, files = _list_files(opener, repo, rev)
    reports, used = [], 0
    for index, entry in enumerate(files):
        path, size = entry["path"], entry["size"]
        ext = next((e for e in extensions if path.lower().endswith(e)), None)
        if ext is None and not all_files:
            continue
        source = f"hf:{repo}@{commit}/{path}"
        if used + size > max_bytes:
            reports.append(_unscanned(source, f"{size} bytes would pass the {max_bytes} byte download limit "
                                              f"(raise --max-size)"))
            continue
        used += size
        url = f"{HOST}/{repo}/resolve/{commit}/{urllib.parse.quote(path)}"
        with tempfile.TemporaryDirectory(prefix="modelgate-", ignore_cleanup_errors=True) as tmp:
            local = os.path.join(tmp, f"{index}{ext or '.dat'}")      # never the name the repository chose
            try:
                got = _download(opener, url, local, size)
            except _NETWORK_ERRORS as exc:
                reports.append(_unscanned(source, f"download failed: {type(exc).__name__}: {exc}"))
                continue
            for report in scan_file(local, allow=allow):
                report.source = report.source.replace(local, source, 1)
                for f in report.findings:
                    f.detail = f.detail.replace(local, source)
                if entry["sha256"] and entry["sha256"] != got:
                    report.findings.append(Finding("suspicious", "not-scanned",
                                                   "the downloaded bytes do not match the sha256 the Hub lists"))
                reports.append(report)
    return reports
