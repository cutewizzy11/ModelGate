"""`scan hf:org/model` against a fake Hub. No test touches the network."""
import contextlib
import hashlib
import io
import json
import os
import pickle
import tempfile
import unittest
import zipfile
from unittest import mock

from modelgate import hub
from modelgate.__main__ import EXTS, main

COMMIT = "a" * 40
CLEAN = pickle.dumps({"w": [1.0, 2.0]}, protocol=2)
BAD = b"\x80\x02cos\nsystem\nX\x07\x00\x00\x00echo hi\x85R."          # only ever scanned


class _Resp(io.BytesIO):
    def __init__(self, data, headers=None):
        super().__init__(data)
        self.headers = headers or {}


class FakeHub:
    def __init__(self, files, pages=1, next_link=None, served=None, lfs=None, fail=()):
        self.files, self.pages, self.next_link = files, pages, next_link
        self.served, self.lfs, self.fail, self.urls = served or {}, lfs or {}, set(fail), []

    def open(self, request, timeout=None):
        url = request.full_url
        self.urls.append(url)
        if "/revision/" in url:
            return _Resp(json.dumps({"sha": COMMIT}).encode())
        if "/tree/" in url:
            entries = [{"type": "file", "path": p, "size": len(d),
                        **({"lfs": {"oid": self.lfs[p]}} if p in self.lfs else {})} for p, d in self.files.items()]
            page = int(url.rsplit("page=", 1)[1]) if "page=" in url else 0
            headers = {}
            if page + 1 < self.pages:
                nxt = self.next_link or f"{hub.HOST}/api/models/o/m/tree/{COMMIT}?page={page + 1}"
                headers["Link"] = f'<{nxt}>; rel="next"'
            return _Resp(json.dumps(entries[page::self.pages]).encode(), headers)
        path = url.split(f"/resolve/{COMMIT}/", 1)[1].replace("%20", " ")
        if path in self.fail:
            raise OSError("connection reset")
        return _Resp(self.served.get(path, self.files[path]))


def scan(fake, spec="hf:o/m", **kw):
    return hub.scan_hub(spec, EXTS, opener=fake, **kw)


def kinds(report):
    return [f.kind for f in report.findings]


class HubScan(unittest.TestCase):
    def test_scans_pickle_files_and_names_them_by_commit(self):
        fake = FakeHub({"config.json": b"{}", "good.pkl": CLEAN, "sub/bad.bin": BAD})
        good, bad = scan(fake)
        self.assertEqual((good.source, good.verdict), (f"hf:o/m@{COMMIT}/good.pkl", "no-issues-found"))
        self.assertEqual((bad.source, bad.verdict), (f"hf:o/m@{COMMIT}/sub/bad.bin", "unsafe"))
        self.assertEqual(good.sha256, hashlib.sha256(CLEAN).hexdigest())
        self.assertFalse(any("config.json" in u for u in fake.urls if "/resolve/" in u))

    def test_zip_members_keep_their_names(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("archive/data.pkl", BAD)
        rep, = scan(FakeHub({"pytorch_model.bin": buf.getvalue()}))
        self.assertEqual(rep.source, f"hf:o/m@{COMMIT}/pytorch_model.bin::archive/data.pkl")
        self.assertEqual(rep.verdict, "unsafe")

    def test_nothing_unfetched_is_ever_called_clean(self):
        for fake in (FakeHub({"a.pkl": CLEAN}, fail=["a.pkl"]),
                     FakeHub({"a.pkl": CLEAN}, served={"a.pkl": CLEAN[:-3]}),
                     FakeHub({"a.pkl": CLEAN}, served={"a.pkl": CLEAN + BAD}),
                     FakeHub({"a.pkl": CLEAN}, lfs={"a.pkl": "0" * 64})):
            rep, = scan(fake)
            self.assertEqual(rep.verdict, "suspicious")
            self.assertIn("not-scanned", kinds(rep))
        rep, = scan(FakeHub({"a.pkl": CLEAN}), max_bytes=4)
        self.assertEqual((rep.verdict, kinds(rep)), ("suspicious", ["not-scanned"]))

    def test_the_repository_never_chooses_the_local_file_name(self):
        seen = []
        real = hub.scan_file

        def spy(path, **kw):
            seen.append(path)
            return real(path, **kw)

        with mock.patch.object(hub, "scan_file", spy):
            scan(FakeHub({"../../../escape me.pkl": CLEAN}))
        self.assertEqual(os.path.basename(seen[0]), "0.pkl")
        self.assertTrue(os.path.dirname(seen[0]).startswith(tempfile.gettempdir()))
        self.assertFalse(os.path.exists(seen[0]))

    def test_listing_follows_pages_on_the_hub_only(self):
        self.assertEqual(len(scan(FakeHub({"a.pkl": CLEAN, "b.pkl": CLEAN}, pages=2))), 2)
        with self.assertRaises(hub.HubError):
            scan(FakeHub({"a.pkl": CLEAN, "b.pkl": CLEAN}, pages=2, next_link="https://example.com/api/x"))

    def test_bad_names_are_refused_before_any_request(self):
        for spec in ("hf:", "hf:../x", "hf:o/m/extra", "hf:o/m@../..", "hf:o/m?x=1", "hf:o m", "hf:-o/m"):
            fake = FakeHub({})
            with self.assertRaises(hub.HubError, msg=spec):
                scan(fake, spec)
            self.assertEqual(fake.urls, [], spec)

    def test_redirects_must_stay_https(self):
        with self.assertRaises(OSError):
            hub._HttpsOnly().redirect_request(None, None, 302, "", {}, "http://example.com/x")

    def test_command_line_exit_codes_and_sarif(self):
        def run(files, *extra):
            out = io.StringIO()
            with mock.patch("urllib.request.build_opener", lambda *a: FakeHub(files)), \
                    contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                return main(["scan", "hf:o/m", *extra]), out.getvalue()

        self.assertEqual(run({"a.pkl": CLEAN})[0], 0)
        code, text = run({"a.pkl": BAD})
        self.assertEqual(code, 2)
        self.assertIn(f"hf:o/m@{COMMIT}/a.pkl", text)
        self.assertEqual(run({"model.safetensors": b"x"})[0], 3)
        code, text = run({"a.pkl": BAD}, "--sarif", "-")
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(text)["version"], "2.1.0")


if __name__ == "__main__":
    unittest.main()
