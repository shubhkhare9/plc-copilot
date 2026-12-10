import json
import tempfile
import unittest
from email.message import Message
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from scripts import acquire_official_docs


class _Response:
    def __init__(self, content, content_type, url):
        self.content = content
        self.headers = Message()
        self.headers["Content-Type"] = content_type
        self.url = url

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, size=-1):
        return self.content if size < 0 else self.content[:size]

    def geturl(self):
        return self.url


class _Opener:
    def __init__(self, response):
        self.response = response
        self.calls = 0

    def open(self, request, timeout):
        self.calls += 1
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


class OfficialDocumentAcquisitionTests(unittest.TestCase):
    def test_catalogue_collection_downloads_once_and_writes_traceable_sidecar(self):
        url = "https://content.helpme-codesys.com/en/example.html"
        document = {
            "document_id": "codesys-example",
            "document_name": "CODESYS Example",
            "source_url": url,
            "publisher": "CODESYS",
            "vendor": "CODESYS",
            "source_version": "3.5.22.0",
            "format": "html",
            "collect": True,
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            catalog = root / "catalog.json"
            output = root / "acquired"
            catalog.write_text(json.dumps({"documents": [document, document]}), encoding="utf-8")
            opener = _Opener(_Response(b"<html><body>TON</body></html>", "text/html", url))
            with patch.object(acquire_official_docs, "ROOT", root), \
                 patch.object(acquire_official_docs, "CATALOG", catalog), \
                 patch.object(acquire_official_docs, "OUTPUT", output), \
                 patch.object(acquire_official_docs, "REPORT", output / "report.json"), \
                 patch.object(acquire_official_docs, "_opener", return_value=opener), \
                 patch.object(acquire_official_docs, "_can_fetch", return_value=True), \
                 patch.object(acquire_official_docs.time, "sleep"):
                report = acquire_official_docs.acquire()

            source = output / "codesys-example.html"
            metadata = output / "codesys-example.metadata.json"
            sidecar = json.loads(metadata.read_text(encoding="utf-8"))
            self.assertTrue(source.is_file())

        self.assertEqual([row["status"] for row in report["results"]],
                         ["downloaded", "duplicate_url_skipped"])
        self.assertEqual(opener.calls, 1)
        self.assertEqual(sidecar["vendor"], "CODESYS")
        self.assertEqual(sidecar["source_version"], "3.5.22.0")
        self.assertEqual(len(report["results"]), 2)

    def test_http_failure_is_reported_without_claiming_success(self):
        url = "https://content.helpme-codesys.com/en/example.html"
        document = {
            "document_id": "codesys-example",
            "source_url": url,
            "format": "html",
            "collect": True,
        }
        error = HTTPError(url, 403, "Forbidden", Message(), None)
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            catalog = root / "catalog.json"
            output = root / "acquired"
            catalog.write_text(json.dumps({"documents": [document]}), encoding="utf-8")
            with patch.object(acquire_official_docs, "ROOT", root), \
                 patch.object(acquire_official_docs, "CATALOG", catalog), \
                 patch.object(acquire_official_docs, "OUTPUT", output), \
                 patch.object(acquire_official_docs, "REPORT", output / "report.json"), \
                 patch.object(acquire_official_docs, "_opener", return_value=_Opener(error)), \
                 patch.object(acquire_official_docs, "_can_fetch", return_value=True), \
                 patch.object(acquire_official_docs.time, "sleep"):
                report = acquire_official_docs.acquire()

            self.assertEqual(report["results"][0]["status"], "http_error")
            self.assertEqual(report["results"][0]["http_status"], 403)
            self.assertFalse((output / "codesys-example.html").exists())

    def test_only_allowlisted_https_sources_are_accepted(self):
        self.assertTrue(acquire_official_docs._is_allowed_url(
            "https://content.helpme-codesys.com/reference.html"
        ))
        self.assertFalse(acquire_official_docs._is_allowed_url("http://codesys.com/doc.html"))
        self.assertFalse(acquire_official_docs._is_allowed_url("https://example.com/doc.html"))


if __name__ == "__main__":
    unittest.main()
