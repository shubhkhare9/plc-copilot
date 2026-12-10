#!/usr/bin/env python3
"""Collect explicitly catalogued official PLC documentation without crawling."""

from __future__ import annotations

import argparse
import hashlib
import json
import ssl
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urldefrag, urlsplit
from urllib.robotparser import RobotFileParser
from urllib.request import HTTPSHandler, HTTPRedirectHandler, Request, build_opener

import certifi


ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "plc_ingestion/rag_v1/data/official_document_catalog.json"
OUTPUT = ROOT / "plc_ingestion/rag_v1/data/acquired"
REPORT = OUTPUT / "acquisition_report.json"
USER_AGENT = "PLC-Intelligence-Copilot/1.0"
ALLOWED_HOST_SUFFIXES = (
    "helpme-codesys.com",
    "codesys.com",
    "plcopen.org",
    "iso.org",
    "iec.ch",
    "modbus.org",
    "siemens.com",
    "mitsubishielectric.com",
    "rockwellautomation.com",
    "profibus.com",
    "odva.org",
    "nist.gov",
)
MAX_DOCUMENT_BYTES = 30 * 1024 * 1024


def _is_allowed_url(url: str) -> bool:
    parsed = urlsplit(url)
    host = (parsed.hostname or "").lower()
    return (
        parsed.scheme == "https"
        and not parsed.username
        and not parsed.password
        and any(host == suffix or host.endswith(f".{suffix}") for suffix in ALLOWED_HOST_SUFFIXES)
    )


class _SafeRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _is_allowed_url(newurl):
            raise URLError(f"Redirect refused because destination is not allowlisted: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _opener():
    context = ssl.create_default_context(cafile=certifi.where())
    return build_opener(_SafeRedirectHandler(), HTTPSHandler(context=context))


def _can_fetch(url: str, opener) -> bool:
    parsed = urlsplit(url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    if not _is_allowed_url(robots_url):
        raise ValueError(f"Robots URL is not allowlisted: {robots_url}")
    request = Request(robots_url, headers={"User-Agent": USER_AGENT})
    try:
        with opener.open(request, timeout=20) as response:
            final_url = response.geturl()
            if not _is_allowed_url(final_url):
                raise ValueError(f"Robots redirect destination is not allowlisted: {final_url}")
            robots_text = response.read(256 * 1024).decode("utf-8", errors="replace")
    except HTTPError as exc:
        if exc.code in {401, 403, 429}:
            return False
        if 400 <= exc.code < 500:
            robots_text = ""
        else:
            raise
    parser = RobotFileParser()
    parser.parse(robots_text.splitlines())
    return parser.can_fetch(USER_AGENT, url)


def _safe_filename(document_id: str, extension: str) -> str:
    slug = "".join(char.lower() if char.isalnum() else "-" for char in document_id)
    slug = "-".join(part for part in slug.split("-") if part)
    return f"{slug}.{extension}"


def _write_atomically(path: Path, content: bytes) -> None:
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_bytes(content)
    temporary.replace(path)


def acquire(document_ids: set[str] | None = None) -> dict:
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    documents = catalog.get("documents")
    if not isinstance(documents, list):
        raise ValueError(f"Catalog must contain a documents list: {CATALOG}")
    previous_results = []
    if REPORT.is_file():
        previous_report = json.loads(REPORT.read_text(encoding="utf-8"))
        if isinstance(previous_report, dict):
            previous_results = previous_report.get("results", [])
        if not isinstance(previous_results, list):
            raise ValueError(f"Acquisition results must be a list: {REPORT}")
    if document_ids is not None:
        catalog_ids = {
            document.get("document_id")
            for document in documents
            if isinstance(document, dict)
        }
        unknown_ids = document_ids - catalog_ids
        if unknown_ids:
            raise ValueError(f"Unknown document IDs requested: {sorted(unknown_ids)}")
        disabled_ids = {
            document.get("document_id")
            for document in documents
            if isinstance(document, dict)
            and document.get("document_id") in document_ids
            and not document.get("collect")
        }
        if disabled_ids:
            raise ValueError(f"Requested documents are not enabled for collection: {sorted(disabled_ids)}")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "catalog": str(CATALOG.relative_to(ROOT)),
        "results": [],
    }
    seen_urls: set[str] = set()
    opener = _opener()

    for document in documents:
        if (
            not isinstance(document, dict)
            or not document.get("collect")
            or (
                document_ids is not None
                and document.get("document_id") not in document_ids
            )
        ):
            continue
        url = document.get("source_url")
        document_id = document.get("document_id")
        fmt = document.get("format")
        result = {"document_id": document_id, "source_url": url}
        report["results"].append(result)
        try:
            if not isinstance(document_id, str) or not document_id.strip():
                raise ValueError(f"Catalog document_id must be a non-empty string: {document_id!r}")
            if not isinstance(url, str) or not _is_allowed_url(url):
                raise ValueError(f"Only allowlisted HTTPS URLs may be collected: {url!r}")
            canonical_url = urldefrag(url).url
            if canonical_url in seen_urls:
                result.update(status="duplicate_url_skipped")
                continue
            seen_urls.add(canonical_url)
            if fmt not in {"html", "pdf"}:
                raise ValueError(f"Unsupported catalog format: {fmt!r}")
            if not _can_fetch(url, opener):
                result.update(status="blocked_by_robots_txt")
                continue

            request = Request(
                url,
                headers={
                    "User-Agent": USER_AGENT,
                    "Accept": "text/html,application/pdf;q=0.9,*/*;q=0.1",
                },
            )
            with opener.open(request, timeout=30) as response:
                final_url = response.geturl()
                if not _is_allowed_url(final_url):
                    raise ValueError(f"Final response URL is not allowlisted: {final_url}")
                content = response.read(MAX_DOCUMENT_BYTES + 1)
                if len(content) > MAX_DOCUMENT_BYTES:
                    raise ValueError(f"Document exceeds {MAX_DOCUMENT_BYTES} bytes")
                content_type = response.headers.get_content_type()
            if not content:
                raise ValueError("The source returned an empty document")
            if fmt == "pdf" and not content.startswith(b"%PDF-"):
                raise ValueError("The source was catalogued as PDF but did not return a PDF")
            if fmt == "html" and "html" not in content_type and b"<html" not in content[:4096].lower():
                raise ValueError(f"Expected HTML, received {content_type}")

            destination = OUTPUT / _safe_filename(document_id, fmt)
            _write_atomically(destination, content)
            metadata = {
                key: value
                for key, value in document.items()
                if key not in {"collect", "access_status", "access_note"}
            }
            metadata.update(
                source_url=final_url,
                source_file_name=destination.name,
                retrieved_at=datetime.now(timezone.utc).isoformat(),
                content_sha256=hashlib.sha256(content).hexdigest(),
                content_type=content_type,
                usage_note=(
                    "Local indexing only; redistribution and reuse remain subject "
                    "to the publisher's terms."
                ),
            )
            sidecar = destination.with_name(f"{destination.stem}.metadata.json")
            _write_atomically(sidecar, json.dumps(metadata, indent=2).encode("utf-8"))
            result.update(
                status="downloaded",
                file=str(destination.relative_to(ROOT)),
                bytes=len(content),
                content_sha256=metadata["content_sha256"],
            )
        except HTTPError as exc:
            result.update(status="http_error", http_status=exc.code, error=str(exc))
        except (OSError, URLError, ValueError, TimeoutError) as exc:
            result.update(status="error", error=str(exc))
        time.sleep(1)

    current_ids = {
        row["document_id"]
        for row in report["results"]
        if isinstance(row, dict) and isinstance(row.get("document_id"), str)
    }
    catalog_order = {
        document["document_id"]: index
        for index, document in enumerate(documents)
        if isinstance(document, dict) and isinstance(document.get("document_id"), str)
    }
    report["results"] = [
        row
        for row in previous_results
        if isinstance(row, dict)
        and isinstance(row.get("document_id"), str)
        and row["document_id"] not in current_ids
    ] + report["results"]
    report["results"].sort(
        key=lambda row: catalog_order.get(row.get("document_id"), len(catalog_order))
    )
    _write_atomically(REPORT, json.dumps(report, indent=2).encode("utf-8"))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--document-ids",
        nargs="+",
        help="Collect only these catalog document IDs",
    )
    args = parser.parse_args()
    report = acquire(set(args.document_ids) if args.document_ids else None)
    for result in report["results"]:
        print(f'{result["document_id"]}: {result["status"]}')
    print(f"Acquisition report: {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
