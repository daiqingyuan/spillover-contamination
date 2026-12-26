# Public copy (2026-12-23); the original, SHA-256 3efbc2340aead46e8a9d31fb1b2124834a7285f570d2e18f0079e32e68523434, is not part of this release.
# Internal remarks are reworded; only such text is changed.
"""One fixed two-page Special:Export/API equivalence probe, with bounded traffic.

Only page/revision IDs, titles, and timestamps are retained from export XML.
No candidate is changed and no other page is requested.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import requests

from boundary_screen import ROOT, write_json

ENDPOINT = "https://en.wikipedia.org/wiki/Special:Export"
TITLES = ("Altynai Asylmuratova", "Shane Boyd")
PARAMS = {"pages": "\n".join(TITLES), "limit": "1"}
MAX_BYTES = 5 * 1024 * 1024
TIMEOUT_SECONDS = 45
SAFE_HEADERS = {"content-type", "content-length", "content-encoding", "retry-after",
                "date", "server", "cache-control", "x-cache", "x-cache-status",
                "x-ratelimit-limit", "x-ratelimit-remaining", "x-ratelimit-reset"}


def now():
    return datetime.now(timezone.utc).isoformat()


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_structure(body):
    if b"<!DOCTYPE" in body.upper() or b"<!ENTITY" in body.upper():
        raise ValueError("Export XML declares a document type/entity; not parsed")
    root = ET.fromstring(body)
    if root.tag.rsplit("}", 1)[-1] != "mediawiki":
        raise ValueError("Response is not a MediaWiki export document")
    pages = []
    for page in root.findall("./{*}page"):
        revisions = []
        for revision in page.findall("./{*}revision"):
            revisions.append({"revid": int(revision.findtext("./{*}id")),
                              "timestamp": revision.findtext("./{*}timestamp")})
        pages.append({"title": page.findtext("./{*}title"),
                      "pageid": int(page.findtext("./{*}id")),
                      "revision_count": len(revisions), "revisions": revisions})
    return pages


def compare(pages, expected):
    errors = []
    if len(pages) != len(TITLES):
        errors.append("page_count_not_two")
    if len({p["title"] for p in pages}) != len(pages):
        errors.append("duplicate_returned_title")
    returned = {p["title"]: p for p in pages}
    if set(returned) != set(TITLES):
        errors.append("returned_titles_differ_from_fixed_pair")
    per_page = []
    for baseline in expected:
        page = returned.get(baseline["title"])
        matches = {"title": page is not None,
                   "pageid": bool(page and page["pageid"] == baseline["pageid"]),
                   "exactly_one_revision": bool(page and page["revision_count"] == 1),
                   "revid": False, "timestamp": False}
        if page and page["revision_count"] == 1:
            matches["revid"] = page["revisions"][0]["revid"] == baseline["revid"]
            matches["timestamp"] = page["revisions"][0]["timestamp"] == baseline["timestamp"]
        per_page.append({"expected": baseline, "returned": page, "matches": matches,
                         "equivalent": all(matches.values())})
    return {"equivalent": not errors and all(p["equivalent"] for p in per_page),
            "structural_errors": errors, "per_page": per_page}


def one_attempt(session, attempt):
    record = {"attempt": attempt, "started_utc": now(), "started_epoch": time.time(),
              "method": "POST", "endpoint": ENDPOINT, "parameters": PARAMS,
              "timeout_seconds": TIMEOUT_SECONDS, "max_decoded_response_bytes": MAX_BYTES}
    body = bytearray()
    digest = hashlib.sha256()
    try:
        with session.post(ENDPOINT, data=PARAMS, timeout=TIMEOUT_SECONDS,
                          stream=True, allow_redirects=False) as response:
            record.update(http_status=response.status_code,
                          response_headers={k: v for k, v in response.headers.items() if k.lower() in SAFE_HEADERS})
            for chunk in response.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                # MAX_BYTES is divisible by the chunk size; never read an extra
                # chunk after reaching the ceiling, even to test for EOF.
                if len(body) + len(chunk) > MAX_BYTES:
                    record["failure"] = "response_size_limit"
                    break
                body.extend(chunk)
                digest.update(chunk)
                if len(body) >= MAX_BYTES:
                    record["failure"] = "response_size_limit"
                    break
                if time.time() - record["started_epoch"] > TIMEOUT_SECONDS:
                    record["failure"] = "response_elapsed_timeout"
                    break
    except requests.RequestException as exc:
        record["failure"] = "request_exception"
        record["exception_type"] = type(exc).__name__
        record["exception_message"] = str(exc)
    record.update(completed_utc=now(), response_bytes_read=len(body),
                  response_sha256=digest.hexdigest(),
                  response_hash_scope="complete_decoded_body" if "failure" not in record else "received_prefix",
                  raw_response_persisted=False)
    return bytes(body), record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/manifests/boundary_candidates.json")
    parser.add_argument("--stop-record", type=Path, default=ROOT / "evidence/EXPORT_PROBE_STOP_RECORD.json")
    parser.add_argument("--output", type=Path, default=ROOT / "evidence/EXPORT_OLDEST_PROBE.json")
    args = parser.parse_args()
    if args.output.exists():
        raise RuntimeError("Probe output already exists; no additional requests made")
    source_bytes = args.input.read_bytes()
    baseline = json.loads(source_bytes)
    expected = []
    for title in TITLES:
        rows = [r for r in baseline["rows"] if r["current_title"] == title]
        if len(rows) != 1 or not rows[0].get("current_title_confirmed") or rows[0].get("current_redirect") or rows[0].get("current_missing"):
            raise RuntimeError("Original API baseline identity is not uniquely confirmed")
        row = rows[0]
        expected.append({"title": title, "pageid": row["current_pageid"],
                         "revid": row["earliest_visible_revision_id"],
                         "timestamp": row["earliest_visible_revision_timestamp"]})
    stop = json.loads(args.stop_record.read_text())
    n80 = ROOT / "data/manifests/boundary_candidates_n80.json"
    if file_hash(n80) != stop["snapshot_sha256"]:
        raise RuntimeError("Stopped n80 checkpoint changed; no probe request made")
    permitted_epoch = stop["stopped_utc_epoch"] + max(60, stop["minimum_cooldown_seconds"])
    report = {"created_utc": now(), "outcome": "pending", "equivalent": False,
              "script_sha256": file_hash(Path(__file__)),
              "baseline_path": str(args.input), "baseline_sha256": hashlib.sha256(source_bytes).hexdigest(),
              "stop_record_path": str(args.stop_record), "stop_record_sha256": file_hash(args.stop_record),
              "earliest_permitted_request_epoch": permitted_epoch,
              "fixed_expected_pages": expected, "request_parameters": PARAMS,
              "explicitly_omitted_parameters": ["curonly", "history", "offset", "dir", "templates", "listauthors"],
              "ordering": "Default ascending revision timestamp, per audited official SpecialExport/WikiExporter source",
              "attempts": [],
              "raw_response_policy": "Hash bounded decoded response; persist only headers and sanitized title/pageid/revid/timestamp structure. Body and contributors are not retained or analyzed.",
              "scope": "One fixed two-page compatibility probe; no other candidate is requested and no historical definition changes"}
    write_json(args.output, report)
    while time.time() < permitted_epoch:
        time.sleep(min(30, permitted_epoch - time.time()))
    session = requests.Session()
    session.headers.update({"User-Agent": "PretrainingExposureAudit/0.1 (bounded two-page method-equivalence probe)",
                            "Accept": "application/xml"})
    request = requests.Request("POST", ENDPOINT, data=PARAMS).prepare()
    request_body = request.body if isinstance(request.body, bytes) else request.body.encode()
    request_hash = hashlib.sha256(b"POST\n" + ENDPOINT.encode() + b"\n" + request_body).hexdigest()
    cache_dir = ROOT / "data/raw/export_oldest_probe"
    for attempt in (1, 2):
        if file_hash(n80) != stop["snapshot_sha256"]:
            report["outcome"] = "stopped_checkpoint_changed"
            break
        body, record = one_attempt(session, attempt)
        record["request_sha256"] = request_hash
        record["cooldown_respected"] = record["started_epoch"] >= permitted_epoch
        pages = None
        if "failure" in record:
            report["outcome"] = "unavailable_" + record["failure"]
        elif record.get("http_status") == 200:
            try:
                pages = parse_structure(body)
                report["comparison"] = compare(pages, expected)
                report["equivalent"] = report["comparison"]["equivalent"]
                report["outcome"] = "equivalent" if report["equivalent"] else "not_equivalent"
            except (ET.ParseError, ValueError, TypeError) as exc:
                record["parse_error_type"] = type(exc).__name__
                report["outcome"] = "unavailable_invalid_export_structure"
        else:
            report["outcome"] = "unavailable_http_" + str(record.get("http_status"))
        # The cache contains no XML text, editor identifiers, or comments.
        record["sanitized_structure_cache"] = str(cache_dir / f"{request_hash}.attempt{attempt}.structure.json")
        write_json(Path(record["sanitized_structure_cache"]), {"request": record, "pages": pages})
        report["attempts"].append(record)
        write_json(args.output, report)
        print(json.dumps({"attempt": attempt, "http_status": record.get("http_status"),
                          "body_bytes": record["response_bytes_read"], "outcome": report["outcome"]}), flush=True)
        if record.get("http_status") != 429 or "failure" in record or attempt == 2:
            break
        headers = {key.lower(): value for key, value in record.get("response_headers", {}).items()}
        retry_after = str(headers.get("retry-after", "")).strip()
        if not retry_after.isdigit() or int(retry_after) > 60:
            record["retry_decision"] = "stop_missing_invalid_or_over_60_second_retry_after"
            break
        record["retry_decision"] = "one_permitted_extra_attempt"
        record["retry_wait_seconds"] = int(retry_after)
        write_json(args.output, report)
        time.sleep(int(retry_after))
    session.close()
    report["completed_utc"] = now()
    report["baseline_unchanged"] = args.input.read_bytes() == source_bytes
    report["stopped_n80_unchanged"] = file_hash(n80) == stop["snapshot_sha256"]
    if not report["baseline_unchanged"] or not report["stopped_n80_unchanged"]:
        report["equivalent"] = False
        report["outcome"] = "candidate_state_changed_during_probe"
    write_json(args.output, report)
    print(json.dumps({"output": str(args.output), "outcome": report["outcome"],
                      "equivalent": report["equivalent"], "attempts": len(report["attempts"])}), flush=True)
    return 0 if report["equivalent"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
