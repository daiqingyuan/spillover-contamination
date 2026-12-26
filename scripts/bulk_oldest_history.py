# Public copy (2026-12-23); the original, SHA-256 24d98861f50e8eba6260ed491e5b9b6670112b36c82bb7f47f0c2cb3dd04bab8, is not part of this release.
# Internal remarks are reworded; only such text is changed.
"""Fill only unqueried historical fields using calibrated, bounded exports.

Each export has at most 20 new pages and the two previously validated anchors.
Missing/mismatched pages remain untouched for the original API fallback.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

from boundary_screen import ROOT, MW, classify_history, write_json
from probe_export_oldest import ENDPOINT, MAX_BYTES, SAFE_HEADERS, parse_structure, compare

BATCH_SIZE = 20


def sha(data):
    return hashlib.sha256(data).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def validate_export(pages, candidates, calibrators):
    calibration_titles = {row["title"] for row in calibrators}
    calibration = compare([p for p in pages if p["title"] in calibration_titles], calibrators)
    if not calibration["equivalent"]:
        raise RuntimeError("Export calibration failed; no new candidate in this batch may be updated")
    accepted, rejected = [], []
    for index, row in candidates:
        matched = [p for p in pages if p["title"] == row["current_title"]]
        reason = None
        if len(matched) != 1:
            reason = "missing_or_duplicate_export_title"
        elif matched[0]["pageid"] != row["current_pageid"]:
            reason = "export_pageid_mismatch"
        elif sum(p["pageid"] == row["current_pageid"] for p in pages) != 1:
            reason = "duplicate_export_pageid"
        elif matched[0]["revision_count"] != 1:
            reason = "export_revision_count_not_one"
        else:
            revision = matched[0]["revisions"][0]
            try:
                datetime.fromisoformat(revision["timestamp"].replace("Z", "+00:00"))
                if not isinstance(revision["revid"], int) or revision["revid"] <= 0:
                    raise ValueError("invalid revision ID")
            except (ValueError, TypeError, AttributeError):
                reason = "invalid_export_revision_metadata"
        if reason:
            rejected.append({"row_index": index, "title": row["current_title"], "reason": reason})
        else:
            accepted.append((index, matched[0]))
    return accepted, rejected, calibration


def make_patch(row, exported, metadata, config, export_record, metadata_record):
    if (metadata.get("pageid") != row["current_pageid"]
            or metadata.get("title") != row["current_title"]
            or metadata.get("ns") != 0 or "missing" in metadata or metadata.get("redirect")):
        return None, "current_metadata_identity_mismatch"
    revision = exported["revisions"][0]
    props = metadata.get("pageprops", {})
    patch = {
        "earliest_visible_revision_timestamp": revision["timestamp"],
        "earliest_visible_revision_id": revision["revid"],
        "current_title_confirmed": True, "current_redirect": False, "current_missing": False,
        "wikidata_item": props.get("wikibase_item"), "is_disambiguation": "disambiguation" in props,
        "history_method": "special_export_limit1_with_two_exact_calibrators_and_action_metadata",
        "history_export_request_sha256": export_record["request_sha256"],
        "history_export_response_sha256": export_record["response_sha256"],
        "history_metadata_request_sha256": metadata_record["request_sha256"],
        "history_metadata_response_sha256": metadata_record["response_sha256"],
    }
    patch["old_revision_screen"] = classify_history({**row, **patch}, config)
    move_probe = row["released_corpus_membership"] == "included" or row["rank_from_boundary"] < 3
    if not move_probe and "current_title_move_log_status" not in row:
        patch["current_title_move_log_status"] = "not_queried_in_bounded_diagnostic"
    return patch, None


def apply_new_fields(row, patch):
    if "earliest_visible_revision_timestamp" in row:
        return "already_queried_row_protected"
    if any(key in row and row[key] != value for key, value in patch.items()):
        return "preexisting_field_conflict"
    for key, value in patch.items():
        if key not in row:
            row[key] = value
    return None


class Transport:
    def __init__(self, report, save):
        self.report, self.save = report, save
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "PretrainingExposureAudit/0.1 (bounded calibrated public-history audit)"
        self.last = 0.0

    def call(self, method, url, parameters, role):
        for attempt in (1, 2):
            time.sleep(max(0, 5.0 - (time.monotonic() - self.last)))
            request = requests.Request(method, url, params=parameters if method == "GET" else None,
                                       data=parameters if method == "POST" else None,
                                       headers=self.session.headers).prepare()
            encoded = request.body or b""
            if isinstance(encoded, str):
                encoded = encoded.encode()
            record = {"role": role, "attempt": attempt, "started_utc": utc(),
                      "method": method, "url": request.url, "parameters": parameters,
                      "request_sha256": sha(method.encode() + b"\n" + request.url.encode() + b"\n" + encoded),
                      "timeout_seconds": 45, "max_decoded_response_bytes": MAX_BYTES}
            body = bytearray()
            try:
                started = time.monotonic()
                with self.session.send(request, timeout=45, stream=True, allow_redirects=False) as response:
                    record["http_status"] = response.status_code
                    record["response_headers"] = {k: v for k, v in response.headers.items() if k.lower() in SAFE_HEADERS}
                    for chunk in response.iter_content(65536):
                        if not chunk:
                            continue
                        if len(body) + len(chunk) > MAX_BYTES:
                            raise RuntimeError("response_size_limit")
                        body.extend(chunk)
                        if len(body) >= MAX_BYTES:
                            raise RuntimeError("response_size_limit")
                        if time.monotonic() - started > 45:
                            raise RuntimeError("response_elapsed_timeout")
            except (requests.RequestException, RuntimeError) as exc:
                record["failure"] = type(exc).__name__ + ": " + str(exc)
            finally:
                self.last = time.monotonic()
            record.update(completed_utc=utc(), response_bytes_read=len(body), response_sha256=sha(body),
                          response_hash_scope="received_prefix" if "failure" in record else "complete_decoded_body",
                          raw_body_persisted=False)
            index = len(self.report["requests"]) + 1
            record["structure_cache"] = str(ROOT / "data/raw/bulk_oldest_history" /
                                              f"{record['request_sha256']}.{index}.structure.json")
            self.report["requests"].append(record)
            self.save()
            write_json(Path(record["structure_cache"]), {"request": record, "structure": None})
            if "failure" in record:
                raise RuntimeError(record["failure"])
            if record["http_status"] == 429:
                headers = {k.lower(): v for k, v in record["response_headers"].items()}
                wait = str(headers.get("retry-after", "")).strip()
                if attempt == 1 and wait.isdigit() and int(wait) <= 60:
                    record["retry_wait_seconds"] = int(wait)
                    self.save()
                    print(json.dumps({"rate_limit_wait_seconds": int(wait), "role": role}), flush=True)
                    time.sleep(int(wait))
                    continue
                raise RuntimeError("HTTP 429: finite Retry-After retry unavailable or exhausted")
            if record["http_status"] != 200:
                raise RuntimeError(f"HTTP {record['http_status']}: stopped without changing endpoint")
            return bytes(body), record
        raise RuntimeError("Retry limit exhausted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=ROOT / "evidence/BULK_OLDEST_HISTORY_N80.json")
    args = parser.parse_args()
    if args.report.exists():
        raise RuntimeError("Report already exists; preserve it before another run")
    source_bytes = args.input.read_bytes()
    bundle = json.loads(source_bytes)
    original_rows = copy.deepcopy(bundle["rows"])
    pending = [(i, r) for i, r in enumerate(bundle["rows"]) if "earliest_visible_revision_timestamp" not in r]
    probe_path = ROOT / "evidence/EXPORT_OLDEST_PROBE.json"
    probe = json.loads(probe_path.read_text())
    if probe.get("equivalent") is not True:
        raise RuntimeError("Two-page equivalence probe is not confirmed")
    calibrators = probe["fixed_expected_pages"]
    report = {"created_utc": utc(), "status": "running", "input": str(args.input.resolve()),
              "initial_input_sha256": sha(source_bytes), "latest_input_sha256": sha(source_bytes),
              "script_sha256": sha(Path(__file__).read_bytes()), "probe_sha256": sha(probe_path.read_bytes()),
              "initial_missing_history_count": len(pending), "added_count": 0,
              "batch_size_max_new_pages": BATCH_SIZE, "calibrators": calibrators,
              "batches": [], "fallback_candidates": [], "requests": [],
              "scope": "Only previously absent history fields; no candidate removal, membership or view changes",
              "raw_xml_policy": "Only response hash/headers and sanitized page/revision structure retained"}

    def save():
        write_json(args.report, report)

    save()
    transport = Transport(report, save)
    try:
        for start in range(0, len(pending), BATCH_SIZE):
            if sha(args.input.read_bytes()) != report["latest_input_sha256"]:
                raise RuntimeError("Candidate file changed outside this sole writer")
            batch = pending[start:start + BATCH_SIZE]
            titles = [r["current_title"] for _, r in batch] + [r["title"] for r in calibrators]
            if len(titles) != len(set(titles)):
                raise RuntimeError("New batch overlaps calibration titles")
            body, export_record = transport.call("POST", ENDPOINT,
                                                  {"pages": "\n".join(titles), "limit": "1"}, "oldest_export")
            pages = parse_structure(body)
            write_json(Path(export_record["structure_cache"]), {"request": export_record, "structure": pages})
            accepted, rejected, calibration = validate_export(pages, batch, calibrators)
            batch_result = {"batch_index": len(report["batches"]), "new_pages_requested": len(batch),
                            "calibration": calibration, "accepted_export_count": len(accepted), "added_count": 0}
            report["batches"].append(batch_result)
            report["fallback_candidates"].extend(rejected)
            if accepted:
                pageids = [bundle["rows"][i]["current_pageid"] for i, _ in accepted]
                meta_body, meta_record = transport.call("GET", MW,
                    {"action": "query", "pageids": "|".join(map(str, pageids)), "prop": "info|pageprops",
                     "ppprop": "disambiguation|wikibase_item", "format": "json", "formatversion": 2}, "current_page_metadata")
                metadata_payload = json.loads(meta_body)
                if "error" in metadata_payload:
                    raise RuntimeError("Metadata API error: " + str(metadata_payload["error"].get("code")))
                metadata = metadata_payload.get("query", {}).get("pages")
                if not isinstance(metadata, list):
                    raise RuntimeError("Metadata query has no page list")
                sanitized = [{k: p[k] for k in ("pageid", "title", "ns", "missing", "redirect", "pageprops") if k in p}
                             for p in metadata]
                write_json(Path(meta_record["structure_cache"]), {"request": meta_record, "structure": sanitized})
                for index, exported in accepted:
                    row = bundle["rows"][index]
                    matches = [p for p in sanitized if p.get("pageid") == row["current_pageid"]]
                    if len(matches) != 1:
                        error = "missing_or_duplicate_metadata_pageid"
                    else:
                        patch, error = make_patch(row, exported, matches[0], bundle["config"], export_record, meta_record)
                        if not error:
                            error = apply_new_fields(row, patch)
                    if error:
                        report["fallback_candidates"].append({"row_index": index, "title": row["current_title"], "reason": error})
                    else:
                        batch_result["added_count"] += 1
                # Existing values, including all views and parent evidence, are
                # immutable. Only additions to previously unqueried rows pass.
                for previous, current in zip(original_rows, bundle["rows"]):
                    if any(current.get(key) != value for key, value in previous.items()):
                        raise RuntimeError("Existing candidate field changed; refusing write")
                    if "earliest_visible_revision_timestamp" in previous and current != previous:
                        raise RuntimeError("Previously queried row changed; refusing write")
                if sha(args.input.read_bytes()) != report["latest_input_sha256"]:
                    raise RuntimeError("Candidate file changed before atomic batch write")
                write_json(args.input, bundle)
                report["latest_input_sha256"] = sha(args.input.read_bytes())
                report["added_count"] += batch_result["added_count"]
            save()
            print(json.dumps({"batch": batch_result["batch_index"], "added": batch_result["added_count"],
                              "total_added": report["added_count"], "fallback": len(report["fallback_candidates"])}), flush=True)
        report["status"] = "finished_bounded_run"
    except Exception as exc:
        report["status"] = "stopped_on_error"
        report["error_type"] = type(exc).__name__
        report["error"] = str(exc)
    finally:
        transport.session.close()
        disk_bundle = json.loads(args.input.read_text())
        report["remaining_history_count"] = sum("earliest_visible_revision_timestamp" not in r for r in disk_bundle["rows"])
        report["completed_utc"] = utc()
        save()
        print(json.dumps({"report": str(args.report), "status": report["status"],
                          "added": report["added_count"], "remaining": report["remaining_history_count"],
                          "error": report.get("error")}), flush=True)
    return 0 if report["status"] == "finished_bounded_run" else 2


if __name__ == "__main__":
    raise SystemExit(main())
