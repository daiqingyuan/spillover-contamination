"""Audit the locked 60 source anchors via small sequential HF rows requests.

No Wikimedia requests, model outputs, full Parquet downloads, or shared request
logs. Any HTTP failure, revision mismatch, or truncated response stops the run.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
SELECTION = ROOT / "data/manifests/source_anchor_selection.json"
RAW = ROOT / "data/raw/source_anchor_values"
AUDIT_OUT = ROOT / "evidence/SOURCE_ANCHOR_VALUES_AUDIT.json"
LOG = ROOT / "evidence/SOURCE_ANCHOR_VALUES_REQUEST_LOG.json"
VALUES = ROOT / "data/processed/source_anchor_values.json"
REVISION = "eeecad0b82a8c237e212ce6f8d1abecb513e2cec"
SELECTION_SHA = "25ad00820e90937e6421d307d3eda86c925ace300a43652967519c36c925260d"
ENDPOINT = "https://datasets-server.huggingface.co/rows"
MAX_RESPONSE_BYTES = 4 * 1024 * 1024
START = datetime(2015, 7, 1, tzinfo=timezone.utc)
EXPECTED_DATES = [START + timedelta(days=i) for i in range(2741)]


def sha(content):
    return hashlib.sha256(content).hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def safe_json(value):
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite_float": repr(value)}
    if isinstance(value, list):
        return [safe_json(item) for item in value]
    if isinstance(value, dict):
        return {key: safe_json(item) for key, item in value.items()}
    return value


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(safe_json(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def source_plan():
    selection_bytes = SELECTION.read_bytes()
    require(sha(selection_bytes) == SELECTION_SHA, "Fixed source anchor selection changed")
    selection = json.loads(selection_bytes)
    require(selection["source_revision"] == REVISION, "Selection source revision differs")
    csv_bytes = (ROOT / "data/manifests/wiki_public_membership.csv").read_bytes()
    require(sha(csv_bytes) == selection["source_membership_sha256"], "Membership CSV hash differs")
    source = {row["page_name"]: row for row in csv.DictReader(io.StringIO(csv_bytes.decode()))}
    anchors = sorted(selection["rows"], key=lambda row: row["source_snapshot_row"])
    require(len(anchors) == len({row["source_title"] for row in anchors}) == 60,
            "Expected exactly the locked 60 unique titles")
    require(len({row["source_snapshot_row"] for row in anchors}) == 60, "Duplicate source row offsets")
    for row in anchors:
        stored = source[row["source_title"]]
        require(row["corpus_id"] == stored["id"] and row["source_snapshot_row"] == int(stored["snapshot_row"]),
                f"Source identity or offset differs: {row['source_title']}")
    batches = []
    for row in anchors:
        if not batches or len(batches[-1]) == 5 or row["source_snapshot_row"] != batches[-1][-1]["source_snapshot_row"] + 1:
            batches.append([])
        batches[-1].append(row)
    require(sum(map(len, batches)) == 60, "Plan exceeds or omits selected pages")
    return selection, batches


class AnchorClient:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers["User-Agent"] = (
            "PretrainingExposureAudit/0.1 (fixed 60-page source-value audit; sequential low-volume requests)"
        )
        self.last_completed = None
        self.entries = []
        self.started = now()
        self.network_requests = 0

    def log(self, entry):
        self.entries.append(entry)
        write_json(LOG, {"started_utc": self.started, "entries": self.entries,
                         "network_requests": self.network_requests, "no_wikimedia_requests": True})

    def get(self, offset, length):
        require(1 <= length <= 5, "Batch length outside fixed small-request bound")
        params = {"dataset": "autogluon/chronos_datasets", "config": "wiki_daily_100k",
                  "split": "train", "offset": offset, "length": length}
        url = requests.Request("GET", ENDPOINT, params=params).prepare().url
        key = sha(url.encode())
        raw_path, meta_path = RAW / f"{key}.json", RAW / f"{key}.meta.json"
        if raw_path.exists() and meta_path.exists():
            raw = raw_path.read_bytes()
            meta = json.loads(meta_path.read_text())
            require(meta["url"] == url and meta["sha256"] == sha(raw), "Cached response hash or URL differs")
            require(meta["status"] == 200 and meta["revision"] == REVISION and meta["body_complete"],
                    "Cached response failed status/revision/completeness checks; no automatic retry")
            self.log({**meta, "cache_hit": True})
            return json.loads(raw), meta

        if self.last_completed is not None:
            time.sleep(max(0, 5 - (time.monotonic() - self.last_completed)))
        self.network_requests += 1
        try:
            response = self.session.get(url, timeout=(15, 40), allow_redirects=False, stream=True)
            with response:
                raw = bytearray()
                body_complete = True
                for chunk in response.iter_content(chunk_size=65536):
                    if len(raw) + len(chunk) > MAX_RESPONSE_BYTES:
                        body_complete = False
                        break
                    raw.extend(chunk)
                raw = bytes(raw)
                meta = {"url": url, "status": response.status_code,
                        "revision": response.headers.get("X-Revision"),
                        "retry_after": response.headers.get("Retry-After"),
                        "content_type": response.headers.get("Content-Type"),
                        "retrieved_utc": now(), "bytes": len(raw), "sha256": sha(raw),
                        "body_complete": body_complete, "raw_response_path": str(raw_path.relative_to(ROOT))}
        except requests.RequestException as exc:
            self.log({"url": url, "retrieved_utc": now(), "error_type": type(exc).__name__,
                      "error": str(exc), "automatic_retry": False})
            raise
        finally:
            self.last_completed = time.monotonic()
        RAW.mkdir(parents=True, exist_ok=True)
        raw_path.write_bytes(raw)
        write_json(meta_path, meta)
        self.log({**meta, "cache_hit": False})
        require(body_complete, "Response exceeds small-response bound; stopped without downloading more")
        require(meta["status"] == 200, f"HF rows HTTP {meta['status']}; stopped without retries or bypass")
        require(meta["revision"] == REVISION, "HF X-Revision differs or is missing; acquisition stopped")
        return json.loads(raw), meta


def extract_rows(payload, anchors):
    require(payload.get("partial") is False, "HF response is partial or omits partial status")
    require(payload.get("num_rows_total") == 100000, "Unexpected source dataset row count")
    wrappers = payload.get("rows")
    require(isinstance(wrappers, list) and len(wrappers) == len(anchors), "HF row count differs from request")
    result = []
    for wrapper, anchor in zip(wrappers, anchors):
        require(wrapper.get("truncated_cells") == [], "Truncated cells or missing truncation status")
        require(wrapper.get("row_idx") == anchor["source_snapshot_row"], "HF row offset differs")
        row = wrapper.get("row", {})
        require(row.get("id") == anchor["corpus_id"] and row.get("page_name") == anchor["source_title"],
                "HF source ID/title differs from fixed selection")
        require(isinstance(row.get("timestamp"), list) and isinstance(row.get("target"), list),
                "HF timestamp/target is not an untruncated array")
        result.append(row)
    return result


def inspect_row(row):
    timestamps, targets = row["timestamp"], row["target"]
    dates, invalid_dates = [], []
    for index, value in enumerate(timestamps):
        try:
            require(isinstance(value, str), "Timestamp is not a string")
            date = datetime.fromisoformat(value.replace("Z", "+00:00"))
            dates.append(date.replace(tzinfo=timezone.utc) if date.tzinfo is None else date.astimezone(timezone.utc))
        except (ValueError, TypeError, RuntimeError):
            invalid_dates.append(index)
    counts = Counter()
    finite_values = []
    issue_positions = {key: [] for key in ("null", "invalid_type", "nonfinite", "zero", "negative")}
    for index, value in enumerate(targets):
        if value is None:
            kind = "null"
        elif type(value) not in (int, float):
            kind = "invalid_type"
        elif not math.isfinite(value):
            kind = "nonfinite"
        else:
            finite_values.append(value)
            kind = "zero" if value == 0 else "negative" if value < 0 else "positive"
        counts[kind] += 1
        if kind in issue_positions:
            issue_positions[kind].append(index)
    full_dates = not invalid_dates and dates == EXPECTED_DATES
    complete = full_dates and len(targets) == 2741 and not any(counts[key] for key in ("null", "invalid_type", "nonfinite"))
    return {"id": row["id"], "page_name": row["page_name"],
            "timestamp_count": len(timestamps), "target_count": len(targets),
            "invalid_timestamp_positions": invalid_dates,
            "duplicate_parsed_timestamps": len(dates) - len(set(dates)),
            "exact_expected_2741_midnight_utc_dates": full_dates,
            "regular_daily_in_original_order": not invalid_dates and len(dates) > 1
                and all(b - a == timedelta(days=1) for a, b in zip(dates, dates[1:])),
            "first_timestamp": timestamps[0] if timestamps else None,
            "last_timestamp": timestamps[-1] if timestamps else None,
            "target_counts": {key: counts[key] for key in ("null", "invalid_type", "nonfinite", "zero", "negative", "positive")},
            "target_issue_positions": issue_positions,
            "minimum_finite_target": min(finite_values) if finite_values else None,
            "maximum_finite_target": max(finite_values) if finite_values else None,
            "full_expected_dates_and_finite_targets": complete,
            "complete_strictly_positive": complete and counts["positive"] == 2741}


def main():
    selection, batches = source_plan()
    client = AnchorClient()
    report = {"schema_version": 1, "status": "in_progress", "started_utc": now(),
              "source_revision": REVISION, "selection_sha256": SELECTION_SHA,
              "source_membership_sha256": selection["source_membership_sha256"],
              "selected_pages": 60, "maximum_batch_rows": 5,
              "request_plan": [{"offset": group[0]["source_snapshot_row"], "length": len(group)} for group in batches],
              "responses": [], "rows": [],
              "limitations": ["This is the preselected 60-source-title panel, not a random corpus sample.",
                              "Source values do not establish omitted-page eligibility or the original selection algorithm.",
                              "No Wikimedia data, model predictions, or actual checkpoint exposure are verified here."]}
    data = {"schema_version": 1, "source_revision": REVISION, "selection_sha256": SELECTION_SHA,
            "timestamp_interpretation": "Naive source timestamps interpreted as UTC; exact midnight sequence audited.",
            "nonfinite_encoding": "If present, nonfinite floats are stored as {nonfinite_float: repr}; raw responses remain authoritative.",
            "status": "in_progress", "rows": []}
    write_json(AUDIT_OUT, report)
    write_json(VALUES, data)
    try:
        for batch in batches:
            payload, meta = client.get(batch[0]["source_snapshot_row"], len(batch))
            rows = extract_rows(payload, batch)
            report["responses"].append(meta)
            for anchor, row in zip(batch, rows):
                report["rows"].append({**inspect_row(row), "source_snapshot_row": anchor["source_snapshot_row"],
                                       "selection_roles": anchor["selection_roles"], "raw_response_sha256": meta["sha256"]})
                data["rows"].append({**anchor, "timestamp": row["timestamp"], "target": row["target"],
                                     "raw_response_sha256": meta["sha256"], "raw_response_path": meta["raw_response_path"]})
            write_json(AUDIT_OUT, report)
            write_json(VALUES, data)
            print(json.dumps({"source_pages_audited": len(report["rows"]), "batch_offset": batch[0]["source_snapshot_row"],
                              "revision_verified": meta["revision"]}), flush=True)
        require(len(report["rows"]) == len({row["id"] for row in report["rows"]}) == 60, "Final panel incomplete or duplicated")
        report["summary"] = {
            "pages_audited": len(report["rows"]), "target_values_audited": sum(row["target_count"] for row in report["rows"]),
            "pages_with_exact_expected_dates": sum(row["exact_expected_2741_midnight_utc_dates"] for row in report["rows"]),
            "pages_full_and_finite": sum(row["full_expected_dates_and_finite_targets"] for row in report["rows"]),
            "pages_complete_strictly_positive": sum(row["complete_strictly_positive"] for row in report["rows"]),
            "target_counts": {key: sum(row["target_counts"][key] for row in report["rows"])
                              for key in ("null", "invalid_type", "nonfinite", "zero", "negative", "positive")},
        }
        report["status"] = "completed_all_60_complete_positive" if report["summary"]["pages_complete_strictly_positive"] == 60 else "completed_with_integrity_findings"
    except Exception as exc:
        report.update(status="stopped", error_type=type(exc).__name__, error_message=str(exc))
        raise
    finally:
        report["finished_utc"] = now()
        report["network_requests_this_run"] = client.network_requests
        data["status"] = report["status"]
        write_json(VALUES, data)
        report["values_file"] = {"path": str(VALUES.relative_to(ROOT)), "sha256": sha(VALUES.read_bytes())}
        write_json(AUDIT_OUT, report)
        client.session.close()
    print(json.dumps({"status": report["status"], **report["summary"]}), flush=True)


if __name__ == "__main__":
    main()
