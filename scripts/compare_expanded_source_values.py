"""Compare every available exact-member/pinned-panel overlap, entirely offline.

Example:
    python3 scripts/compare_expanded_source_values.py \
        --input data/manifests/boundary_candidates_n40.json \
        --output evidence/EXPANDED_SOURCE_COMPARISON_n40.json

All exact members appear in the report, including pending API observations and
members outside the fixed 60-title source panel. Nothing is filled or relabeled.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
SOURCE_AUDIT = ROOT / "evidence/SOURCE_ANCHOR_VALUES_AUDIT.json"
SELECTION = ROOT / "data/manifests/source_anchor_selection.json"
MEMBERSHIP = ROOT / "data/manifests/wiki_public_membership.csv"
REVISION = "eeecad0b82a8c237e212ce6f8d1abecb513e2cec"
SELECTION_SHA = "25ad00820e90937e6421d307d3eda86c925ace300a43652967519c36c925260d"
TOOL = "compare_expanded_source_values"
START = datetime(2015, 7, 1, tzinfo=timezone.utc)
EXPECTED = [START + timedelta(days=i) for i in range(2741)]
EXPECTED_DAY_SET = {date.date().isoformat() for date in EXPECTED}
SEMANTICS = {"project": "en.wikipedia", "access": "all-access", "agent": "user", "granularity": "daily"}


def sha(content):
    return hashlib.sha256(content).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    content = path.read_bytes()
    return json.loads(content), sha(content)


def title_key(value):
    return value.replace(" ", "_")


def project_path(value):
    path = (ROOT / value).resolve()
    require(path.is_relative_to(ROOT), "Provenance path leaves project")
    return path


def source_reference():
    audit, audit_sha = read_json(SOURCE_AUDIT)
    selection, selection_sha = read_json(SELECTION)
    require(selection_sha == SELECTION_SHA == audit["selection_sha256"], "Source selection hash mismatch")
    require(audit["source_revision"] == selection["source_revision"] == REVISION, "Source revision mismatch")
    require(audit["status"] == "completed_all_60_complete_positive", "Source audit is not fully verified")
    values_path = project_path(audit["values_file"]["path"])
    values, values_sha = read_json(values_path)
    require(values_sha == audit["values_file"]["sha256"], "Audited source values hash mismatch")
    require(values["source_revision"] == REVISION and values["selection_sha256"] == selection_sha,
            "Values revision/selection mismatch")
    membership_bytes = MEMBERSHIP.read_bytes()
    membership_sha = sha(membership_bytes)
    require(membership_sha == audit["source_membership_sha256"] == selection["source_membership_sha256"],
            "Membership CSV hash mismatch")
    members = {row["page_name"]: row for row in csv.DictReader(io.StringIO(membership_bytes.decode()))}
    selected = {row["source_title"]: row for row in selection["rows"]}
    by_title = {row["source_title"]: row for row in values["rows"]}
    require(len(values["rows"]) == len(by_title) == len(selected) == 60 and set(by_title) == set(selected),
            "Source values do not cover the fixed 60 unique titles")
    for title, row in by_title.items():
        require(all(row.get(key) == value for key, value in selected[title].items()), "Source identity metadata changed")
        require(row["corpus_id"] == members[title]["id"], "Source ID differs from full manifest")
        dates = []
        for timestamp in row["timestamp"]:
            date = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
            dates.append(date.replace(tzinfo=timezone.utc) if date.tzinfo is None else date.astimezone(timezone.utc))
        require(dates == EXPECTED and len(row["target"]) == 2741, "Source date/value sequence differs from expected range")
        require(all(type(value) in (int, float) and math.isfinite(value) and value > 0 for value in row["target"]),
                "Source values no longer match the completed-positive audit")
    evidence = {"audit_path": str(SOURCE_AUDIT.relative_to(ROOT)), "audit_sha256": audit_sha,
                "values_path": str(values_path.relative_to(ROOT)), "values_sha256": values_sha,
                "selection_sha256": selection_sha, "source_revision": REVISION,
                "membership_csv_sha256": membership_sha, "panel_pages": len(by_title)}
    return members, by_title, evidence, values_path


def compare_payload(payload, source_row, expected_article):
    """Report gaps/duplicates; only unique, valid observations can be compared."""
    items = payload.get("items")
    if not isinstance(items, list):
        return {"comparison_status": "api_semantics_error", "semantic_errors": ["items_not_list"],
                "full_2741_day_exact_match": False, "compared_days": 0}
    semantics_errors = set()
    if not items:
        semantics_errors.add("empty_items")
    dated = defaultdict(list)
    invalid_timestamps, invalid_values = [], []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            semantics_errors.add("item_not_object")
            invalid_timestamps.append({"item_index": index, "timestamp": repr(item)})
            continue
        for field, value in SEMANTICS.items():
            if item.get(field) != value:
                semantics_errors.add("unexpected_" + field)
        article = item.get("article")
        if not isinstance(article, str) or title_key(article) != expected_article:
            semantics_errors.add("unexpected_article")
        timestamp = item.get("timestamp")
        try:
            require(isinstance(timestamp, str) and re.fullmatch(r"[0-9]{8}00", timestamp),
                    "Expected YYYYMMDD00 UTC daily timestamp")
            day = datetime.strptime(timestamp, "%Y%m%d%H").date().isoformat()
        except (ValueError, TypeError):
            invalid_timestamps.append({"item_index": index, "timestamp": repr(timestamp)})
            continue
        value = item.get("views")
        valid = type(value) in (int, float) and math.isfinite(value) and value >= 0
        dated[day].append({"item_index": index, "value": value, "valid": valid})
        if not valid:
            invalid_values.append({"date": day, "item_index": index, "value": repr(value)})

    duplicates = [{"date": day, "occurrences": len(entries)} for day, entries in sorted(dated.items()) if len(entries) > 1]
    absent = sorted(EXPECTED_DAY_SET - dated.keys())
    outside = sorted(dated.keys() - EXPECTED_DAY_SET)
    usable = {day: entries[0]["value"] for day, entries in dated.items()
              if day in EXPECTED_DAY_SET and len(entries) == 1 and entries[0]["valid"]}
    source = {date.date().isoformat(): value for date, value in zip(EXPECTED, source_row["target"])}
    differences = []
    equal_days = 0
    if not semantics_errors:
        for day, value in sorted(usable.items()):
            if value == source[day]:
                equal_days += 1
            else:
                differences.append({"date": day, "source_value": source[day], "api_value": value,
                                    "api_minus_source": value - source[day]})
    dates_exact = (set(dated) == EXPECTED_DAY_SET and len(items) == 2741 and not duplicates
                   and not invalid_timestamps)
    full = (not semantics_errors and dates_exact and not invalid_values and equal_days == 2741)
    return {"comparison_status": "api_semantics_error" if semantics_errors else "full_exact_match" if full else "comparison_discrepancy",
            "semantic_errors": sorted(semantics_errors), "api_items": len(items),
            "api_unique_parsed_dates": len(dated), "expected_days": 2741,
            "missing_api_dates": absent, "missing_api_date_count": len(absent),
            "duplicate_api_dates": duplicates, "duplicate_api_date_count": len(duplicates),
            "outside_api_dates": outside, "invalid_api_timestamps": invalid_timestamps,
            "invalid_api_values": invalid_values,
            "missing_or_unusable_api_dates": sorted(EXPECTED_DAY_SET - usable.keys()),
            "exact_expected_date_set_once": dates_exact,
            "compared_days": len(usable) if not semantics_errors else 0,
            "equal_days": equal_days, "unequal_days": len(differences), "differences": differences,
            "maximum_absolute_difference": max((abs(row["api_minus_source"]) for row in differences), default=0 if equal_days else None),
            "full_2741_day_exact_match": full}


def compare_candidate(row, source_row):
    if row.get("pageview_status") != "retrieved":
        return {"comparison_status": "pending_api", "pending_reason": row.get("pageview_status", "not_yet_recorded"),
                "full_2741_day_exact_match": False, "compared_days": 0}
    try:
        request = row["pageview_request"]
        article = title_key(row["current_title"])
        require(row["exact_api_title_key"] == article, "Candidate title/API key differs")
        expected_url = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/"
                        + quote(article, safe="") + "/daily/2015070100/2022123100")
        require(request["url"] == expected_url and request["http_status"] == 200, "API URL or HTTP status differs")
        stem = sha(request["url"].encode())
        raw_path = ROOT / "data/raw/boundary_screen" / f"{stem}.json"
        meta_path = raw_path.with_name(stem + ".meta.json")
        payload, raw_sha = read_json(raw_path)
        meta, meta_sha = read_json(meta_path)
        require(raw_sha == request["sha256"] == meta["sha256"], "API cached response hash differs")
        require(meta["url"] == request["url"] and meta["status"] == 200, "API metadata URL/status differs")
        result = compare_payload(payload, source_row, article)
        result["api_cache"] = {"raw_path": str(raw_path.relative_to(ROOT)), "sha256": raw_sha,
                               "metadata_sha256": meta_sha, "retrieved_utc": meta.get("retrieved_utc")}
        return result
    except (ValueError, TypeError, KeyError, OSError) as exc:
        return {"comparison_status": "api_cache_integrity_error", "error_type": type(exc).__name__,
                "error_message": str(exc), "full_2741_day_exact_match": False, "compared_days": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    input_path, output_path = args.input.resolve(), args.output.resolve()
    require(input_path.is_relative_to(ROOT) and output_path.is_relative_to(ROOT), "Use project-local input/output")
    require(output_path.suffix == ".json", "Output must be JSON")
    members, source_rows, source_evidence, values_path = source_reference()
    require(output_path not in {input_path, SOURCE_AUDIT, SELECTION, MEMBERSHIP, values_path}, "Output would overwrite input")
    if output_path.exists():
        require(json.loads(output_path.read_text()).get("generated_by") == TOOL, "Output exists and belongs to another task")
    candidates, candidate_sha = read_json(input_path)
    require(candidates["public_corpus_source"]["revision"] == REVISION
            and candidates["public_corpus_source"]["membership_csv_sha256"] == source_evidence["membership_csv_sha256"],
            "Candidate source revision/hash differs")
    config = candidates["config"]
    require(config["historical_start"] == "2015-07-01" and config["historical_end"] == "2022-12-31"
            and config["pageviews"] == SEMANTICS, "Candidate date range or API configuration differs")
    parent = candidates.get("parent_snapshot")
    if parent:
        parent_path = project_path(parent["path"])
        require(sha(parent_path.read_bytes()) == parent["sha256"], "Parent snapshot hash changed")
        require(output_path != parent_path, "Output would overwrite parent")
    rows = []
    for candidate in candidates["rows"]:
        key = title_key(candidate["current_title"])
        exact = key in members
        require(candidate["released_corpus_membership"] in ("included", "excluded"), "Exact candidate label unresolved")
        require((candidate["released_corpus_membership"] == "included") == exact,
                f"Candidate exact label differs from manifest: {candidate['current_title']}")
        if not exact:
            continue
        require(candidate["corpus_id"] == members[key]["id"], "Candidate corpus ID differs")
        info = {field: candidate[field] for field in ("boundary", "side", "rank_from_boundary", "current_pageid", "current_title",
                                                     "released_corpus_membership", "corpus_id")}
        info.update(api_acquisition_status=candidate.get("pageview_status", "not_yet_recorded"), source_panel_covered=key in source_rows)
        if key not in source_rows:
            result = {"comparison_status": "outside_source_anchor_panel", "full_2741_day_exact_match": False, "compared_days": 0}
        else:
            result = compare_candidate(candidate, source_rows[key])
        rows.append({**info, **result})
    statuses = dict(Counter(row["comparison_status"] for row in rows))
    summary = {"candidate_pages": len(candidates["rows"]), "exact_member_pages": len(rows),
               "exact_members_covered_by_source_panel": sum(row["source_panel_covered"] for row in rows),
               "exact_members_outside_source_panel": [row["current_title"] for row in rows if not row["source_panel_covered"]],
               "comparison_status_counts": statuses, "compared_days": sum(row["compared_days"] for row in rows),
               "equal_days": sum(row.get("equal_days", 0) for row in rows),
               "unequal_days": sum(row.get("unequal_days", 0) for row in rows),
               "full_2741_day_exact_matches": sum(row["full_2741_day_exact_match"] for row in rows)}
    report = {"schema_version": 1, "generated_by": TOOL, "offline_only": True,
              "generated_utc": datetime.now(timezone.utc).isoformat(),
              "candidate_path": str(input_path.relative_to(ROOT)), "candidate_snapshot_sha256": candidate_sha,
              "candidate_parent_snapshot_unchanged": parent, "source_reference": source_evidence,
              "summary": summary, "rows": rows,
              "limitations": ["Every exact current-title member is listed; only overlap with the fixed 60-source-title panel can be compared.",
                              "pending_api means observations unavailable for comparison; its reason may be ongoing work, intentional nonrequest, or an HTTP failure.",
                              "No dates are imputed, duplicate dates are not collapsed, and differences are not filtered by their magnitude.",
                              "A match checks measurement only; it does not establish historical identity, original eligibility, or checkpoint exposure.",
                              "This report records one input snapshot and does not follow subsequent acquisition changes."]}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(output_path)
    print(json.dumps({"output": str(output_path), "candidate_snapshot_sha256": candidate_sha, **summary}, ensure_ascii=False))


if __name__ == "__main__":
    main()
