"""Offline join of expanded candidates to the locked 60-source-title panel.

Usage:
    python3 scripts/link_expanded_source_anchors.py \
        --input data/manifests/boundary_candidates_n40.json \
        --output data/manifests/expanded_source_anchor_links_n40.json

No network, candidate mutation, source-panel refresh, or exposure relabeling.
The fixed hashes deliberately reject a changed panel until this audit is versioned.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SELECTION = ROOT / "data/manifests/source_anchor_selection.json"
CROSSWALK = ROOT / "data/manifests/source_anchor_crosswalk.json"
MEMBERSHIP = ROOT / "data/manifests/wiki_public_membership.csv"
AUDIT = ROOT / "evidence/WIKI_MANIFEST_AUDIT.json"
PINNED_SELECTION_SHA = "25ad00820e90937e6421d307d3eda86c925ace300a43652967519c36c925260d"
PINNED_CROSSWALK_SHA = "280521d9210fc8f46f8fc2a60b8eb278a695a38955a00dfc38f55903d7cc8048"
TOOL = "link_expanded_source_anchors"


def digest(content):
    return hashlib.sha256(content).hexdigest()


def load_json(path):
    content = path.read_bytes()
    return json.loads(content), digest(content)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def title_key(value):
    return value.replace(" ", "_")


def project_path(value):
    path = (ROOT / value).resolve()
    require(path.is_relative_to(ROOT), f"Input provenance path leaves project: {value}")
    return path


def verified_panel():
    selection, selection_sha = load_json(SELECTION)
    crosswalk, crosswalk_sha = load_json(CROSSWALK)
    audit, audit_sha = load_json(AUDIT)
    membership_bytes = MEMBERSHIP.read_bytes()
    membership_sha = digest(membership_bytes)
    require(selection_sha == PINNED_SELECTION_SHA, "Locked selection hash changed")
    require(crosswalk_sha == PINNED_CROSSWALK_SHA, "Locked crosswalk hash changed")
    require(crosswalk["selection_sha256"] == selection_sha,
            "Crosswalk does not reference the locked selection")
    require(crosswalk["status"] == "completed", "Crosswalk is not completed")
    require(selection["source_revision"] == audit["source_revision"], "Source revision differs")
    require(selection["source_membership_sha256"] == membership_sha == audit["csv_sha256"],
            "Membership CSV does not match the locked selection and audit")

    source = {row["page_name"]: row for row in csv.DictReader(io.StringIO(membership_bytes.decode()))}
    require(len(source) == audit["unique_titles"], "Unexpected membership title count")
    selected = {row["source_title"]: row for row in selection["rows"]}
    resolved = {row["source_title"]: row for row in crosswalk["rows"]}
    require(len(selected) == len(selection["rows"]) == 60, "Expected 60 unique source anchors")
    require(len(resolved) == len(crosswalk["rows"]) and set(resolved) == set(selected),
            "Crosswalk source titles differ from selection")
    for title, row in selected.items():
        require(title in source, f"Anchor not in fixed source list: {title}")
        require(row["corpus_id"] == source[title]["id"], f"Source ID mismatch: {title}")
        require(all(resolved[title].get(key) == value for key, value in row.items()),
                f"Crosswalk altered a selected source field: {title}")

    response_checks = []
    requested = []
    for batch in crosswalk["batches"]:
        raw_path = project_path(batch["raw_response_path"])
        raw_sha = digest(raw_path.read_bytes())
        require(raw_sha == batch["request_metadata"]["sha256"],
                f"Cached source response hash mismatch: {raw_path}")
        requested.extend(batch["requested_source_titles"])
        response_checks.append({"path": str(raw_path.relative_to(ROOT)), "sha256": raw_sha})
    require(Counter(requested) == Counter(selected.keys()), "Source batches do not cover selection once")

    by_pageid = {}
    for row in resolved.values():
        if row["resolution_status"] == "resolved_current_page":
            pageid = row["current_pageid"]
            require(type(pageid) is int and pageid > 0, "Invalid resolved source page ID")
            by_pageid.setdefault(pageid, []).append(row)
    evidence = {
        "selection_path": str(SELECTION.relative_to(ROOT)),
        "selection_sha256": selection_sha,
        "crosswalk_path": str(CROSSWALK.relative_to(ROOT)),
        "crosswalk_sha256": crosswalk_sha,
        "crosswalk_finished_utc": crosswalk.get("finished_utc"),
        "source_revision": selection["source_revision"],
        "membership_csv_sha256": membership_sha,
        "membership_audit_sha256": audit_sha,
        "source_panel_titles": len(selected),
        "source_panel_resolved_titles": sum(len(rows) for rows in by_pageid.values()),
        "cached_response_checks": response_checks,
    }
    return source, by_pageid, evidence


def join_rows(candidates, source, by_pageid):
    """Preserve every candidate field; append only a separately named diagnostic."""
    result = []
    for row in candidates:
        require("source_anchor_diagnostic" not in row, "Input already contains this diagnostic")
        pageid = row["current_pageid"]
        require(type(pageid) is int and pageid > 0, "Invalid candidate page ID")
        exact = title_key(row["current_title"]) in source
        original_label = row["released_corpus_membership"]
        require(original_label in ("included", "excluded"), "Exact candidate membership unresolved")
        require((original_label == "included") == exact,
                f"Stored exact membership disagrees with pinned CSV: {row['current_title']}")
        hits = sorted(by_pageid.get(pageid, []), key=lambda hit: hit["source_title"])
        aliases = [hit["source_title"] for hit in hits
                   if title_key(hit["source_title"]) != title_key(row["current_title"])]
        identity = ("exact_title_member" if exact else "anchor_panel_current_pageid_link"
                    if hits else "not_linked_by_this_panel")
        diagnostic = {
            "exact_current_title_in_full_source_list": exact,
            "identity_evidence": identity,
            "source_anchor_titles_resolving_to_same_current_pageid": [hit["source_title"] for hit in hits],
            "nonexact_source_anchor_titles": aliases,
            "source_anchor_links": hits,
            "historical_identity_verified_by_this_join": False,
            "original_eligibility_verified_by_this_join": False,
            "checkpoint_exposure_verified_by_this_join": False,
        }
        result.append({**row, "source_anchor_diagnostic": diagnostic})
    return result


def full_positive_snapshot(row):
    """Use available candidate checks only; never infer zero from missing data."""
    observation = row.get("historical_observation", {})
    return (row.get("old_revision_screen") == "supported_before_start"
            and row.get("current_title_confirmed") is True
            and row.get("current_missing") is False and row.get("current_redirect") is False
            and observation.get("complete_observed_api_series") is True
            and observation.get("zero_observations_returned") == 0)


def brief(row):
    return {key: row[key] for key in ("boundary", "side", "rank_from_boundary", "current_pageid",
                                     "current_title", "released_corpus_membership")} | {
        "identity_evidence": row["source_anchor_diagnostic"]["identity_evidence"],
        "source_titles": row["source_anchor_diagnostic"]["nonexact_source_anchor_titles"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Candidate snapshot; read exactly once")
    parser.add_argument("--output", required=True, type=Path, help="Separate diagnostic JSON")
    args = parser.parse_args()
    input_path, output_path = args.input.resolve(), args.output.resolve()
    require(input_path.is_relative_to(ROOT) and output_path.is_relative_to(ROOT), "Use project-local paths")
    require(output_path.suffix == ".json", "Output must be a JSON file")
    require(output_path not in {input_path, SELECTION, CROSSWALK, MEMBERSHIP, AUDIT},
            "Output would overwrite a protected input")
    if output_path.exists():
        require(json.loads(output_path.read_text()).get("generated_by") == TOOL,
                "Refusing to overwrite a file not produced by this tool")

    candidates, candidate_sha = load_json(input_path)
    source, by_pageid, panel = verified_panel()
    require(candidates["public_corpus_source"] == {
        "revision": panel["source_revision"], "membership_csv_sha256": panel["membership_csv_sha256"]},
        "Candidate source revision or membership hash differs from the fixed panel")
    parent = candidates.get("parent_snapshot")
    if parent:
        parent_path = project_path(parent["path"])
        require(digest(parent_path.read_bytes()) == parent["sha256"], "Candidate parent snapshot hash changed")
        require(output_path != parent_path, "Output would overwrite the parent snapshot")

    rows = join_rows(candidates["rows"], source, by_pageid)
    direction = {entry["id"]: entry["included_side"] for entry in candidates["config"]["boundaries"]}
    for row in rows:
        require(row["expected_included_side"] == (row["side"] == direction[row["boundary"]]),
                "Candidate expected direction disagrees with its config")
    alias_rows = [row for row in rows if row["source_anchor_diagnostic"]["identity_evidence"]
                  == "anchor_panel_current_pageid_link"]
    exceptions = [row for row in rows if full_positive_snapshot(row)
                  and (row["released_corpus_membership"] == "included") != row["expected_included_side"]]
    pending = sum(row.get("pageview_status") in (None, "pending") for row in rows)
    report = {
        "schema_version": 1, "generated_by": TOOL, "offline_only": True,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_path": str(input_path.relative_to(ROOT)), "candidate_snapshot_sha256": candidate_sha,
        "candidate_parent_snapshot_unchanged": parent,
        "source_panel": panel,
        "candidate_acquisition_snapshot": {"rows": len(rows), "pageview_status_missing_or_pending": pending},
        "summary": {
            "identity_evidence_counts": dict(Counter(row["source_anchor_diagnostic"]["identity_evidence"] for row in rows)),
            "nonexact_pageid_links": [brief(row) for row in alias_rows],
            "full_positive_direction_exceptions_at_snapshot": [brief(row) for row in exceptions],
        },
        "limitations": [
            "Only the fixed 60-source-title panel was resolved; no link does not exclude other source aliases.",
            "A cached current-page-ID link is limited identity evidence, not proof of historical title continuity.",
            "Every original candidate field and exact-membership exception is preserved without relabeling.",
            "Original eligibility and checkpoint/window exposure are not changed or verified by this join.",
            "Coverage and full-positive exceptions describe this captured snapshot; acquisition may still be ongoing.",
        ],
        "rows": rows,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=output_path.parent, prefix=output_path.name + ".",
                                         suffix=".tmp", delete=False, encoding="utf-8") as handle:
            temporary = Path(handle.name)
            json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, output_path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    print(json.dumps({"output": str(output_path), "candidate_snapshot_sha256": candidate_sha,
                      "rows": len(rows), **report["summary"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
