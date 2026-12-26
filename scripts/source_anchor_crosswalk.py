"""Resolve a fixed source-title panel to current page IDs, without effect data.

This is a supplementary identity diagnostic. A current redirect/page-ID link
does not verify historical title stability, training exposure, or all aliases.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from boundary_screen import Client, CONFIG_PATH, MW, RAW, ROOT, title_key, write_json

MEMBERSHIP = ROOT / "data/manifests/wiki_public_membership.csv"
SELECTION = ROOT / "data/manifests/source_anchor_selection.json"
OUT = ROOT / "data/manifests/source_anchor_crosswalk.json"
PER_BOUNDARY = 20


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selection_plan(source_rows, boundaries):
    names = [row["page_name"] for row in source_rows]
    if len(names) != len(set(names)) or names != sorted(names):
        raise RuntimeError("Source title list must be unique and sorted as audited")
    indices = {name: n for n, name in enumerate(names)}
    selected = {}
    for boundary in boundaries:
        if boundary["included_side"] not in ("lower", "upper"):
            raise ValueError("Unknown included side")
        index = indices[boundary["anchor"]]
        direction = -1 if boundary["included_side"] == "lower" else 1
        for distance in range(PER_BOUNDARY):
            n = index + direction * distance
            if not 0 <= n < len(source_rows):
                raise RuntimeError("Not enough source titles on the specified included side")
            item = source_rows[n]
            entry = selected.setdefault(item["page_name"], {
                "source_title": item["page_name"], "corpus_id": item["id"],
                "source_snapshot_row": int(item["snapshot_row"]),
                "source_file": item["source_file"], "row_in_file": int(item["row_in_file"]),
                "selection_roles": [],
            })
            entry["selection_roles"].append({"boundary": boundary["id"],
                "anchor": boundary["anchor"], "included_side": boundary["included_side"],
                "source_rank_distance": distance})
    return list(selected.values())


def locked_selection():
    config = json.loads(CONFIG_PATH.read_text())
    audit = json.loads((ROOT / "evidence/WIKI_MANIFEST_AUDIT.json").read_text())
    if sha(MEMBERSHIP) != audit["csv_sha256"]:
        raise RuntimeError("Membership list differs from the audited source snapshot")
    with MEMBERSHIP.open() as handle:
        source_rows = list(csv.DictReader(handle))
    plan = {
        "schema_version": 1,
        "purpose": "supplementary source-anchor identity diagnostic; no model selection or outcomes",
        "source_membership_sha256": sha(MEMBERSHIP),
        "source_revision": audit["source_revision"],
        "boundary_config_sha256": sha(CONFIG_PATH),
        "titles_per_boundary": PER_BOUNDARY,
        "selection_rule": "anchor plus nearest 19 stored source titles toward the included side; deduplicate source title, retaining all roles",
        "rows": selection_plan(source_rows, config["boundaries"]),
    }
    if SELECTION.exists():
        existing = json.loads(SELECTION.read_text())
        if {k: v for k, v in existing.items() if k != "created_utc"} != plan:
            raise RuntimeError("Locked source-anchor selection differs; preserve and version old design before changing it")
        return existing, source_rows
    plan["created_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(SELECTION, plan)
    return plan, source_rows


def resolve_source(source, payload):
    query = payload.get("query", {})
    if not isinstance(query.get("pages"), list):
        raise RuntimeError("Expected formatversion=2 query.pages list")
    edge_sets = [(kind, query.get(kind, [])) for kind in ("normalized", "converted", "redirects")]
    current = source["source_title"]
    trace, visited = [], {current}
    while True:
        edge = next(((kind, item) for kind, records in edge_sets for item in records
                     if item.get("from") == current and item.get("to") != current), None)
        if edge is None:
            break
        kind, item = edge
        trace.append({"kind": kind, **item})
        current = item["to"]
        if current in visited:
            return {**source, "resolution_status": "unresolved_chain_cycle", "resolution_trace": trace,
                    "current_pageid": None, "current_title": None}
        visited.add(current)
    pages = [page for page in query["pages"] if title_key(page.get("title", "")) == title_key(current)]
    if len(pages) != 1:
        return {**source, "resolution_status": "unresolved_response_mapping", "resolved_request_title": current,
                "resolution_trace": trace, "current_pageid": None, "current_title": None}
    page = pages[0]
    status = "resolved_current_page"
    if bool(page.get("missing", False)):
        status = "currently_missing"
    elif bool(page.get("invalid", False)):
        status = "invalid_title"
    elif bool(page.get("redirect", False)):
        status = "unresolved_remaining_redirect"
    elif not isinstance(page.get("pageid"), int) or page["pageid"] <= 0:
        status = "unresolved_pageid"
    return {**source, "resolution_status": status, "resolution_trace": trace,
            "resolved_request_title": current, "current_title": page.get("title"),
            "current_pageid": page.get("pageid") if status == "resolved_current_page" else None,
            "current_namespace": page.get("ns"),
            "source_title_equals_current_title": title_key(source["source_title"]) == title_key(page.get("title", "")),
            "current_page_properties": page.get("pageprops", {}),
            "historical_title_identity": "unresolved", "checkpoint_exposure_status": "unresolved"}


def candidate_links(resolved, source_rows):
    path = ROOT / "data/manifests/boundary_candidates.json"
    if not path.exists():
        return {"status": "current_candidate_snapshot_absent", "rows": []}
    candidate_bytes = path.read_bytes()
    candidates = json.loads(candidate_bytes)
    names = {item["page_name"] for item in source_rows}
    by_pageid = {}
    for row in resolved:
        if row["resolution_status"] == "resolved_current_page":
            by_pageid.setdefault(row["current_pageid"], []).append(row["source_title"])
    links = []
    for row in candidates["rows"]:
        exact = title_key(row["current_title"]) in names
        hits = sorted(set(by_pageid.get(row["current_pageid"], [])))
        links.append({"boundary": row["boundary"], "side": row["side"],
            "current_pageid": row["current_pageid"], "current_title": row["current_title"],
            "exact_current_title_in_full_source_list": exact,
            "source_anchor_titles_resolving_to_same_current_pageid": hits,
            "identity_evidence": "exact_title_member" if exact else "anchor_panel_current_pageid_link" if hits else "not_linked_by_this_panel",
            "historical_title_identity": "unresolved", "checkpoint_exposure_status": "unresolved"})
    return {"status": "limited_current_pageid_join_completed", "candidate_snapshot_sha256": hashlib.sha256(candidate_bytes).hexdigest(),
            "scope": "Only this source-anchor panel was resolved; no match does not exclude other source aliases.", "rows": links}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["select", "resolve", "all"], default="all")
    args = parser.parse_args()
    if args.stage == "resolve" and not SELECTION.exists():
        raise RuntimeError("Run --stage select first to lock the panel before resolution")
    selection, source_rows = locked_selection()
    print(json.dumps({"selection_locked": str(SELECTION), "unique_source_titles": len(selection["rows"]),
                      "boundary_roles": sum(len(x["selection_roles"]) for x in selection["rows"])}), flush=True)
    if args.stage == "select":
        return
    selection_sha = sha(SELECTION)
    if OUT.exists() and json.loads(OUT.read_text())["selection_sha256"] != selection_sha:
        raise RuntimeError("Crosswalk already exists for a different selection")
    report = {"schema_version": 1, "selection_sha256": selection_sha, "status": "in_progress",
        "started_utc": datetime.now(timezone.utc).isoformat(), "batches": [], "rows": [],
        "limitations": ["This panel supplements, and never replaces, the 120 current-title candidates.",
            "Current redirects/page IDs do not verify historical title stability or actual model exposure.",
            "Unlinked candidates are not proven absent under all aliases in the full source corpus."]}
    client = Client(log_path=ROOT / "evidence/SOURCE_ANCHOR_HTTP_LOG.json")
    try:
        for start in range(0, len(selection["rows"]), 20):
            batch = selection["rows"][start:start+20]
            params = {"action": "query", "titles": "|".join(x["source_title"] for x in batch), "redirects": 1,
                "prop": "info|pageprops", "ppprop": "disambiguation|wikibase_item", "format": "json", "formatversion": 2}
            payload, meta = client.get(MW, params)
            if payload.get("continue"):
                raise RuntimeError("Unexpected truncated query; do not silently accept an incomplete crosswalk")
            key = hashlib.sha256(meta["url"].encode()).hexdigest()
            query = payload.get("query", {})
            report["batches"].append({"requested_source_titles": [x["source_title"] for x in batch],
                "request_metadata": meta, "raw_response_path": str((RAW / f"{key}.json").relative_to(ROOT)),
                "normalized": query.get("normalized", []), "converted": query.get("converted", []),
                "redirects": query.get("redirects", [])})
            report["rows"].extend(resolve_source(row, payload) for row in batch)
            write_json(OUT, report)
            print(json.dumps({"resolved_source_entries": len(report["rows"])}), flush=True)
        report["candidate_links"] = candidate_links(report["rows"], source_rows)
        report["status"] = "completed"
    except Exception as exc:
        report.update(status="interrupted", error_type=type(exc).__name__, error_message=str(exc))
        raise
    finally:
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(OUT, report)
        write_json(ROOT / "evidence/SOURCE_ANCHOR_REQUEST_LOG.json", {"requests_in_this_invocation": client.requests,
            "batch_metadata_including_cached_requests": [b["request_metadata"] for b in report["batches"]]})
    print(json.dumps({"status": report["status"], "crosswalk": str(OUT)}), flush=True)


if __name__ == "__main__":
    main()
