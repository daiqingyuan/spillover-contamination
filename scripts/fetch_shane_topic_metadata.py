# Public copy (2026-12-23); the original, SHA-256 ca6c94cdd3ec9b762d1c524f8f5ad6ade7b73aba5ebc40b125566d9b00e7a593, is not part of this release.
# Internal remarks are reworded; only such text is changed.
"""Fetch current Wikidata metadata for the 26 frozen Shane P candidates only.

Reuse checksum-verified n40 item/label responses, request only missing entities,
and retain original retrieval times. This does not infer historical occupations
or classify topics using corpus membership.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from boundary_screen import RAW, ROOT, write_json
from fetch_boundary_topic_metadata import (
    API, BATCH_SIZE, PROPERTIES, MetadataClient, build_rows, entity_map,
    extract_claims, is_available, is_p_candidate, request_batches,
)

EXPECTED_INPUT_SHA256 = "22e133d21627fc08a67d1a5e50b6bb89b328038b25245550f266fb50d022cdfd"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verified_cached_entities(source):
    """Read an existing public API response only after checking its provenance."""
    request_id = sha(source["url"].encode())
    if request_id != source["request_id"]:
        raise RuntimeError("Reused request ID does not match URL")
    raw_path = RAW / f"{request_id}.json"
    meta_path = RAW / f"{request_id}.meta.json"
    body = raw_path.read_bytes()
    meta = json.loads(meta_path.read_text())
    if (sha(body) != source["sha256"] or meta["sha256"] != source["sha256"]
            or meta["url"] != source["url"] or meta["status"] != 200
            or meta["retrieved_utc"] != source["retrieved_utc"]):
        raise RuntimeError("Reused cache provenance mismatch")
    payload = json.loads(body)
    if "error" in payload:
        raise RuntimeError("Reused API error is not usable metadata")
    return entity_map(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/manifests/boundary_candidates_n80.json")
    parser.add_argument("--reuse", type=Path, default=ROOT / "data/manifests/boundary_topic_metadata_n40.json")
    parser.add_argument("--output", type=Path, default=ROOT / "data/manifests/shane_topic_metadata.json")
    args = parser.parse_args()
    input_path, reuse_path, output_path = args.input.resolve(), args.reuse.resolve(), args.output.resolve()
    if len({input_path, reuse_path, output_path}) != 3:
        raise ValueError("Input, reuse source and output must be different files")
    input_bytes, reuse_bytes = input_path.read_bytes(), reuse_path.read_bytes()
    if sha(input_bytes) != EXPECTED_INPUT_SHA256:
        raise ValueError("Input is not the expected complete n80 snapshot")
    bundle, previous = json.loads(input_bytes), json.loads(reuse_bytes)
    selected = [(i, row) for i, row in enumerate(bundle["rows"])
                if row.get("boundary") == "shane_start" and is_p_candidate(row)]
    cohort_counts = dict(Counter(row["released_corpus_membership"] for _, row in selected))
    if len(selected) != 26 or cohort_counts != {"excluded": 12, "included": 14}:
        raise ValueError("Frozen Shane P cohort differs from 26 pages (14 included, 12 excluded)")
    old_by_pageid = {row["current_pageid"]: row for row in previous["rows"]}
    reuse_qids = set()
    for _, row in selected:
        old = old_by_pageid.get(row["current_pageid"])
        if old is not None:
            if any(old.get(k) != row.get(k) for k in ("current_title", "wikidata_item")):
                raise RuntimeError("Reused current page identity changed")
            reuse_qids.add(row["wikidata_item"])
    if len(reuse_qids) != 11:
        raise ValueError("Expected exactly 11 reusable Shane item identities")
    if output_path.exists():
        raise FileExistsError("Preserve existing output; do not overwrite a completed metadata artifact")
    log_path = output_path.with_name(output_path.stem + ".request_log.json")
    client = MetadataClient(log_path)
    prior_count = len(client.requests)
    audit, items, item_sources, values, value_sources = [], {}, {}, {}, {}
    try:
        for source in previous["requests"]:
            entities = verified_cached_entities(source)
            role = source["role"]
            selected_ids = reuse_qids if role == "candidate_items" else set(entities)
            reused = {qid: entity for qid, entity in entities.items() if qid in selected_ids}
            if not reused:
                continue
            audit.append({**source, "cache_hit": True, "reused_from_metadata": str(reuse_path),
                          "reused_entity_ids": sorted(reused), "original_cache_hit": source.get("cache_hit")})
            target, sources = (items, item_sources) if role == "candidate_items" else (values, value_sources)
            target.update(reused)
            sources.update({qid: source["request_id"] for qid in reused})
        missing_ids = {row["wikidata_item"] for _, row in selected} - set(items)
        if len(missing_ids) != 15 or set(items) != reuse_qids:
            raise RuntimeError("Verified cache did not supply exactly the expected 11 items")
        new_items, new_sources = request_batches(client, missing_ids, "labels|descriptions|claims", "candidate_items", audit)
        items.update(new_items)
        item_sources.update(new_sources)
        target_ids = {claim["entity_id"] for item in items.values() if is_available(item)
                      for prop in PROPERTIES for claim in extract_claims(item, prop) if claim["entity_id"]}
        missing_values = target_ids - set(values)
        new_values, new_value_sources = request_batches(client, missing_values, "labels", "direct_P31_P106_values", audit)
        values.update(new_values)
        value_sources.update(new_value_sources)
        rows = build_rows(selected, items, item_sources, values, value_sources)
        source_by_request = {source["request_id"]: source for source in audit}
        for row in rows:
            source = source_by_request.get(row["item_request_id"], {})
            row["item_retrieved_utc"] = source.get("retrieved_utc")
            row["item_response_sha256"] = source.get("sha256")
            row["wikidata_source_url"] = "https://www.wikidata.org/wiki/" + row["wikidata_item"]
            row["reused_n40_item_metadata"] = row["wikidata_item"] in reuse_qids
            for prop in PROPERTIES:
                for claim in row[prop]:
                    label_source = source_by_request.get(claim["label_request_id"], {})
                    claim["label_retrieved_utc"] = label_source.get("retrieved_utc")
                    claim["label_response_sha256"] = label_source.get("sha256")
        if input_path.read_bytes() != input_bytes or reuse_path.read_bytes() != reuse_bytes:
            raise RuntimeError("Input or reuse artifact changed; output not written")
        report = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "input": str(input_path), "input_sha256": sha(input_bytes),
            "reuse_metadata": str(reuse_path), "reuse_metadata_sha256": sha(reuse_bytes),
            "config_sha256": bundle.get("config_sha256"),
            "script_sha256": sha(Path(__file__).read_bytes()),
            "helper_script_sha256": sha(Path(__file__).with_name("fetch_boundary_topic_metadata.py").read_bytes()),
            "client_source_sha256": sha(Path(__file__).with_name("boundary_screen.py").read_bytes()),
            "selection": "boundary=shane_start AND old_revision_screen=supported_before_start AND pageview_status=retrieved AND complete_observed_api_series=true AND zero_observations_returned=0",
            "selection_scope": "Frozen P diagnostic; original dump eligibility and checkpoint exposure remain unresolved",
            "P_candidate_count": len(rows), "cohort_counts_for_identity_check_only": cohort_counts,
            "reused_item_count": len(reuse_qids), "new_item_count": len(missing_ids),
            "reused_claim_value_count": len(target_ids - missing_values), "new_claim_value_count": len(missing_values),
            "resolved_item_count": sum(r["metadata_status"] == "retrieved" for r in rows),
            "direct_human_count": sum(r["human_status"] == "human" for r in rows),
            "api_endpoint": API, "batch_size_max": BATCH_SIZE,
            "request_log": str(log_path), "requests": audit,
            "prior_network_request_count": prior_count, "new_network_request_count": len(client.requests) - prior_count,
            "maxlag_retry_policy": previous["maxlag_retry_policy"],
            "metadata_time_scope": "Current public Wikidata state at each recorded item/label retrieval time, including unchanged n40 cache times. Not historical topic or occupation evidence.",
            "export_policy": previous["export_policy"], "raw_cache_note": previous["raw_cache_note"],
            "interpretation": previous["interpretation"] + [
                "No birth/death fields or other personal attributes are exported.",
                "No membership-based topic classification or historical activity-period inference is performed.",
            ],
            "source_pages": previous["source_pages"], "rows": rows,
        }
        write_json(output_path, report)
        print(json.dumps({"output": str(output_path), "rows": len(rows), "reused_items": len(reuse_qids),
                          "new_items": len(missing_ids), "new_claim_values": len(missing_values),
                          "resolved": report["resolved_item_count"], "new_network_requests": report["new_network_request_count"]}), flush=True)
    finally:
        client.session.close()


if __name__ == "__main__":
    main()
