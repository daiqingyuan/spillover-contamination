"""Fetch current Wikidata metadata for the frozen P diagnostic subset only.

P = old visible history + complete valid API daily series + zero returned zeros.
This script does not change candidates, membership labels, or eligibility. It
does not infer topics from titles. Only non-deprecated direct P31=Q5 is called
human; other instances retain their direct English P31 labels, or unknown.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from boundary_screen import Client, write_json

API = "https://www.wikidata.org/w/api.php"
BATCH_SIZE = 50
QID = re.compile(r"Q[1-9][0-9]*\Z")
PROPERTIES = ("P31", "P106")


class MetadataClient(Client):
    """Retain earlier attempts and retry only explicit API maxlag errors."""

    def __init__(self, log_path):
        super().__init__(log_path=log_path)
        if self.log_path.exists():
            previous = json.loads(self.log_path.read_text())
            if not isinstance(previous, list) or any(not isinstance(r, dict) for r in previous):
                raise ValueError("Existing request log has an unexpected format; preserve it")
            self.requests = previous
        else:
            write_json(self.log_path, [])

    def get(self, url, params=None, acceptable=(200,)):
        for attempt in range(1, 4):
            before = len(self.requests)
            try:
                return super().get(url, params, acceptable)
            except RuntimeError as exc:
                prefix = "MediaWiki API error: "
                message = str(exc)
                if not message.startswith(prefix):
                    raise
                try:
                    error = ast.literal_eval(message[len(prefix):])
                except (SyntaxError, ValueError):
                    raise exc
                if not isinstance(error, dict) or error.get("code") != "maxlag":
                    raise
                if len(self.requests) <= before:
                    # Do not attach a new failure to an unrelated old request.
                    raise
                meta = self.requests[-1]
                retry_after = str(meta.get("retry_after") or "").strip()
                delay = int(retry_after) if retry_after.isdigit() and int(retry_after) <= 60 else 30
                retry_planned = attempt < 3
                meta["api_error"] = error
                meta["maxlag_retry"] = {"attempt_for_this_call": attempt,
                                        "maximum_attempts": 3,
                                        "retry_planned": retry_planned,
                                        "wait_seconds": delay if retry_planned else None,
                                        "maxlag_parameter": params.get("maxlag") if params else None}
                write_json(self.log_path, self.requests)
                print(json.dumps({"api_error": "maxlag", "attempt": attempt,
                                  "retry_planned": retry_planned,
                                  "wait_seconds": delay if retry_planned else None}), flush=True)
                if not retry_planned:
                    raise
                time.sleep(delay)


def is_p_candidate(row):
    observation = row.get("historical_observation", {})
    zeros = observation.get("zero_observations_returned")
    return (
        row.get("old_revision_screen") == "supported_before_start"
        and row.get("pageview_status") == "retrieved"
        and observation.get("complete_observed_api_series") is True
        and isinstance(zeros, int) and not isinstance(zeros, bool) and zeros == 0
    )


def english_term(entity, field):
    term = entity.get(field, {}).get("en", {})
    return term.get("value") if term.get("language") == "en" else None


def entity_map(payload):
    entities = payload.get("entities")
    if isinstance(entities, dict):
        return entities
    if isinstance(entities, list):
        return {entity["id"]: entity for entity in entities if isinstance(entity, dict) and "id" in entity}
    raise RuntimeError("Wikidata response has no valid entities collection")


def is_available(entity):
    return (isinstance(entity, dict) and "missing" not in entity
            and "redirect" not in entity and "redirects" not in entity
            and QID.fullmatch(entity.get("id", "")) is not None)


def extract_claims(entity, prop):
    """Whitelist direct claim IDs/ranks; never copy editor or revision-user data."""
    result = []
    for claim in entity.get("claims", {}).get(prop, []):
        snak = claim.get("mainsnak", {})
        value = snak.get("datavalue", {}).get("value")
        entity_id = value.get("id") if isinstance(value, dict) else None
        entity_id = entity_id if isinstance(entity_id, str) and QID.fullmatch(entity_id) else None
        result.append({
            "entity_id": entity_id,
            "snak_type": snak.get("snaktype", "unknown"),
            "rank": claim.get("rank", "unknown"),
            "value_status": "entity_id" if entity_id else "no_resolved_entity_id",
        })
    return result


def request_batches(client, ids, props, role, audit):
    """Sequential calls to one public host; never more than 50 IDs per call."""
    entities = {}
    source_by_id = {}
    ordered = sorted(set(ids), key=lambda value: int(value[1:]))
    for offset in range(0, len(ordered), BATCH_SIZE):
        batch = ordered[offset:offset + BATCH_SIZE]
        if not batch or len(batch) > 50 or any(not QID.fullmatch(value) for value in batch):
            raise ValueError("Invalid Wikidata ID batch")
        params = {"action": "wbgetentities", "ids": "|".join(batch), "maxlag": 5,
                  "props": props, "languages": "en", "format": "json", "formatversion": 2}
        # Do not resolve redirects silently: exact returned identities are
        # checked below, and absent/redirect-only entities remain unknown.
        before = len(client.requests)
        payload, meta = client.get(API, params)
        received = entity_map(payload)
        request_id = hashlib.sha256(meta["url"].encode()).hexdigest()
        provenance = {"request_id": request_id, "role": role, "requested_entity_ids": batch,
                      "cache_hit": len(client.requests) == before, **meta}
        audit.append(provenance)
        for qid in batch:
            entity = received.get(qid, {})
            if entity.get("id") not in (None, qid):
                raise RuntimeError(f"Wikidata returned a different identity for {qid}")
            entities[qid] = entity
            source_by_id[qid] = request_id
        print(json.dumps({"metadata_batch": role, "entities": len(batch),
                          "request_id": request_id, "cache_hit": provenance["cache_hit"]}), flush=True)
    return entities, source_by_id


def build_rows(selected, items, item_sources, value_entities, value_sources):
    rows = []
    for index, candidate in selected:
        qid = candidate.get("wikidata_item")
        valid_qid = isinstance(qid, str) and QID.fullmatch(qid) is not None
        entity = items.get(qid, {}) if valid_qid else {}
        available = is_available(entity)
        props = {prop: extract_claims(entity, prop) if available else [] for prop in PROPERTIES}
        for claims in props.values():
            for claim in claims:
                target = value_entities.get(claim["entity_id"], {})
                claim["label_en"] = english_term(target, "labels") if is_available(target) else None
                claim["label_request_id"] = value_sources.get(claim["entity_id"])
                claim["label_status"] = "available" if claim["label_en"] else "unknown"
        direct_human = any(c["entity_id"] == "Q5" and c["rank"] in ("normal", "preferred")
                           for c in props["P31"])
        active_instances = [claim for claim in props["P31"] if claim["rank"] in ("normal", "preferred")]
        rows.append({
            "candidate_row_index": index,
            "current_pageid": candidate.get("current_pageid"),
            "current_title": candidate.get("current_title"),
            "wikidata_item": qid,
            "P_diagnostic_selected": True,
            "metadata_status": "retrieved" if available else ("no_valid_candidate_wikidata_item" if not valid_qid else "entity_unresolved"),
            "item_request_id": item_sources.get(qid) if valid_qid else None,
            "label_en": english_term(entity, "labels") if available else None,
            "description_en": english_term(entity, "descriptions") if available else None,
            "P31": props["P31"], "P106": props["P106"],
            "human_status": "human" if direct_human else "unknown",
            "human_rule": "non-deprecated direct P31=Q5; no subclass or title inference",
            "direct_instance_labels": [{"entity_id": c["entity_id"], "label_en": c["label_en"], "rank": c["rank"]}
                                       for c in active_instances],
            "topic_status": "direct_instance_labels_only" if any(c["label_en"] for c in active_instances) else "unknown",
            "historical_topic_status": "unknown",
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Completed frozen boundary candidate JSON")
    parser.add_argument("--output", type=Path, required=True, help="Separate current topic metadata JSON")
    args = parser.parse_args()
    input_path, output_path = args.input.resolve(), args.output.resolve()
    if input_path == output_path:
        raise ValueError("Metadata output must not replace the candidate snapshot")
    input_bytes = input_path.read_bytes()
    input_hash = hashlib.sha256(input_bytes).hexdigest()
    bundle = json.loads(input_bytes)
    if any("old_revision_screen" not in row for row in bundle["rows"]):
        raise ValueError("Candidate history screening is incomplete")
    if any(row.get("old_revision_screen") == "supported_before_start"
           and row.get("pageview_status") not in ("retrieved", "http_404_ambiguous", "response_semantics_unresolved")
           for row in bundle["rows"]):
        raise ValueError("Old-history pageview screening is incomplete")
    selected = [(index, row) for index, row in enumerate(bundle["rows"]) if is_p_candidate(row)]
    # Preserve previously tied outputs if the caller accidentally reuses an n40
    # filename for an n80 snapshot. Same-input reruns can reuse the checked cache.
    if output_path.exists():
        previous = json.loads(output_path.read_text())
        if previous.get("input_sha256") != input_hash:
            raise ValueError("Existing metadata belongs to another input; choose a new output path")
    log_path = output_path.with_name(output_path.stem + ".request_log.json")
    if log_path.resolve() == input_path:
        raise ValueError("Derived request log must not replace the candidate snapshot")
    client = MetadataClient(log_path=log_path)
    previous_network_requests = len(client.requests)
    audit = []
    ids = [r["wikidata_item"] for _, r in selected
           if isinstance(r.get("wikidata_item"), str) and QID.fullmatch(r["wikidata_item"])]
    items, item_sources = request_batches(client, ids, "labels|descriptions|claims", "candidate_items", audit)
    target_ids = {claim["entity_id"] for item in items.values() if is_available(item)
                  for prop in PROPERTIES for claim in extract_claims(item, prop) if claim["entity_id"]}
    values, value_sources = request_batches(client, target_ids, "labels", "direct_P31_P106_values", audit)
    rows = build_rows(selected, items, item_sources, values, value_sources)
    if input_path.read_bytes() != input_bytes:
        raise RuntimeError("Candidate snapshot changed during metadata retrieval; output not written")
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input": str(input_path), "input_sha256": input_hash,
        "config_sha256": bundle.get("config_sha256"),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "client_source_sha256": hashlib.sha256(Path(__file__).with_name("boundary_screen.py").read_bytes()).hexdigest(),
        "selection": "old_revision_screen=supported_before_start AND pageview_status=retrieved AND complete_observed_api_series=true AND zero_observations_returned=0",
        "selection_scope": "P diagnostic only; no claim of original training eligibility",
        "candidate_count": len(bundle["rows"]), "P_candidate_count": len(selected),
        "resolved_item_count": sum(r["metadata_status"] == "retrieved" for r in rows),
        "direct_human_count": sum(r["human_status"] == "human" for r in rows),
        "api_endpoint": API, "batch_size_max": BATCH_SIZE,
        "request_log": str(log_path), "requests": audit,
        "prior_network_request_count": previous_network_requests,
        "new_network_request_count": len(client.requests) - previous_network_requests,
        "maxlag_retry_policy": "Keep maxlag=5 and the same endpoint; at most two extra attempts per call. Honor numeric Retry-After <=60 seconds, otherwise wait 30 seconds. Preserve all old request logs.",
        "metadata_time_scope": "Current public Wikidata state at each recorded retrieved_utc; cached responses retain their original retrieval time. Not historical topic evidence.",
        "export_policy": "Whitelist English labels/descriptions and direct P31/P106 entity IDs/ranks/labels. Do not export editor usernames, user IDs, edit comments, revision histories, or unrelated claims.",
        "raw_cache_note": "boundary_screen.Client keeps checksum-verified raw API responses. wbgetentities claims returns all properties; only P31/P106 are exported here. No revision or editor-history endpoint is requested.",
        "interpretation": [
            "Metadata is for common-support diagnostics, not selecting pages to improve model results.",
            "Candidates and membership labels are not changed; candidate identities permit later joins.",
            "P31/P106 statements may have multiple ranks or no value; unresolved values and English labels remain unknown.",
            "Only non-deprecated direct P31=Q5 marks human. No title-based, subclass, or historical-topic inference is performed.",
            "Wikidata links and metadata can change; exact missing or redirect-only items remain unresolved.",
        ],
        "source_pages": ["https://www.wikidata.org/wiki/Wikidata:Data_access",
                         "https://www.wikidata.org/w/api.php?action=help&modules=wbgetentities",
                         "https://www.wikidata.org/wiki/Property:P31",
                         "https://www.wikidata.org/wiki/Property:P106"],
        "rows": rows,
    }
    write_json(output_path, report)
    print(json.dumps({"output": str(output_path), "P_candidates": len(rows),
                      "resolved_items": report["resolved_item_count"],
                      "direct_humans": report["direct_human_count"],
                      "network_requests": len(client.requests) - previous_network_requests,
                      "prior_network_requests_preserved": previous_network_requests,
                      "logical_requests": len(audit)}), flush=True)


if __name__ == "__main__":
    main()
