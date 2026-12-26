"""Build fixed title neighborhoods and audit observed historical support.

No model output is generated. API completeness is a diagnostic proxy, not proof
of the unpublished source-dump eligibility or checkpoint training membership.
"""
from __future__ import annotations

import argparse
import csv
import copy
import hashlib
import json
import math
import time
from datetime import datetime, date, timedelta, timezone
from pathlib import Path
from urllib.parse import quote, urlparse

import requests

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "protocol/boundary_screen_config.json"
RAW = ROOT / "data/raw/boundary_screen"
OUT = ROOT / "data/manifests/boundary_candidates.json"
UA = "PretrainingExposureAudit/0.1 (academic historical-title diagnostic; cached sequential requests) Python-requests"
MW = "https://en.wikipedia.org/w/api.php"


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


class Client:
    def __init__(self, log_path=None):
        self.session = requests.Session()
        self.session.headers["User-Agent"] = UA
        self.last = {}
        self.requests = []
        self.log_path = Path(log_path) if log_path else ROOT / "evidence/BOUNDARY_REQUEST_LOG.json"

    def get(self, url, params=None, acceptable=(200,)):
        prepared = requests.Request("GET", url, params=params).prepare()
        key = hashlib.sha256(prepared.url.encode()).hexdigest()
        path, meta_path = RAW / f"{key}.json", RAW / f"{key}.meta.json"
        if path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text())
            if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
                raise RuntimeError("Cached response checksum mismatch")
            if meta["status"] in acceptable:
                return json.loads(path.read_text()), meta
        host = urlparse(prepared.url).netloc
        interval = 5.0 if host == "wikimedia.org" else 1.0
        for attempt in range(3):
            time.sleep(max(0, interval - (time.monotonic() - self.last.get(host, 0))))
            response = self.session.get(prepared.url, timeout=45)
            self.last[host] = time.monotonic()
            meta = {"url": prepared.url, "status": response.status_code, "retrieved_utc": datetime.now(timezone.utc).isoformat(), "sha256": hashlib.sha256(response.content).hexdigest(), "bytes": len(response.content), "attempt": attempt + 1, "retry_after": response.headers.get("Retry-After")}
            self.requests.append(meta)
            write_json(self.log_path, self.requests)
            if response.status_code != 429:
                break
            wait = response.headers.get("Retry-After", "60")
            if not wait.isdigit() or int(wait) > 60 or attempt == 2:
                break
            wait = max(5, int(wait))
            print(json.dumps({"rate_limit_wait_seconds": wait, "host": host}), flush=True)
            time.sleep(wait)
        if response.status_code not in acceptable:
            raise RuntimeError(f"HTTP {response.status_code}; paused, no rate-limit bypass")
        payload = response.json()
        if "error" in payload:
            raise RuntimeError(f"MediaWiki API error: {payload['error']}")
        RAW.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
        write_json(meta_path, meta)
        return payload, meta


def title_key(title):
    return title.replace(" ", "_")


def classify_history(row, config):
    timestamp = row.get("earliest_visible_revision_timestamp")
    if not row.get("current_title_confirmed", False) or row.get("current_redirect") or row.get("current_missing"):
        return "identity_unresolved"
    if not timestamp:
        return "unknown"
    first = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    start = datetime.fromisoformat(config["historical_start"] + "T00:00:00+00:00")
    return "supported_before_start" if first <= start else "later_visible_history"


def response_semantics(payload, row):
    if not isinstance(payload.get("items"), list) or not payload["items"]:
        return ["missing_or_empty_items_in_http_200"]
    errors = set()
    for item in payload["items"]:
        for field, value in {"project":"en.wikipedia", "access":"all-access", "agent":"user", "granularity":"daily"}.items():
            if item.get(field) != value:
                errors.add("unexpected_" + field)
        if title_key(item.get("article", "")) != row["exact_api_title_key"]:
            errors.add("unexpected_article")
        if not isinstance(item.get("timestamp"), str) or len(item["timestamp"]) != 10:
            errors.add("invalid_timestamp")
    return sorted(errors)


def neighborhoods(client, config, membership):
    rows = []
    cohort_log = []
    for boundary in config["boundaries"]:
        for side, direction in [("lower", "descending"), ("upper", "ascending")]:
            continuation = {}
            seen_ids = set()
            local = []
            batches = 0
            exhausted = False
            while len(local) < config["pages_per_side"] and batches < config["maximum_pagination_batches_per_side"]:
                params = {"action": "query", "list": "allpages", "apfrom": boundary["anchor"], "apdir": direction, "aplimit": 50, "apnamespace": 0, "apfilterredir": "nonredirects", "format": "json", "formatversion": 2}
                if continuation:
                    params.pop("apfrom")
                    params.update(continuation)
                data, _ = client.get(MW, params)
                batches += 1
                for page in data.get("query", {}).get("allpages", []):
                    key = title_key(page["title"])
                    if key == boundary["anchor"] and side != boundary["included_side"]:
                        continue
                    if page["pageid"] in seen_ids:
                        continue
                    seen_ids.add(page["pageid"])
                    member = membership.get(key)
                    local.append({"boundary": boundary["id"], "anchor": boundary["anchor"], "side": side, "rank_from_boundary": len(local), "expected_included_side": side == boundary["included_side"], "current_pageid": page["pageid"], "current_title": page["title"], "exact_api_title_key": key, "released_corpus_membership": "included" if member else "excluded", "corpus_id": member["id"] if member else None, "checkpoint_exposure_status": "unresolved", "historical_title_identity": "unresolved", "original_dump_eligibility": "unresolved"})
                    if len(local) >= config["pages_per_side"]:
                        break
                continuation = data.get("continue", {})
                if not continuation:
                    exhausted = True
                    break
            rows.extend(local)
            cohort_log.append({"boundary": boundary["id"], "side": side, "pages": len(local), "batches": batches, "exhausted": exhausted, "pagination_cap_reached": batches >= config["maximum_pagination_batches_per_side"] and len(local) < config["pages_per_side"]})
            print(json.dumps(cohort_log[-1]), flush=True)
    return rows, cohort_log


def describe_dates(items, start, end):
    expected = set()
    d = start
    while d <= end:
        expected.add(d.isoformat())
        d += timedelta(days=1)
    values = {}
    invalid = 0
    duplicates = 0
    outside = 0
    for item in items:
        day = datetime.strptime(item["timestamp"][:8], "%Y%m%d").date().isoformat()
        if day not in expected:
            outside += 1
            continue
        if day in values:
            duplicates += 1
        y = item.get("views")
        if not isinstance(y, (int, float)) or not math.isfinite(y) or y < 0:
            invalid += 1
            continue
        values[day] = y
    absent = sorted(expected - values.keys())
    return {"expected_days": len(expected), "returned_unique_valid_days": len(values), "missing_days": len(absent), "first_missing_dates": absent[:12], "zero_observations_returned": sum(x == 0 for x in values.values()), "invalid_values": invalid, "duplicate_dates": duplicates, "outside_dates": outside, "complete_observed_api_series": not absent and invalid == duplicates == outside == 0}, values


def features(values, config):
    start, end = date.fromisoformat(config["feature_start"]), date.fromisoformat(config["feature_end"])
    d = start
    sequence = []
    while d <= end:
        sequence.append(values.get(d.isoformat()))
        d += timedelta(days=1)
    observed = [x for x in sequence if x is not None]
    result = {"feature_period": [start.isoformat(), end.isoformat()], "expected_days": len(sequence), "observed_days": len(observed), "coverage": len(observed)/len(sequence)}
    if not observed:
        return result
    mean = sum(observed)/len(observed)
    variance = sum((x-mean)**2 for x in observed)/len(observed)
    result.update(mean_observed=mean, log1p_mean_observed=math.log1p(mean), std_observed=math.sqrt(variance), cv_observed=math.sqrt(variance)/mean if mean else None, zero_rate_among_returned=sum(x == 0 for x in observed)/len(observed))
    pairs = [(sequence[i-7], sequence[i]) for i in range(7,len(sequence)) if sequence[i-7] is not None and sequence[i] is not None]
    if len(pairs) >= 3:
        ma,mb = sum(x[0] for x in pairs)/len(pairs),sum(x[1] for x in pairs)/len(pairs)
        va,vb = sum((x[0]-ma)**2 for x in pairs),sum((x[1]-mb)**2 for x in pairs)
        result["lag7_correlation_pairwise"] = sum((a-ma)*(b-mb) for a,b in pairs)/math.sqrt(va*vb) if va and vb else None
    return result


def reuse_parent(rows, config, parent_path):
    """Require a strictly larger, nested neighborhood before reusing evidence."""
    parent_bytes = parent_path.read_bytes()
    if hashlib.sha256(parent_bytes).hexdigest() != config.get('parent_snapshot_sha256'):
        raise RuntimeError('Parent snapshot differs from the expansion plan')
    parent = json.loads(parent_bytes)
    old_config = parent['config']
    for field in ['boundaries', 'namespace', 'current_redirect_filter', 'historical_start',
                  'historical_end', 'feature_start', 'feature_end', 'pageviews']:
        if config[field] != old_config[field]:
            raise RuntimeError(f'Expansion changed a frozen design field: {field}')
    if config['pages_per_side'] <= old_config['pages_per_side']:
        raise RuntimeError('Expansion must increase the fixed neighborhood size')
    old_rows = {(r['boundary'], r['side'], r['rank_from_boundary']): r for r in parent['rows']}
    copied = 0
    for row in rows:
        key = (row['boundary'], row['side'], row['rank_from_boundary'])
        old = old_rows.get(key)
        if old is None:
            continue
        for field in ['current_pageid', 'current_title', 'exact_api_title_key',
                      'released_corpus_membership', 'corpus_id']:
            if row[field] != old[field]:
                raise RuntimeError(f'Expanded neighborhood no longer nests the parent: {key}, {field}')
        row.update(copy.deepcopy(old))
        copied += 1
    if copied != len(parent['rows']):
        raise RuntimeError('Some parent candidates were not retained')
    return {'path': str(parent_path), 'sha256': hashlib.sha256(parent_bytes).hexdigest(),
            'pages_per_side': old_config['pages_per_side'], 'copied_rows': copied}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["candidates", "history", "views", "all"], default="all")
    parser.add_argument('--config', type=Path, default=CONFIG_PATH)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--reuse-from', type=Path)
    parser.add_argument('--request-log', type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    config_hash = hashlib.sha256(args.config.read_bytes()).hexdigest()
    output_path = args.output
    membership_path = ROOT / "data/manifests/wiki_public_membership.csv"
    membership_hash = hashlib.sha256(membership_path.read_bytes()).hexdigest()
    source_audit = json.loads((ROOT / "evidence/WIKI_MANIFEST_AUDIT.json").read_text())
    if membership_hash != source_audit["csv_sha256"]:
        raise RuntimeError("Public membership CSV checksum differs from the pinned source audit")
    with membership_path.open() as handle:
        membership = {r["page_name"]:r for r in csv.DictReader(handle)}
    client = Client(log_path=args.request_log)
    if output_path.exists():
        bundle = json.loads(output_path.read_text())
        if bundle["config_sha256"] != config_hash:
            raise RuntimeError("Configuration differs from the existing candidate snapshot; preserve old data before changing the design")
    else:
        if args.stage not in ["candidates", "all"]:
            raise RuntimeError("Build candidate snapshot first")
        rows, logs = neighborhoods(client, config, membership)
        if len(rows) != 2*len(config['boundaries'])*config['pages_per_side']:
            raise RuntimeError('Requested fixed neighborhood was not fully acquired')
        if len({r['current_pageid'] for r in rows}) != len(rows):
            raise RuntimeError('Candidate page IDs overlap across boundary cohorts')
        bundle = {"config_sha256": config_hash, "config": config, "created_utc": datetime.now(timezone.utc).isoformat(), "title_universe": "current visible namespace-0 nonredirect pages; not a historical exhaustive universe", "cohorts": logs, "rows": rows}
        if args.reuse_from:
            bundle['parent_snapshot'] = reuse_parent(rows, config, args.reuse_from)
        elif config.get('parent_snapshot_sha256'):
            raise RuntimeError('Expansion requires --reuse-from to verify nesting')
        write_json(output_path,bundle)
    expected_source = {"revision":source_audit["source_revision"], "membership_csv_sha256":membership_hash}
    if "public_corpus_source" in bundle and bundle["public_corpus_source"] != expected_source:
        raise RuntimeError("Candidate snapshot source identity differs from current pinned corpus")
    bundle["public_corpus_source"] = expected_source
    bundle["membership_label_scope"] = "exact current-title presence/absence in released corpus; alias-linked membership remains unresolved"
    for row in bundle["rows"]:
        if "earliest_visible_revision_timestamp" in row:
            row["old_revision_screen"] = classify_history(row, config)
    write_json(output_path,bundle)
    if args.stage in ["history", "all"]:
        for row in bundle["rows"]:
            if "earliest_visible_revision_timestamp" not in row:
                params = {"action":"query", "pageids":str(row["current_pageid"]), "prop":"info|revisions|pageprops", "rvlimit":1, "rvdir":"newer", "rvprop":"timestamp|ids", "ppprop":"disambiguation|wikibase_item", "format":"json", "formatversion":2}
                data,_ = client.get(MW,params)
                pages=data.get("query",{}).get("pages",[])
                page=pages[0] if len(pages)==1 else {}
                revisions=page.get("revisions",[])
                timestamp=revisions[0].get("timestamp") if revisions else None
                row.update(earliest_visible_revision_timestamp=timestamp, earliest_visible_revision_id=revisions[0].get("revid") if revisions else None, current_title_confirmed=page.get("title")==row["current_title"], current_redirect=bool(page.get("redirect",False)), current_missing=bool(page.get("missing",False)), wikidata_item=page.get("pageprops",{}).get("wikibase_item"), is_disambiguation="disambiguation" in page.get("pageprops",{}))
                row["old_revision_screen"] = classify_history(row, config)
                write_json(output_path,bundle)
                print(json.dumps({"history": row['current_title'], "screen":row['old_revision_screen'], "member":row['released_corpus_membership']}),flush=True)
            # Current-title logs cannot establish incoming-move absence. Keep
            # this limited diagnostic to exact members and immediate neighbors;
            # the separate source-anchor crosswalk addresses known old titles.
            move_probe = row["released_corpus_membership"] == "included" or row["rank_from_boundary"] < 3
            if row["old_revision_screen"]=="supported_before_start" and move_probe and "current_title_move_log" not in row:
                params={"action":"query","list":"logevents","letype":"move","letitle":row["current_title"],"leprop":"ids|title|timestamp|details","lelimit":10,"format":"json","formatversion":2}
                data,_=client.get(MW,params)
                row["current_title_move_log"]={"events":data.get("query",{}).get("logevents",[]),"more_available":bool(data.get("continue")),"scope":"current-title filter only; absence does not rule out incoming or suppressed moves"}
                write_json(output_path,bundle)
            elif "current_title_move_log" not in row:
                row["current_title_move_log_status"] = "not_queried_in_bounded_diagnostic"
                write_json(output_path,bundle)
    if args.stage in ["views", "all"]:
        for row in bundle["rows"]:
            if row.get("old_revision_screen")!="supported_before_start":
                row["pageview_status"]="not_requested_without_old_visible_revision"
                write_json(output_path,bundle)
                continue
            if row.get("pageview_status") in ["retrieved","http_404_ambiguous"]:
                continue
            s,e=config["historical_start"].replace("-",""),config["historical_end"].replace("-","")
            url=f"https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/{quote(row['exact_api_title_key'],safe='')}/daily/{s}00/{e}00"
            data,meta=client.get(url,acceptable=(200,404))
            row["pageview_request"]={"url":url,"sha256":meta["sha256"],"http_status":meta["status"]}
            if meta["status"]==404:
                row["pageview_status"]="http_404_ambiguous"
            else:
                errors = response_semantics(data, row)
                if errors:
                    row.update(pageview_status="response_semantics_unresolved",response_errors=errors)
                else:
                    summary,values=describe_dates(data["items"],date.fromisoformat(config["historical_start"]),date.fromisoformat(config["historical_end"]))
                    row.update(pageview_status="retrieved",historical_observation=summary,design_features=features(values,config))
            write_json(output_path,bundle)
            print(json.dumps({"views":row['current_title'],"member":row['released_corpus_membership'],"status":row['pageview_status'],"missing_days":row.get('historical_observation',{}).get('missing_days')}),flush=True)
    print(json.dumps({"stage":args.stage,"candidates":len(bundle['rows']),"old_visible_revision":sum(r.get('old_revision_screen')=='supported_before_start' for r in bundle['rows']),"views_retrieved":sum(r.get('pageview_status')=='retrieved' for r in bundle['rows'])}),flush=True)


if __name__ == "__main__":
    main()
