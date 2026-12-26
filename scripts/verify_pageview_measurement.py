"""Small, result-blind corpus/API measurement check with cached public responses.

Aborts on throttling instead of circumventing rate limits. No model inference.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/measurement"
UA = "PretrainingExposureAudit/0.1 (local academic data consistency check; sequential low-volume requests) Python-requests"


class PublicClient:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers["User-Agent"] = UA
        self.last_request = 0.0
        self.log = []

    def get(self, url, params=None, minimum_delay=5.0):
        request = requests.Request("GET", url, params=params).prepare()
        key = hashlib.sha256(request.url.encode()).hexdigest()
        path = RAW / f"{key}.json"
        meta_path = RAW / f"{key}.meta.json"
        if path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text())
            if meta["status"] == 200:
                self.log.append({**meta, "cache_hit": True})
                return json.loads(path.read_text()), meta
        for attempt in range(3):
            time.sleep(max(0, minimum_delay - (time.monotonic() - self.last_request)))
            response = self.session.get(request.url, timeout=40)
            self.last_request = time.monotonic()
            meta = {"url": request.url, "status": response.status_code, "revision": response.headers.get("X-Revision"), "sha256": hashlib.sha256(response.content).hexdigest(), "bytes": len(response.content), "retrieved_utc": datetime.now(timezone.utc).isoformat(), "attempt": attempt + 1}
            self.log.append(meta)
            (ROOT / "evidence/PAGEVIEW_REQUEST_LOG.json").write_text(json.dumps(self.log, indent=2) + "\n")
            if response.status_code != 429 or attempt == 2:
                break
            retry_after = response.headers.get("Retry-After", "60")
            if not retry_after.isdigit() or int(retry_after) > 60:
                break
            wait_seconds = max(5, int(retry_after))
            print(json.dumps({"status": "rate_limited", "respecting_retry_after_seconds": wait_seconds, "retry_number": attempt + 1}), flush=True)
            time.sleep(wait_seconds)
        RAW.mkdir(parents=True, exist_ok=True)
        if response.status_code == 200:
            path.write_bytes(response.content)
            meta_path.write_text(json.dumps(meta, indent=2) + "\n")
        else:
            (ROOT / "evidence/PAGEVIEW_REQUEST_FAILURE.json").write_text(json.dumps({**meta, "retry_after": response.headers.get("Retry-After")}, indent=2) + "\n")
            raise RuntimeError(f"Public endpoint returned HTTP {response.status_code}; acquisition stopped without bypassing throttling")
        return response.json(), meta


def compare(client, row, access, agent, start, end):
    url = f"https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/{access}/{agent}/{quote(row['page_name'], safe='')}/daily/{start}00/{end}00"
    response, _ = client.get(url)
    values = {t[:10].replace("-", ""): y for t, y in zip(row["timestamp"], row["target"])}
    items = response.get("items", [])
    differences = []
    matched_dates = set()
    for item in items:
        day = item["timestamp"][:8]
        y = values.get(day)
        if y is not None and math.isfinite(y):
            differences.append(float(item["views"]) - float(y))
            matched_dates.add(day)
    expected = (datetime.strptime(end, "%Y%m%d") - datetime.strptime(start, "%Y%m%d")).days + 1
    return {"id": row["id"], "page_name": row["page_name"], "access": access, "agent": agent, "start": start, "end": end, "expected_days": expected, "api_days": len(items), "compared_days": len(differences), "unique_compared_days": len(matched_dates), "exact_days": sum(x == 0 for x in differences), "max_absolute_difference": max(map(abs, differences), default=None), "mean_absolute_difference": sum(map(abs, differences)) / len(differences) if differences else None, "complete_exact_match": len(matched_dates) == expected and len(differences) == expected and all(x == 0 for x in differences)}


def main():
    (ROOT / "data/manifests").mkdir(parents=True, exist_ok=True)
    source = json.loads((ROOT / "evidence/SOURCE_MANIFEST.json").read_text())["repositories"][0]
    client = PublicClient()
    # Fixed before any model run; covers file interiors and both sides of the stored title gap.
    requests_plan = [(0, 4), (19998, 4), (39998, 4), (51112, 6), (79998, 4), (99996, 4)]
    rows = []
    for offset, length in requests_plan:
        payload, meta = client.get("https://datasets-server.huggingface.co/rows", {"dataset": source["repo"], "config": "wiki_daily_100k", "split": "train", "offset": offset, "length": length})
        if meta["revision"] != source["revision"]:
            raise RuntimeError("Dataset viewer revision differs from pinned snapshot; stop rather than mix revisions")
        rows.extend(x["row"] for x in payload["rows"])
    integrity = []
    for row in rows:
        dates = [datetime.fromisoformat(t) for t in row["timestamp"]]
        integrity.append({"id": row["id"], "page_name": row["page_name"], "n_timestamps": len(dates), "n_targets": len(row["target"]), "start": str(dates[0]), "end": str(dates[-1]), "regular_daily": all(b-a == timedelta(days=1) for a,b in zip(dates,dates[1:])), "missing_or_nonfinite": sum(y is None or not math.isfinite(y) for y in row["target"])})
    (ROOT / "data/manifests/measurement_sample.json").write_text(json.dumps({"selection": "fixed row offsets, prior to any model output; diagnostic sample, not random population sample", "revision": source["revision"], "offset_length_plan": requests_plan, "rows": integrity}, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"sample_pages": len(rows), "all_daily": all(x['regular_daily'] for x in integrity), "total_nonfinite": sum(x['missing_or_nonfinite'] for x in integrity)}), flush=True)
    probes = [next(r for r in rows if r["id"] == x) for x in ["T051114", "T051115"]]
    probe_results = []
    for access, agent in [("all-access", "user"), ("all-access", "all-agents"), ("desktop", "user")]:
        for row in probes:
            result = compare(client, row, access, agent, "20150701", "20150731")
            probe_results.append(result)
            print(json.dumps({"probe": result}, ensure_ascii=False), flush=True)
    candidates = []
    for access, agent in [("all-access", "user"), ("all-access", "all-agents"), ("desktop", "user")]:
        group = [x for x in probe_results if (x['access'],x['agent']) == (access,agent)]
        if len(group) == len(probes) and all(x["complete_exact_match"] for x in group):
            candidates.append((access,agent))
    report = {"source_revision": source["revision"], "diagnostic_pages": len(rows), "sample_integrity": integrity, "probe_results": probe_results, "exact_probe_candidates": candidates, "validation": [], "status": "in_progress" if len(candidates) == 1 else "measurement_unresolved"}
    out = ROOT / "evidence/PAGEVIEW_MEASUREMENT_AUDIT.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    if len(candidates) == 1:
        access, agent = candidates[0]
        for row in rows:
            for start,end in [("20150701","20150731"),("20200101","20200131"),("20221201","20221231")]:
                result = compare(client, row, access, agent, start, end)
                report["validation"].append(result)
            out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
            print(json.dumps({"validated_page": row['page_name'], "exact_blocks": sum(x['complete_exact_match'] for x in report['validation'][-3:])}, ensure_ascii=False), flush=True)
        report["status"] = "exact_match_on_diagnostic_sample" if all(x['complete_exact_match'] for x in report['validation']) else "validation_discrepancies"
    report["requests"] = client.log
    report["limitations"] = ["This is a preselected diagnostic sample, not proof of equality for all pages/dates.", "API equality does not establish actual model training exposure.", "No model predictions have been generated."]
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"status": report['status'], "validation_blocks": len(report['validation']), "exact_blocks": sum(x['complete_exact_match'] for x in report['validation'])}), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        out = ROOT / "evidence/PAGEVIEW_MEASUREMENT_AUDIT.json"
        if out.exists():
            partial = json.loads(out.read_text())
            partial.update(status="acquisition_interrupted", interruption_type=type(exc).__name__, interruption_message=str(exc))
            out.write_text(json.dumps(partial, indent=2, ensure_ascii=False) + "\n")
        raise
