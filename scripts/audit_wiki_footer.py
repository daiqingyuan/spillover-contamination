"""Inspect pinned Wiki Parquet footer statistics without reading data columns.

HTTP 206 and exact Content-Range/body length are required. Only the final eight
bytes and serialized footer metadata are downloaded; target arrays are not read.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
MAX_FOOTER_BYTES = 16 * 1024 * 1024


def json_value(value):
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, bytes):
        return {"hex": value.hex()}
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def fetch_range(url: str, byte_range: str, expected_bytes: int):
    request = Request(url, headers={
        "Range": byte_range,
        "Accept-Encoding": "identity",
        "User-Agent": "PretrainingExposureAudit/0.1 (public parquet footer audit)",
    })
    with urlopen(request, timeout=40) as response:
        if response.status != 206:
            raise RuntimeError(f"Refusing non-range response: HTTP {response.status}")
        content_range = response.headers.get("Content-Range", "")
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
        if not match:
            raise RuntimeError(f"Unexpected Content-Range: {content_range!r}")
        start, end, total = map(int, match.groups())
        if end - start + 1 != expected_bytes:
            raise RuntimeError(f"Unexpected range size: {content_range}")
        if byte_range == "bytes=-8":
            if start != total - 8 or end != total - 1:
                raise RuntimeError("Suffix response does not cover the file trailer")
        elif byte_range != f"bytes={start}-{end}":
            raise RuntimeError(f"Response differs from requested range: {content_range}")
        data = response.read(expected_bytes + 1)
        if len(data) != expected_bytes:
            raise RuntimeError(f"Unexpected response length: {len(data)}")
        return data, {"requested_range": byte_range, "content_range": content_range,
                      "status": response.status, "body_bytes": len(data), "file_bytes": total}


def inspect_footer(url: str):
    # Distinct query strings avoid intermediary caches reusing a different range.
    trailer, trailer_request = fetch_range(url + "?footer_audit=trailer", "bytes=-8", 8)
    if trailer[4:] != b"PAR1":
        raise RuntimeError("File has no unencrypted Parquet trailer")
    footer_length = struct.unpack("<I", trailer[:4])[0]
    if not 0 < footer_length <= MAX_FOOTER_BYTES:
        raise RuntimeError(f"Refusing unreasonable footer length: {footer_length}")
    total = trailer_request["file_bytes"]
    start = total - footer_length - 8
    if start < 4:
        raise RuntimeError("Footer starts before Parquet data region")
    footer, footer_request = fetch_range(
        url + "?footer_audit=metadata", f"bytes={start}-{total - 1}", footer_length + 8)
    if footer[-8:] != trailer or footer_request["file_bytes"] != total:
        raise RuntimeError("Parquet changed between range requests")
    # read_metadata does not follow column offsets. Data pages are absent here.
    metadata = pq.read_metadata(pa.BufferReader(b"PAR1" + footer))
    groups = []
    for index in range(metadata.num_row_groups):
        group = metadata.row_group(index)
        columns = []
        for k in range(group.num_columns):
            column = group.column(k)
            if not column.path_in_schema.startswith(("target", "timestamp")):
                continue
            stat = column.statistics
            columns.append({
                "path": column.path_in_schema,
                "physical_type": column.physical_type,
                "column_num_values": column.num_values,
                "column_values_per_row": column.num_values / group.num_rows,
                "statistics_present": stat is not None,
                "has_min_max": bool(stat and stat.has_min_max),
                "min": json_value(stat.min) if stat and stat.has_min_max else None,
                "max": json_value(stat.max) if stat and stat.has_min_max else None,
                "null_count": stat.null_count if stat and stat.has_null_count else None,
                "statistics_nonnull_num_values": stat.num_values if stat else None,
            })
        groups.append({"index": index, "rows": group.num_rows, "columns": columns})
    return {
        "url": url, "rows": metadata.num_rows, "row_group_count": metadata.num_row_groups,
        "schema": str(metadata.schema), "created_by": metadata.created_by,
        "file_bytes": total, "serialized_footer_bytes": footer_length,
        "footer_sha256": hashlib.sha256(footer).hexdigest(),
        "requests": [trailer_request, footer_request], "row_groups": groups,
    }


def summarize(files):
    groups = [group for file in files for group in file["row_groups"]]
    targets = [column for group in groups for column in group["columns"]
               if column["path"].startswith("target")]
    timestamps = [column for group in groups for column in group["columns"]
                  if column["path"].startswith("timestamp")]

    def column_summary(columns):
        extrema = [c for c in columns if c["has_min_max"]]
        return {
            "column_chunks": len(columns),
            "all_chunks_have_min_max": bool(columns) and len(extrema) == len(columns),
            "all_chunks_null_count_zero": bool(columns) and all(c["null_count"] == 0 for c in columns),
            "total_column_num_values": sum(c["column_num_values"] for c in columns),
            "values_per_row_distinct": sorted(set(c["column_values_per_row"] for c in columns)),
            "minimum_of_chunk_minima": min(c["min"] for c in extrema) if extrema else None,
            "maximum_of_chunk_maxima": max(c["max"] for c in extrema) if extrema else None,
        }

    target_summary = column_summary(targets)
    target_summary["all_recorded_minima_strictly_positive"] = bool(targets) and all(
        c["has_min_max"] and isinstance(c["min"], (float, int)) and c["min"] > 0
        for c in targets)
    return {
        "files": len(files), "rows": sum(f["rows"] for f in files),
        "row_groups": len(groups), "rows_per_group_distinct": sorted(set(g["rows"] for g in groups)),
        "http_response_body_bytes": sum(r["body_bytes"] for f in files for r in f["requests"]),
        "target": target_summary, "timestamp": column_summary(timestamps),
        "proves_every_row_has_2741_positive_daily_observations": False,
        "supports_complete_positive_observation_hypothesis": (
            len(targets) == len(groups) == len(timestamps)
            and target_summary["all_recorded_minima_strictly_positive"]
            and target_summary["all_chunks_null_count_zero"]
            and target_summary["values_per_row_distinct"] == [2741.0]
            and all(c["null_count"] == 0 and c["column_values_per_row"] == 2741.0 for c in timestamps)
        ),
    }


def main():
    manifest = json.loads((ROOT / "evidence/SOURCE_MANIFEST.json").read_text())
    source = next(r for r in manifest["repositories"] if r["repo"] == "autogluon/chronos_datasets")
    files = []
    for name in sorted(source["wiki_parquet_files"]):
        print(json.dumps({"opening_footer_only": name}), flush=True)
        url = f"https://huggingface.co/datasets/{source['repo']}/resolve/{source['revision']}/{name}"
        result = inspect_footer(url)
        result["file"] = name
        files.append(result)
        print(json.dumps({"file": name, "rows": result["rows"], "groups": result["row_group_count"],
                          "footer_bytes": result["serialized_footer_bytes"]}), flush=True)
    report = {
        "audit_utc": datetime.now(timezone.utc).isoformat(),
        "source_revision": source["revision"], "pyarrow_version": pa.__version__,
        "method": "HTTP Range trailer/footer only; parse metadata with data pages absent",
        "summary": summarize(files), "files": files,
        "limitations": [
            "Footer statistics are producer metadata, not an independent scan of individual observations.",
            "Float min/max and null_count=0 do not rule out NaN; no per-value finite check was performed.",
            "A row-group average of 2741 repeated values per row does not prove every list has length 2741.",
            "Timestamp extrema and counts do not prove daily continuity, uniqueness, or per-row target alignment.",
            "Positive recorded minima support positivity of summarized non-NaN values, not proof of all finite values.",
            "These selected rows do not reveal original candidate eligibility, ranking threshold, or tie-breaking.",
            "Public dataset membership does not prove actual checkpoint exposure.",
        ],
    }
    path = ROOT / "evidence/WIKI_FOOTER_AUDIT.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps(report["summary"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
