"""Read only ID/title columns over HTTP ranges from a pinned public snapshot.

Public corpus inclusion is not a claim of actual checkpoint/window exposure.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import fsspec
import aiohttp
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    manifest = json.loads((ROOT / "evidence/SOURCE_MANIFEST.json").read_text())
    source = next(r for r in manifest["repositories"] if r["repo"] == "autogluon/chronos_datasets")
    rows, files = [], []
    for name in sorted(source["wiki_parquet_files"]):
        url = f"https://huggingface.co/datasets/{source['repo']}/resolve/{source['revision']}/{name}"
        print(json.dumps({"opening": name}), flush=True)
        with fsspec.open(url, "rb", block_size=262144, cache_type="blockcache", client_kwargs={"timeout": aiohttp.ClientTimeout(total=40)}) as handle:
            parquet = pq.ParquetFile(handle)
            table = parquet.read(columns=["id", "page_name"])
            local_rows = table.to_pylist()
            for n, row in enumerate(local_rows):
                rows.append({"snapshot_row": len(rows), "source_file": name, "row_in_file": n, **row})
            groups = []
            for n in range(parquet.metadata.num_row_groups):
                group = parquet.metadata.row_group(n)
                stats = []
                for k in range(group.num_columns):
                    col = group.column(k)
                    if col.path_in_schema.startswith("timestamp"):
                        s = col.statistics
                        stats.append({"column": col.path_in_schema, "num_values": col.num_values, "min": str(s.min) if s and s.has_min_max else None, "max": str(s.max) if s and s.has_min_max else None})
                groups.append({"index": n, "rows": group.num_rows, "timestamp_statistics": stats})
            files.append({"file": name, "url": url, "rows": len(local_rows), "schema": str(parquet.schema_arrow), "row_groups": groups})
            print(json.dumps({"file": name, "rows": len(local_rows), "first": local_rows[0], "last": local_rows[-1]}, ensure_ascii=False), flush=True)
    directory = ROOT / "data" / "manifests"
    directory.mkdir(parents=True, exist_ok=True)
    csv_path = directory / "wiki_public_membership.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["snapshot_row", "source_file", "row_in_file", "id", "page_name"])
        writer.writeheader()
        writer.writerows(rows)
    names = [row["page_name"] for row in rows]
    report = {
        "source_revision": source["revision"], "membership_meaning": "included in the pinned public wiki_daily_100k snapshot; actual checkpoint exposure unresolved",
        "row_count": len(rows), "unique_titles": len(set(names)), "unique_ids": len({r['id'] for r in rows}),
        "titles_lexicographically_sorted_python_unicode": names == sorted(names),
        "recorded_boundary_rows": [rows[i] for i in [0, 51113, 51114, 51115, 51116, 99999] if i < len(rows)],
        "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "files": files,
        "limitations": ["Title order and endpoints do not prove consecutive coverage of the eligible Wikipedia page universe.", "No target values or model predictions were read by this script.", "Chronos describes selection by nonmissing count; title order alone does not establish random assignment."],
    }
    (ROOT / "evidence/WIKI_MANIFEST_AUDIT.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ["files", "recorded_boundary_rows"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
