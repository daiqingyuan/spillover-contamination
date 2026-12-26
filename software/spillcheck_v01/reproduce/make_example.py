"""Write the worked example of the package: PopQA item scores of four Hubble models and their exposure records.

    python -I reproduce/make_example.py      # writes examples/popqa/scores.csv and exposure.csv

The four models are H1 and H2 (insertions in the first or second half of pretraining), the half-depth
model and the 8B/500B model, all pretrained with the same inserted PopQA items. Scores are exact match
in accuracy points (0 or 100) on the 8,001 items; the exposure file lists, for each model, the 4,001
items that were inserted into its corpus at least once.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

MODELS = {"H1": "ir_0_50", "H2": "ir_50_100", "half_depth": "half_p", "8B_500B": "8b500b_p"}
TASK = "popqa_hubble"


def main():
    scores = C.all_scores()
    rows = C.mapping_rows()[TASK]
    out = C.HERE.parent / "examples" / "popqa"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "scores.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(("model", "item", "score"))
        for name, role in MODELS.items():
            values = scores[(role, TASK)]["exact_match"]
            for r in rows:
                w.writerow((name, f"popqa-{r['doc_id']}", f"{100.0 * values[r['doc_id']]:g}"))
    inserted = [r["doc_id"] for r in rows if r["own_level"] > 0]
    with open(out / "exposure.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(("model", "item"))
        for name in MODELS:
            for d in inserted:
                w.writerow((name, f"popqa-{d}"))
    print({p.name: C.sha256_file(p) for p in (out / "scores.csv", out / "exposure.csv")}, len(inserted), "inserted items")


if __name__ == "__main__":
    main()
