"""Write the built-in Hubble calibration tables of the package from the frozen calibration record.

    python -I reproduce/build_hubble_tables.py            # writes src/spillcheck/data/hubble_v1*.json

The spillover of each calibration configuration on each task is copied from CALIBRATION.json; the
range and the margins are recomputed from these spillovers and must equal the frozen ones exactly.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from spillcheck.calibration import SCHEMA, margins_from_spillovers  # noqa: E402

ALIASES = {"popqa": "popqa_hubble", "mmlu": "mmlu_hubble", "hellaswag": "hellaswag_hubble", "piqa": "piqa_hubble",
           "winogrande_infill": "winogrande_hubble_infill", "winogrande_mcq": "winogrande_hubble_mcq"}
CONFIGS = "1B/100B, 1B/500B, 8B/100B, 8B/500B, 1B/100B half depth and 1B/100B double depth"


def table(name, description, margins, cal_sha):
    tasks = {}
    for task in C.ROWS:
        frozen = margins[task]
        m = margins_from_spillovers(task, frozen["spillovers"])
        assert [m.lower, m.upper] == frozen["range"], (task, m.lower, m.upper, frozen["range"])
        assert m.B_unknown == frozen["unknown"] and m.B_t == frozen["task_margin"], task
        tasks[task] = {"spillovers": frozen["spillovers"], "lower": m.lower, "upper": m.upper, "B_t": m.B_t,
                       "B_unknown": m.B_unknown}
    return {"schema": SCHEMA, "name": name, "description": description, "unit": "accuracy points",
            "source": {"record": C.FILES["CALIBRATION"][0], "sha256": cal_sha, "registration": "osf.io/y5pwk",
                       "metric": {t: C.PRIMARY[t] for t in C.ROWS},
                       "items": "the 4,000 never-inserted items of each task (minimal pairs for WinoGrande)"},
            "aliases": ALIASES, "tasks": tasks}


def main():
    cal = C.load_json("CALIBRATION")
    cal_sha = C.FILES["CALIBRATION"][1]
    out_dir = C.SRC / "spillcheck" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    main_table = table("hubble-v1", "spillover on never-inserted items of the six Hubble configurations "
                       f"{CONFIGS}, each against its clean twin", cal["primary"]["margins"], cal_sha)
    excluded = cal["without_models_not_passed"]["excluded"]
    assert excluded == ["8b100b_s"], excluded
    env_table = table("hubble-v1-env-passed", "as hubble-v1, without 8B/100B, whose clean twin fell short of the "
                      "environment check", cal["without_models_not_passed"]["primary"]["margins"], cal_sha)
    written = {}
    for name, t in (("hubble_v1.json", main_table), ("hubble_v1_env_passed.json", env_table)):
        p = out_dir / name
        p.write_text(json.dumps(t, indent=1) + "\n", encoding="utf-8")
        written[name] = C.sha256_file(p)
    print(json.dumps(written, indent=1))


if __name__ == "__main__":
    main()
