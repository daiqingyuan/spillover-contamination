"""Paths, pins and readers for the frozen Hubble records used by the reproduction scripts.

The records sit in the project folder of the paper, two levels above this package (software/spillcheck_v01),
or in the folder named by the environment variable SPILLCHECK_HUBBLE_ROOT, with the same relative paths.
Every file is checked against its SHA-256 before it is read, and none is written. The scripts write their checks
to reproduce/out/, or to the folder named by SPILLCHECK_OUT; reproduce/records/ keeps the checks of the run on
the project records.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import os
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))          # the package of this folder, also when it is not installed

ROOT = Path(os.environ.get("SPILLCHECK_HUBBLE_ROOT", HERE.parents[2]))
OUT = Path(os.environ.get("SPILLCHECK_OUT", HERE / "out"))

EVAL = "evidence/hubble_comparison_v01_evaluation"
FILES = {
    "HELDOUT": (f"{EVAL}/analysis/HELDOUT.json", "2255a3d8735b399d03dd4848585f20869c077b0f4aec5110860de41fb3773a88"),
    "CALIBRATION": (f"{EVAL}/analysis/CALIBRATION.json",
                    "eccd63b69973cd02a6e2ce07acc5d4d46d659a7f7d8d7caf392da450a2bfa987"),
    "REPORT": (f"{EVAL}/analysis/REPORT.json", "d8c878232eee820f173ccd14354beab83bdc4b8e4ce5d26eb1a1b0baf7e89f6d"),
    "E5": ("evidence/hubble_comparison_v01_exploratory_e5_v01/E5_RESULT.json",
           "d28c5a1e9f829679290f665b2634ae9e465a4af46b66169dd1f3c2d2d1ca6e57"),
    "ARCHIVE": (f"{EVAL}/batch2_hubble_comparison_evaluate_20261219T075957_685253Z_f196/"
                "hubble_comparison_v01_results.tar.xz.part00",
                "ac734c139d35f253c156ae210c52ee76f7a6cc623fa0732cd4668da17d91b819"),
    "REGISTERED_SCORES": ("evidence/hubble_eval_v02_evaluation/archive/evaluation/analysis/SCORES.csv.gz",
                          "a2eb448d1c996be7b66ace053a28be7950c6e57b63c1a8c0b2eb6593e0b67e8d"),
    "MAPPING_MANIFEST": ("data/hubble_eval_v01/mapping/MAPPING_MANIFEST.json",
                         "d56e07ecc7670996b290694a9c76c706348d0783d6184097c25048ab20e95788"),
}
MAPPING_DIR = "data/hubble_eval_v01/mapping"

# The design of the frozen analysis (scripts/hubble_comparison_common_v01.py of the project).
ROWS = ("popqa_hubble", "mmlu_hubble", "hellaswag_hubble", "piqa_hubble", "winogrande_hubble_infill",
        "winogrande_hubble_mcq")
PRIMARY = {"popqa_hubble": "exact_match", "mmlu_hubble": "acc", "hellaswag_hubble": "acc", "piqa_hubble": "acc",
           "winogrande_hubble_infill": "acc", "winogrande_hubble_mcq": "acc"}
MUTUAL_INFO_ROWS = ("hellaswag_hubble", "piqa_hubble", "winogrande_hubble_infill", "winogrande_hubble_mcq")
FAMILY = {"popqa_hubble": "popqa", "mmlu_hubble": "mmlu", "hellaswag_hubble": "hellaswag", "piqa_hubble": "piqa",
          "winogrande_hubble_infill": "wg_infill_set", "winogrande_hubble_mcq": "wg_mcq_set"}
FAMILY_ORDER = ("popqa", "mmlu", "hellaswag", "piqa", "wg_infill_set", "wg_mcq_set")
LEVELS = (0, 1, 4, 16, 64, 256)
LEVEL_COUNTS = {0: 4000, 1: 1429, 4: 1429, 16: 714, 64: 286, 256: 143}
CONFIGURATIONS = {"1B/100B": ("P", "S"), "1B/500B": ("1b500b_p", "1b500b_s"), "8B/100B": ("8b100b_p", "8b100b_s"),
                  "8B/500B": ("8b500b_p", "8b500b_s"), "1B/100B half depth": ("half_p", "half_s"),
                  "1B/100B double depth": ("double_p", "double_s")}
TIMING = ("ir_0_25", "ir_25_50", "ir_50_75", "ir_75_100", "ir_0_50", "ir_50_100")
CLEAN_REFERENCE = "S"
SEED = 20261219
DRAWS = 10000
ARCHIVED_ROLES = ("1b500b_p", "1b500b_s", "half_p", "half_s", "double_p", "double_s", "k5") + TIMING + (
    "8b100b_p", "8b100b_s", "8b500b_p", "8b500b_s")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def path_of(key) -> Path:
    rel, digest = FILES[key]
    p = ROOT / rel
    if not p.exists():
        raise SystemExit(f"missing record {rel} under {ROOT} (set SPILLCHECK_HUBBLE_ROOT)")
    if sha256_file(p) != digest:
        raise SystemExit(f"{rel} differs from its pinned SHA-256")
    return p


def load_json(key) -> dict:
    return json.loads(path_of(key).read_text(encoding="utf-8"))


def mapping_rows():
    """{task: list of mapping rows in doc_id order}, every file checked against the manifest."""
    manifest = json.loads(path_of("MAPPING_MANIFEST").read_text(encoding="utf-8"))
    rows = {}
    for task in ROWS:
        name = f"MAPPING_{task}.csv"
        p = ROOT / MAPPING_DIR / name
        if sha256_file(p) != manifest["files"][name]:
            raise SystemExit(f"{name} differs from the mapping manifest")
        with open(p, newline="", encoding="utf-8") as fh:
            task_rows = list(csv.DictReader(fh))
        for i, r in enumerate(task_rows):
            if int(r["doc_id"]) != i:
                raise SystemExit(f"{name} is not in doc_id order")
            for k in ("doc_id", "unit", "own_level", "pair_level"):
                r[k] = int(r[k])
        rows[task] = task_rows
    return rows


def parse_scores(data: bytes, roles=None):
    """{(role, task): {metric: list of floats in doc_id order}} from a gzipped scores file of the analysis."""
    text = gzip.decompress(data).decode("utf-8")
    out = {}
    reader = csv.DictReader(io.StringIO(text))
    for r in reader:
        role, task = r["role"], r["task"]
        if (roles is not None and role not in roles) or task not in ROWS:
            continue
        d = out.setdefault((role, task), {"doc_id": []})
        d["doc_id"].append(int(r["doc_id"]))
        for metric in ("exact_match", "acc", "acc_mutual_info"):
            v = r.get(metric, "")
            d.setdefault(metric, []).append(float(v) if v not in ("", None) else None)
    for key, d in out.items():
        if d["doc_id"] != list(range(len(d["doc_id"]))):
            raise SystemExit(f"scores of {key} are not in doc_id order")
    return out


def all_scores():
    """Item scores of the 19 models: P and S from the registered evaluation, the others from the archive."""
    scores = parse_scores(path_of("REGISTERED_SCORES").read_bytes(), roles=("P", "S"))
    with tarfile.open(path_of("ARCHIVE"), "r:xz") as tar:
        for role in ARCHIVED_ROLES:
            member = f"evaluation/analysis/SCORES_{role}.csv.gz"
            data = tar.extractfile(member).read()
            sources = json.loads(tar.extractfile(member + ".sources.json").read())
            if hashlib.sha256(data).hexdigest() != sources["scores_sha256"]:
                raise SystemExit(f"{member} differs from its export record")
            scores.update(parse_scores(data, roles=(role,)))
    return scores


def write_json(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    p.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return p
