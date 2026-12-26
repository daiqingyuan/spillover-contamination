"""Calibrated spillover ranges and the margins derived from them.

For a task r, the range is R(r) = [min(0, min_c s_c), max(0, max_c s_c)] over the spillovers s_c of
calibration configurations c, each measured against its clean twin, so that zero, the spillover of a
model trained without exposure, belongs to it. B_unknown = r+ - r- bounds the spillover difference of
two exposed models whose spillovers lie in the range; B_t = max(-r-, r+) bounds the spillover of one
model when the other is known to be clean. Always B_t <= B_unknown <= 2 B_t.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

from .io import _rows
from .rules import finite as _finite

SCHEMA = "spillcheck-calibration-1"
BUILTIN = {"hubble-v1": "hubble_v1.json", "hubble-v1-env-passed": "hubble_v1_env_passed.json"}


@dataclass(frozen=True)
class TaskMargins:
    task: str
    lower: float
    upper: float
    spillovers: dict = field(default_factory=dict)

    @property
    def B_unknown(self) -> float:
        return self.upper - self.lower

    @property
    def B_t(self) -> float:
        return max(-self.lower, self.upper)


def margins_from_spillovers(task: str, spillovers: dict) -> TaskMargins:
    """The range and margins of a task from the spillovers {configuration: value} of the calibration set."""
    if not isinstance(spillovers, Mapping):
        raise ValueError(f"the calibration spillovers of task {task} must map configurations to numbers")
    values = [_finite(v, f"calibration spillover {c} of task {task}") for c, v in spillovers.items()]
    if not values:
        raise ValueError(f"no calibration spillovers for task {task}")
    return TaskMargins(task, min([0.0] + values), max([0.0] + values), dict(spillovers))


@dataclass(frozen=True)
class Calibration:
    name: str
    description: str
    unit: str
    tasks: dict
    aliases: dict = field(default_factory=dict)
    source: dict = field(default_factory=dict)

    def get(self, task):
        """Margins of a task by its name or alias; None when the task has no calibrated range."""
        if task is None:
            return None
        return self.tasks.get(self.aliases.get(task, task))

    def to_dict(self) -> dict:
        return {"schema": SCHEMA, "name": self.name, "description": self.description, "unit": self.unit,
                "source": self.source, "aliases": self.aliases,
                "tasks": {t: {"spillovers": m.spillovers, "lower": m.lower, "upper": m.upper, "B_t": m.B_t,
                              "B_unknown": m.B_unknown} for t, m in self.tasks.items()}}


def _from_dict(d: dict) -> Calibration:
    if not isinstance(d, Mapping) or d.get("schema") != SCHEMA:
        raise ValueError(f"not a calibration table of schema {SCHEMA}")
    if not isinstance(d.get("name"), str) or not d["name"]:
        raise ValueError("calibration table: missing name")
    if not isinstance(d.get("tasks"), Mapping):
        raise ValueError("calibration table: tasks must map each task to its spillovers")
    aliases, source = d.get("aliases") or {}, d.get("source") or {}
    if not isinstance(aliases, Mapping) or not all(isinstance(v, str) for v in aliases.values()):
        raise ValueError("calibration table: aliases must map names to task names")
    if not isinstance(source, Mapping):
        raise ValueError("calibration table: source must be an object")
    tasks = {}
    for task, t in d["tasks"].items():
        if not isinstance(t, Mapping) or "spillovers" not in t:
            raise ValueError(f"calibration table: task {task} has no spillovers")
        m = margins_from_spillovers(task, t["spillovers"])
        for key, value in (("lower", m.lower), ("upper", m.upper), ("B_t", m.B_t), ("B_unknown", m.B_unknown)):
            if key in t and abs(_finite(t[key], f"calibration table: {key} of {task}") - value) > 1e-12:
                raise ValueError(f"calibration table: {key} of {task} differs from its spillovers")
        tasks[task] = m
    return Calibration(d["name"], str(d.get("description") or ""), str(d.get("unit") or ""), tasks, dict(aliases),
                       dict(source))


def load_calibration(name_or_path) -> Calibration:
    """A built-in table by name (hubble-v1, hubble-v1-env-passed) or a JSON table of the same schema by path."""
    if str(name_or_path) in BUILTIN:
        text = resources.files("spillcheck").joinpath("data", BUILTIN[str(name_or_path)]).read_text(encoding="utf-8")
    else:
        text = Path(name_or_path).read_text(encoding="utf-8")
    return _from_dict(json.loads(text))


def calibration_from_csv(path, name: str = "", description: str = "", unit: str = "") -> Calibration:
    """A table from a CSV file with columns task, configuration, spillover (one row per configuration)."""
    rows = {}
    for line, r in _rows(path, ("task", "configuration", "spillover")):
        task, config = r["task"].strip(), r["configuration"].strip()
        if not task or not config:
            raise ValueError(f"{path}, line {line}: missing task or configuration")
        if config in rows.setdefault(task, {}):
            raise ValueError(f"{path}, line {line}: configuration {config} appears twice for task {task}")
        try:
            rows[task][config] = float(r["spillover"])
        except ValueError:
            raise ValueError(f"{path}, line {line}: spillover {r['spillover']!r} is not a number") from None
    if not rows:
        raise ValueError(f"{path}: no spillovers")
    tasks = {t: margins_from_spillovers(t, s) for t, s in rows.items()}
    return Calibration(name or Path(path).stem, description, unit, tasks)
