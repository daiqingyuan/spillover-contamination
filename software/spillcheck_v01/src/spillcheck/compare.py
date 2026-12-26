"""Comparing two models after deletion: Algorithm 1 of the paper."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

from .rules import TIE, Knowledge, choose_margin, declaration, retained_established, ties, tolerance
from .stats import ALPHA, percentile_interval, resample_means


@dataclass
class Report:
    """Everything that SpillCheck reports about a comparison after deletion (CHECKLIST.md, items 5 to 8)."""
    task: Optional[str]
    model_a: str
    model_b: str
    items_scored_by_both: int
    deleted_as_exposed: int
    deleted_as_relatives: int
    retained: int
    resampling_unit: str
    resampled_units: int
    draws: int
    seed: Optional[int]
    alpha: float
    gap: float
    interval: tuple
    tolerance: float
    exposure_records: dict
    retained_unexposed: bool
    evidence: str
    clean_models: list
    margin: Optional[float]
    margin_kind: str
    margin_source: str
    decision: Optional[str]
    reason: str
    calibration: Optional[str] = None
    calibration_description: str = ""
    higher_is_better: bool = True
    notes: list = field(default_factory=list)

    @property
    def tier2_applies(self) -> bool:
        return self.margin is not None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["interval"] = list(self.interval)
        d["tier2_applies"] = self.tier2_applies
        return d

    def to_text(self) -> str:
        lo, hi = self.interval
        pct = round(100 * (1 - self.alpha))
        lines = [
            "SpillCheck report",
            f"  task: {self.task or '(not given)'}    a = {self.model_a}    b = {self.model_b}    "
            f"({'higher' if self.higher_is_better else 'lower'} scores are better)",
            f"  items scored by both: {self.items_scored_by_both}; deleted as exposed: {self.deleted_as_exposed}; "
            f"deleted as relatives: {self.deleted_as_relatives}; retained: {self.retained}",
            f"  resampling: {self.resampled_units} {self.resampling_unit}s, {self.draws} draws, seed {self.seed}, "
            f"shared by both models",
            f"  Tier 1  gap after deletion (a - b): {self.gap:.6g}    {pct}% interval [{lo:.6g}, {hi:.6g}]    "
            f"tolerance B_crit: {self.tolerance:.6g}",
        ]
        if self.tier2_applies:
            src = f" ({self.calibration}: {self.calibration_description})" if self.calibration else ""
            lines.append(f"  Tier 2  margin {self.margin_kind} = {self.margin:.6g}{src}")
            lines.append(f"          decision: {self.decision}")
        else:
            lines.append("  Tier 2  not applied")
        lines.append(f"          reason: {self.reason}")
        lines.append(f"  retained items unexposed to both models: {'yes' if self.retained_unexposed else 'not established'}"
                     + (f" ({self.evidence})" if self.evidence else ""))
        if self.clean_models:
            lines.append(f"  recorded as clean: {', '.join(self.clean_models)}")
        for note in self.notes:
            lines.append(f"  note: {note}")
        return "\n".join(lines)


def _natural_key(item):
    """Sort key for item ids that orders the numbers inside them numerically (q2 before q10)."""
    return tuple((0, int(t), t) if t.isdigit() else (1, 0, t) for t in re.findall(r"\d+|\D+", str(item)))


def _neighbours(pairs):
    out = {}
    for a, b in pairs or ():
        out.setdefault(a, set()).add(b)
        out.setdefault(b, set()).add(a)
    return out


def compare(scores: dict, model_a: str, model_b: str, *, task=None, exposure=None, relatives=None, units=None,
            knowledge: Optional[Knowledge] = None, calibration=None, draws: int = 10000, seed: Optional[int] = 0,
            alpha: float = ALPHA, higher_is_better: bool = True) -> Report:
    """Compare model_a with model_b on the items that both were scored on, after deletion.

    scores: {model: {item: score}}, scores on the scale of the calibration (accuracy points for the
        built-in Hubble tables). exposure: {model: set of exposed items}; a model without an entry has no
        record. relatives: pairs (item, relative); the relatives of exposed items are deleted as well.
        units: {item: unit} for resampling whole units. knowledge: what is known about the training data
        (see Knowledge); Tier 2 runs only when the retained items are established as unexposed to both
        models, or both models are recorded as clean. calibration: a Calibration, used with `task`.
        higher_is_better: False for error scores, where the model with the lower score leads.

    Relatives are deleted one step from exposed items: a relative of a relative stays unless it is
    listed as a relative of an exposed item. Items are taken in the order of their ids (numbers inside
    an id in numeric order), so the result depends neither on the order of rows nor on which model is a.
    """
    if model_a == model_b:
        raise ValueError("compare two different models")
    for m in (model_a, model_b):
        if m not in scores:
            raise ValueError(f"no scores for model {m}")
    knowledge = knowledge or Knowledge()
    sa, sb = scores[model_a], scores[model_b]
    both = sorted((i for i in sa if i in sb), key=_natural_key)
    exposure = exposure or {}
    for m in sorted(knowledge.clean & {model_a, model_b}):
        n_listed = len(set(exposure.get(m, ())))
        if n_listed:
            raise ValueError(f"model {m} is recorded as clean, but its exposure record lists {n_listed} "
                             f"item{'' if n_listed == 1 else 's'}")
    records = {m: (m in exposure) for m in (model_a, model_b)}
    exposed = set()
    for m in (model_a, model_b):
        exposed |= set(exposure.get(m, ()))
    neighbours = _neighbours(relatives)
    related = set()
    for e in exposed:
        related |= neighbours.get(e, set())
    related -= exposed
    retained = [i for i in both if i not in exposed and i not in related]
    if not retained:
        raise ValueError("no retained items are scored by both models")
    values = np.array([[sa[i], sb[i]] for i in retained], dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("scores must be finite numbers")
    unit_labels = None
    if units is not None:
        missing = [i for i in retained if i not in units]
        if missing:
            raise ValueError(f"{len(missing)} retained items have no unit, for example {missing[0]}")
        unit_labels = [units[i] for i in retained]
    means = resample_means(values, units=unit_labels, draws=draws, seed=seed)
    gap_draws = means[:, 0] - means[:, 1]
    gap = float(values[:, 0].mean() - values[:, 1].mean())
    lo, hi = percentile_interval(gap_draws, alpha)
    bcrit = tolerance(lo, hi)
    notes = []
    if hi - lo <= TIE:
        notes.append("the interval has zero width, up to rounding: every resampled set gives the same gap, as when "
                     "the scores of the two models differ by one constant on every item")
    task_margins = calibration.get(task) if (calibration is not None and task is not None) else None
    choice = choose_margin(knowledge, model_a, model_b, task_margins, calibration.name if calibration else "",
                           table_given=calibration is not None and task is not None)
    decision = None
    if choice.margin is not None:
        d = declaration(lo, hi, choice.margin)
        leader = {1: model_a, -1: model_b} if higher_is_better else {1: model_b, -1: model_a}
        decision = f"{leader[d]} ahead" if d else f"unresolved at margin {choice.margin:.6g}"
        if d == 0 and ties(bcrit, choice.margin):
            notes.append("the tolerance equals the margin; a tie stays unresolved")
    n_units = len(set(unit_labels)) if unit_labels is not None else len(retained)
    return Report(
        task=task, model_a=model_a, model_b=model_b, items_scored_by_both=len(both),
        deleted_as_exposed=len([i for i in both if i in exposed]),
        deleted_as_relatives=len([i for i in both if i in related]), retained=len(retained),
        resampling_unit="unit" if unit_labels is not None else "item", resampled_units=n_units, draws=draws,
        seed=seed, alpha=alpha, gap=gap, interval=(lo, hi), tolerance=bcrit, exposure_records=records,
        retained_unexposed=retained_established(knowledge, model_a, model_b),
        evidence=knowledge.evidence or ("both models recorded as trained without exposure"
                                        if retained_established(knowledge, model_a, model_b) else ""),
        clean_models=sorted(knowledge.clean & {model_a, model_b}), margin=choice.margin, margin_kind=choice.kind,
        margin_source=choice.source, decision=decision, reason=choice.reason,
        calibration=calibration.name if calibration is not None else None,
        calibration_description=calibration.description if calibration is not None else "",
        higher_is_better=higher_is_better, notes=notes)
