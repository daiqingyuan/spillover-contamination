"""Tolerance, margins and declarations.

For a gap after deletion with interval [l, u], the spillover tolerance is B_crit = max(0, l, -u), the
distance of the interval from zero. A spillover difference of that size in favour of the leading
model would shift the interval to touch zero and erase the evidence for the lead. A rule with margin
B >= 0 declares the sign of the gap when l > B or u < -B, that is, exactly when B_crit > B; a
comparison whose tolerance equals the margin stays unresolved. Equality is judged within TIE = 1e-9, so
that a margin computed in floating point as 5.849999999999994 (the PIQA margin of the Hubble table)
ties with an interval end at 5.85. Interval ends, margins and tolerances must be finite real numbers.
"""
from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, field
from typing import Optional


def finite(x, what: str) -> float:
    """x as a float, when x is a finite real number; NaN, infinities, bools and strings are refused."""
    if isinstance(x, bool) or not isinstance(x, numbers.Real):
        raise ValueError(f"{what} must be a number, not {x!r}")
    x = float(x)
    if not math.isfinite(x):
        raise ValueError(f"{what} must be a finite number, not {x!r}")
    return x


def _interval(lo, hi):
    lo, hi = finite(lo, "the lower end of the interval"), finite(hi, "the upper end of the interval")
    if lo > hi:
        raise ValueError("the lower end of the interval exceeds the upper end")
    return lo, hi


def tolerance(lo: float, hi: float) -> float:
    """Spillover tolerance B_crit = max(0, l, -u) of an interval [l, u]."""
    lo, hi = _interval(lo, hi)
    return max(0.0, lo, -hi)


TIE = 1e-9


def declaration(lo: float, hi: float, margin: float) -> int:
    """+1 when l - B > 0, -1 when u + B < 0, and 0 otherwise (unresolved, ties within TIE included)."""
    margin = finite(margin, "the margin")
    if margin < 0:
        raise ValueError("a margin cannot be negative")
    lo, hi = _interval(lo, hi)
    if lo - margin > TIE:
        return 1
    if hi + margin < -TIE:
        return -1
    return 0


def ties(tol: float, margin: float) -> bool:
    """True when a tolerance equals a margin within TIE."""
    return abs(finite(tol, "the tolerance") - finite(margin, "the margin")) <= TIE


@dataclass(frozen=True)
class Knowledge:
    """What the evaluator knows about the training data of the two models.

    retained_unexposed: the retained items are established as unexposed to both models, by insertion
        records, the construction of the corpus or other evidence named in `evidence`.
    clean: names of models known to have been trained without any exposure to the test data (one name
        may be given as a string).
    """
    retained_unexposed: bool = False
    evidence: str = ""
    clean: frozenset = field(default_factory=frozenset)

    def __post_init__(self):
        clean = self.clean
        if clean is None:
            clean = ()
        elif isinstance(clean, str):
            clean = (clean,)
        object.__setattr__(self, "clean", frozenset(clean))


@dataclass(frozen=True)
class MarginChoice:
    """The margin of Tier 2 (None where Tier 2 does not apply), its kind, the reason and its source."""
    margin: Optional[float]
    kind: str
    reason: str
    source: str = ""


def retained_established(knowledge: Knowledge, model_a: str, model_b: str) -> bool:
    """True when the retained items are established as unexposed to both models: by the evidence in
    `knowledge`, or because both models are recorded as trained without exposure."""
    return bool(knowledge.retained_unexposed) or (model_a in knowledge.clean and model_b in knowledge.clean)


def choose_margin(knowledge: Knowledge, model_a: str, model_b: str, task_margins=None,
                  calibration_name: str = "", table_given: bool = True) -> MarginChoice:
    """The margin of Algorithm 1 of the paper for the knowledge at hand, in the order of the algorithm.

    Retained items not established as unexposed to both models: Tier 1 only, since a calibrated margin
    bounds spillover and nothing bounds a direct effect left among the scored items. Both models clean:
    B = 0. No calibrated range for the task: Tier 1 only. One model clean: B_t. Otherwise B_unknown.
    """
    clean_a, clean_b = model_a in knowledge.clean, model_b in knowledge.clean
    if not retained_established(knowledge, model_a, model_b):
        return MarginChoice(None, "none", "the retained items are not established as unexposed to both models; "
                                          "a calibrated margin bounds spillover alone, so the report ends with Tier 1")
    if clean_a and clean_b:
        return MarginChoice(0.0, "zero", "both models are recorded as trained without exposure")
    if task_margins is None:
        why = "no calibrated range is available for this task" if table_given else "no calibration table was given"
        return MarginChoice(None, "none", f"{why}; the report ends with Tier 1")
    if clean_a or clean_b:
        name = model_a if clean_a else model_b
        return MarginChoice(task_margins.B_t, "B_t", f"{name} is recorded as trained without exposure",
                            calibration_name)
    return MarginChoice(task_margins.B_unknown, "B_unknown", "neither model is recorded as clean", calibration_name)
