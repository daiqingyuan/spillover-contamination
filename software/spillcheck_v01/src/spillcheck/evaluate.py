"""Judging a comparison rule against clean gaps.

Where clean twins exist, a rule can be tested: each comparison carries the gap after deletion with
its interval, the clean gap of the twins with its interval, and the interval of the bias (the gap
after deletion minus the clean gap). These are the definitions of Section 6 of the paper.

declared: the rule declares a sign at margin B.
opposite: declared, and the point estimates of the gap after deletion and of the clean gap have
    opposite signs; a clear reversal is an opposite declaration whose clean interval excludes zero.
evaluator coverage: the clean estimate lies in [l - B, u + B].
coverage of the bias: zero lies in [b_l - B, b_u + B].
"""
from __future__ import annotations

import math

from .rules import declaration, finite

TOL = 1e-9


def judge(comparisons, margin_of) -> dict:
    """Counts and rates of a rule over comparisons; margin_of(comparison) gives B."""
    out = dict(n=0, declared=0, opposite=0, same_sign=0, coverage_evaluator=0, coverage_of_bias=0,
               clean_order_clear=0, recovered=0, zero_by_construction=0)
    for it in comparisons:
        out["n"] += 1
        b = margin_of(it)
        lo, hi = it["gap"]["interval"]
        d = declaration(lo, hi, b) != 0
        g = finite(it["gap"]["estimate"], "the gap estimate")
        c = finite(it["clean_gap"]["estimate"], "the clean estimate")
        out["declared"] += int(d)
        zero = bool(it.get("zero_by_construction", False))
        out["zero_by_construction"] += int(zero)
        if not zero:
            blo, bhi = (finite(v, "an end of the bias interval") for v in it["bias"]["interval"])
            out["opposite"] += int(d and g * c < 0)
            out["same_sign"] += int(d and g * c > 0)
            out["coverage_evaluator"] += int(lo - b <= c <= hi + b)
            out["coverage_of_bias"] += int(blo - b <= 0 <= bhi + b)
            out["clean_order_clear"] += int(bool(it["clean_clear"]))
            out["recovered"] += int(bool(it["clean_clear"]) and d and g * c > 0)
    n, rated = out["n"], out["n"] - out["zero_by_construction"]
    out["declaration_rate"] = out["declared"] / n if n else None
    out["error_rate"] = out["opposite"] / out["declared"] if out["declared"] and rated else None
    out["coverage_evaluator_rate"] = out["coverage_evaluator"] / rated if rated else None
    out["coverage_of_bias_rate"] = out["coverage_of_bias"] / rated if rated else None
    out["recovered_share"] = out["recovered"] / out["clean_order_clear"] if out["clean_order_clear"] else None
    return out


def classify(j: dict, kind: str, coverage_min: float = 0.85, error_max: float = 0.05,
             declaration_floor: float = 0.20, zero_gap_max: float = 0.05) -> dict:
    """The classes of the prospective test of the paper. kind 'zero': sets whose clean gap is zero by
    construction, where at most a share zero_gap_max of comparisons may be declared; kind 'gap': a rule
    is reliable when its evaluator coverage reaches coverage_min and at most error_max of its
    declarations are opposite, and usable when it also declares at least declaration_floor."""
    if not j["n"]:
        return dict(class_="not_evaluable", holds=None)
    if kind == "zero":
        limit = math.floor(zero_gap_max * j["n"] + TOL)
        return dict(holds=j["declared"] <= limit, limit=limit, class_="holds" if j["declared"] <= limit else "not_met")
    cov = j["coverage_evaluator_rate"] is not None and j["coverage_evaluator_rate"] >= coverage_min - TOL
    err = j["opposite"] <= math.floor(error_max * j["declared"] + TOL)
    dec = j["declaration_rate"] is not None and j["declaration_rate"] >= declaration_floor - TOL
    cls = "reliable_and_usable" if cov and err and dec else ("reliable_but_too_conservative" if cov and err
                                                             else "unreliable")
    return dict(coverage_holds=cov, error_rate_holds=err, declaration_rate_holds=dec, class_=cls,
                error_limit=math.floor(error_max * j["declared"] + TOL))


def outcome(comparison: dict, margin: float) -> str:
    """The outcome of one comparison drawn in Figure 4 of the paper: clear_reversal,
    opposite_clean_unclear, clean_direction, declared_zero_clean_gap or none."""
    lo, hi = comparison["gap"]["interval"]
    if declaration(lo, hi, margin) == 0:
        return "none"
    prod = finite(comparison["gap"]["estimate"], "the gap estimate") * finite(
        comparison["clean_gap"]["estimate"], "the clean estimate")
    if prod < 0:
        return "clear_reversal" if comparison["clean_clear"] else "opposite_clean_unclear"
    return "clean_direction" if prod > 0 else "declared_zero_clean_gap"
