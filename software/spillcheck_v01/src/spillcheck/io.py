"""Reading item scores, exposure records and lists of relatives from CSV files.

scores:    columns model, item, score and optionally unit (a cluster resampled as a whole, such as a
           minimal pair; with a unit column every row needs a unit). One row per model and item.
exposure:  columns model, item: the test items that each listed model saw in training. A row with an
           empty item records a model that saw none. A model absent from the file has no exposure record.
relatives: columns item, relative: pairs of related items (paraphrases, translations, items of one
           template, minimal pairs, series of one source), read in both directions. An item listed as a
           relative of an exposed item is deleted; a relative of that relative is not, unless listed too.
"""
from __future__ import annotations

import csv
import math


def _rows(path, required, header=None):
    """(line, row) for each row of a CSV file with the required columns; a row must have as many fields
    as the header has columns (an unquoted decimal comma adds one)."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        fields = list(reader.fieldnames or ())
        missing = set(required) - set(fields)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        if header is not None:
            header.extend(fields)
        try:
            for row in reader:
                line = reader.line_num
                n = sum(v is not None for k, v in row.items() if k is not None) + len(row.get(None) or ())
                if n != len(fields):
                    raise ValueError(f"{path}, line {line}: {n} field{'' if n == 1 else 's'}, but the header has "
                                     f"{len(fields)} columns")
                yield line, row
        except csv.Error as e:
            raise ValueError(f"{path}: {e}") from None


def read_scores(path):
    """({model: {item: score}}, {item: unit} or None). Items keep the order of the file."""
    scores, units = {}, {}
    header = []
    has_units = None
    for line, r in _rows(path, ("model", "item", "score"), header):
        if has_units is None:
            has_units = "unit" in header
        model, item = r["model"].strip(), r["item"].strip()
        if not model or not item:
            raise ValueError(f"{path}, line {line}: missing model or item")
        try:
            value = float(r["score"])
        except ValueError:
            raise ValueError(f"{path}, line {line}: score {r['score']!r} is not a number") from None
        if not math.isfinite(value):
            raise ValueError(f"{path}, line {line}: score is not finite")
        if item in scores.setdefault(model, {}):
            raise ValueError(f"{path}, line {line}: item {item} appears twice for model {model}")
        scores[model][item] = value
        if has_units:
            unit = (r.get("unit") or "").strip()
            if not unit:
                raise ValueError(f"{path}, line {line}: missing unit")
            if units.setdefault(item, unit) != unit:
                raise ValueError(f"{path}, line {line}: item {item} has two units")
    return scores, (units if has_units else None)


def read_exposure(path):
    """{model: set of exposed items}."""
    out = {}
    for line, r in _rows(path, ("model", "item")):
        model = r["model"].strip()
        if not model:
            raise ValueError(f"{path}, line {line}: missing model")
        items = out.setdefault(model, set())
        item = (r["item"] or "").strip()
        if item:
            items.add(item)
    return out


def read_relatives(path):
    """List of (item, relative) pairs."""
    pairs = []
    for line, r in _rows(path, ("item", "relative")):
        item, relative = r["item"].strip(), r["relative"].strip()
        if not item or not relative:
            raise ValueError(f"{path}, line {line}: missing item or relative")
        pairs.append((item, relative))
    return pairs
