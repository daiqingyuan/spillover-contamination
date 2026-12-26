# SpillCheck

SpillCheck checks a comparison of two models after decontamination.

Training on one test item can also change how a model performs on related items it never saw. This
is spillover. When the items that a model saw in training are deleted from a benchmark, the gap
between two models on the remaining items equals their clean gap plus the difference of their
spillovers, and a large enough difference can put the models in the wrong order. SpillCheck reports
how much such a bias a conclusion can bear, and it declares a winner only against a margin
calibrated in the domain.

The method and its tests are described in the paper *Spillover biases contamination audits and
decontaminated comparisons of foundation models*. Version 0.1.0.

## Two tiers

**Tier 1** needs only paired item scores. On the items scored by both models, after deleting the
items exposed to either model and their known relatives, it reports

- the gap after deletion, model a minus model b;
- its paired 95% interval [l, u], from resampling items (or clusters such as minimal pairs) with the
  same draws for both models;
- the spillover tolerance `B_crit = max(0, l, -u)`, the distance of the interval from zero. A bias
  of that size in favour of the leading model would shift the interval to touch zero and erase the
  evidence for the lead.

`B_crit` is a different number from the spillover difference itself, which the comparison cannot
see, and from `|gap|`, the bias at which the point estimate reaches zero.

**Tier 2** declares the sign of the gap when `B_crit` exceeds a margin `B`, and leaves the comparison
unresolved otherwise. A tolerance equal to the margin stays unresolved; equality is judged within
1e-9, so that rounding in floating point decides nothing. The margin comes from a range of spillover
calibrated on configurations that have clean twins:

- `B_unknown = r+ - r-` when neither model is known to be clean;
- `B_t = max(-r-, r+)` when one model is known to be clean;
- `B = 0` when both models are known to be clean.

## What you need to know about the training data

| What the evaluator knows | What SpillCheck reports |
|---|---|
| Item scores only | Tier 1: `B_crit`, how large a bias of any origin the conclusion bears |
| The retained items are known to be unexposed to both models, other exposure unknown | Tier 2 with `B_unknown` from a range calibrated in the same domain |
| One model is also known to have been trained without exposure | Tier 2 with `B_t` |
| Both models are known to have been trained without exposure | Tier 2 with `B = 0`, the usual paired interval |

The calibrated margins bound spillover. They do not bound the direct effect of exposed items left
among the scored ones, so Tier 2 runs only when the retained items are established as unexposed to
both models: by exposure records that list every exposed item (`--records-complete`), or by other
evidence that you state (`--retained-unexposed "..."`). Two models known to be clean (`--clean`, given
for each) need neither. Without any of these, the report ends with Tier 1. A model given with `--clean`
counts as having a complete exposure record, and SpillCheck stops with an error if the exposure file
lists any item for it. On an error in an input file or option, the command prints a short message
and exits with status 2.

## Install and test

```
pip install .                      # Python 3.9 or later, NumPy
python -m unittest discover -s tests
```

## Input files

- scores: CSV with columns `model,item,score` and optionally `unit` (items of one unit are
  resampled together; with a `unit` column, every row needs a unit). Scores must be on the scale of
  the calibration table: the built-in Hubble tables are in accuracy points (0 to 100). Higher scores
  count as better; for error scores such as a scaled mean absolute error, pass `--lower-is-better`.
- exposure: CSV with columns `model,item`, the test items that each listed model saw. A row with an
  empty item records a model that saw none of them.
- relatives: CSV with columns `item,relative`, read in both directions. An item listed as a relative
  of an exposed item is deleted with it; a relative of that relative stays unless it is listed too.

Items are taken in the order of their ids, with the numbers inside an id in numeric order (`q2`
before `q10`), so a report depends neither on the order of the rows nor on which model is `a`.

## Example

`examples/popqa/` holds the PopQA scores of four Hubble models and their exposure records
(see `examples/README.md`):

```
spillcheck compare --scores examples/popqa/scores.csv --a H1 --b half_depth --task popqa \
    --exposure examples/popqa/exposure.csv --records-complete --calibration hubble-v1 --seed 20261219
```

H1 trails the half-depth model by 7.25 points after deletion, with the interval [-8.25, -6.25] and a
tolerance of 6.25 points; the margin `B_unknown` for PopQA is 11.225 points, so the comparison stays
unresolved. The clean twins of the two models put H1 ahead by 2.15 points. The seed 20261219 is that
of the analysis in the paper, which drew PopQA first, so the command reproduces Table 6 exactly; the
default seed 0 gives intervals that differ by at most 0.05 points.

From Python:

```python
from spillcheck import Knowledge, compare, load_calibration
from spillcheck.io import read_exposure, read_scores

scores, units = read_scores("examples/popqa/scores.csv")
report = compare(scores, "H1", "half_depth", task="popqa", exposure=read_exposure("examples/popqa/exposure.csv"),
                 knowledge=Knowledge(True, "insertion records of the suite"), calibration=load_calibration("hubble-v1"),
                 seed=20261219)
print(report.to_text())
```

## Calibration tables

`spillcheck margins` prints a table. Built in:

- `hubble-v1`: six Hubble configurations (1B/100B, 1B/500B, 8B/100B, 8B/500B, 1B/100B half depth,
  1B/100B double depth), spillover on the 4,000 never-inserted items of each of six tasks against the
  clean twin, in accuracy points;
- `hubble-v1-env-passed`: the same without 8B/100B.

A margin holds for the configurations, tasks and form of exposure on which it was calibrated. For
another domain, measure the spillover of a few configurations against their clean twins and pass a
CSV with columns `task,configuration,spillover` to `--calibration`.

## Reproducing the paper

`reproduce/` recomputes the declarations and intervals of the Hubble test sets of the prospective
test (Table 5, Figure 4, C1 and E5) from the frozen records and item scores of the paper (see
`reproduce/README.md`).

## Report items

`CHECKLIST.md` lists what a report of decontaminated scores states, after the paragraph on practices
in Section 10 of the paper. A SpillCheck report fills the items it can compute (the retained set and
the resampling, the gap after deletion with its interval and tolerance, the margin with its source,
the declaration) and records the evidence given for the others.

## License

The code is licensed under the MIT License (`LICENSE`). The data files, namely the calibration
tables in `src/spillcheck/data/`, the example in `examples/popqa/` and the records in `reproduce/records/`,
are licensed under CC BY 4.0 (`LICENSE-DATA`); the item scores and frozen records of the paper, which
the reproduction scripts read, carry the same license.
