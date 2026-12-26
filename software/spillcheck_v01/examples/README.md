# Example: three PopQA comparisons after deletion

`popqa/scores.csv` holds the exact-match scores, in accuracy points, of four public models of the
Hubble suite on the 8,001 PopQA items of the suite: H1 and H2 (the test items inserted in the first or
the second half of pretraining), the half-depth model and the 8B/500B model. All four were pretrained
with the same 4,001 inserted PopQA items; `popqa/exposure.csv` lists them for each model. The insertion
records of the suite establish that the other 4,000 items were inserted in neither model, which
`--records-complete` states. The files are written by `reproduce/make_example.py` from the item scores
of the paper.

```
spillcheck compare --scores examples/popqa/scores.csv --a H1 --b half_depth --task popqa \
    --exposure examples/popqa/exposure.csv --records-complete --calibration hubble-v1 --seed 20261219
spillcheck compare --scores examples/popqa/scores.csv --a H2 --b half_depth --task popqa \
    --exposure examples/popqa/exposure.csv --records-complete --calibration hubble-v1 --seed 20261219
spillcheck compare --scores examples/popqa/scores.csv --a H1 --b 8B_500B --task popqa \
    --exposure examples/popqa/exposure.csv --records-complete --calibration hubble-v1 --seed 20261219
```

| Comparison | Gap after deletion | 95% interval | B_crit | Tier 2 (B_unknown = 11.225) | Clean gap |
|---|---|---|---|---|---|
| H1 against half depth | -7.25 | [-8.25, -6.25] | 6.25 | unresolved | +2.15 |
| H2 against half depth | +0.90 | [0.10, 1.725] | 0.10 | unresolved | +2.15 |
| H1 against 8B/500B | -16.15 | [-17.375, -14.95] | 14.95 | 8B/500B ahead | -9.80 |

These are the numbers of Table 6 of the paper. The seed 20261219 is that of the analysis in the paper,
which drew the PopQA resamples first, so the package draws the same ones. With the default seed 0 the
intervals are [-8.275, -6.225], [0.125, 1.675] and [-17.4, -14.95], within 0.05 points of these. The
clean gaps come from the clean twins of the two configurations, which the example does not include.

Without exposure records the comparison runs on all 8,001 items and the report ends with Tier 1:

```
spillcheck compare --scores examples/popqa/scores.csv --a H1 --b half_depth --task popqa
```
