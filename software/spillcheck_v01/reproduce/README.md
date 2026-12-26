# Reproducing the Hubble test sets of the prospective test

`hubble_decisions.py` and `hubble_intervals.py` read the frozen records of the paper, check each file
against its SHA-256, recompute the results with the functions of the package and change no record. Each
writes its check to `reproduce/out/`, or to the folder named by `SPILLCHECK_OUT`, and exits with status 1
if anything differs. `reproduce/records/` keeps the checks of the run on the records of the paper.

`build_hubble_tables.py` and `make_example.py` read the same records and write files of the package again
(`src/spillcheck/data/*.json` and `examples/popqa/`); they write no check.

All four look for the records two levels above this package (the project folder of the paper), or in the
folder named by the environment variable `SPILLCHECK_HUBBLE_ROOT`, under the same relative paths (listed
in `common.py`).

| Script | What it recomputes | From |
|---|---|---|
| `build_hubble_tables.py` | the built-in tables `hubble-v1` and `hubble-v1-env-passed` | the calibration record |
| `hubble_decisions.py` | every judgement of the rules in P1 to P4 and the four sets of TS (main metric, acc_mutual_info, without the models that fell short of the environment check), the curves of fixed margins, C1, the outcomes drawn in Figure 4 and every count of E5 | the frozen intervals |
| `hubble_intervals.py` | every estimate and interval of these sets and of C1, the calibration spillovers, and the judgements of the rules from the reproduced intervals, for the main metric with and without the models that fell short of the environment check; `HUBBLE_INTERVALS_RECOMPUTED.json` keeps them | the item scores of the 19 models |
| `make_example.py` | the files of `examples/popqa/` | the item scores |

```
python -I reproduce/hubble_decisions.py
python -I reproduce/hubble_intervals.py
SPILLCHECK_SLOW=1 python -m unittest discover -s tests     # includes both
```

`hubble_intervals.py` consumes the random generator of the frozen analysis (seed 20261219, 10,000
draws) task by task and duplication level by duplication level, as that analysis did, and sums the
scores of the retained items over the drawn indices with `spillcheck.stats.resample_sums`. It needs
about 1 GB of memory.

The page-view part of the prospective test, the registered leave-two-out analysis and the exploratory
analyses other than E5 come from other scripts of the project; `tools/rerun_exploratory_v02.py` of the
repository reruns E1 to E12.
