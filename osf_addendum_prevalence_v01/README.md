# Addendum to registration osf.io/f8up7: prevalence of benchmark-series siblings in the pretraining corpora of time-series foundation models

Frozen on 2026-11-18T15:54:58.372450+00:00 UTC, before any corpus description, training record or benchmark list was opened, and before the OSF registration of this addendum. Earlier addenda: https://osf.io/dyg8e, https://osf.io/hkcs6, https://osf.io/gfn5z, https://osf.io/twqfg, https://osf.io/2pk5x, https://osf.io/fgmcu.

## What is fixed here

- Design: `protocol/prevalence_design_v01.json`, SHA-256 `e15e051539c3c766d2f0b7c0f4ef06812bb9906d97a22bfdfb65e5931af30d39`, status `frozen_before_any_corpus_or_benchmark_list_opened`. It holds every rule; the Chinese text `protocol/PREVALENCE_DESIGN_DRAFT_v06.md` (SHA-256 `6b78c7689e81d364c6654becb90556f250d5ab061324c167a56a1b9b52488275`) describes the same rules.
- Classification script: `scripts/prevalence_classify_v01.py`, SHA-256 `e9e15df5a086fb1bd46dfc118494b6262020d3fad3a7d7b54969cd65b793df56`: identity, coverage records, possible time classes, categories, bounds, projection and similarity; every rule is executable.
- Freeze record: `protocol/prevalence_design_freeze_record_v01.json`, SHA-256 `c1ede4daea3f5acaa6d95a9ff4ce46dba0d41fbaca2c3be39df97f1dc00a27ab`. It pins the design, the script and the Chinese text (checked by `verify_frozen()` in `scripts/freeze_prevalence_design_v01.py`) and records the SHA-256 of the tests, the freeze script, the review-case script, the test log, the review-case outputs and the copies of the last draft as reviewed (draft v06). Against those copies the script differs only in the status line of its module docstring (the code is identical, checked at the freeze), the Chinese text in its title, opening paragraph and the section of the decisions, and the design in its status and frozen time.

## The study

- Questions: (1) the share of the evaluation series of three common time-series benchmarks whose original source is in the pretraining corpus of each of four public foundation models, by category: the same series with target overlap (X), strictly earlier (E), later without overlap (F) or with undetermined time (T); undetermined at series level (I); siblings only, other series of the source (S); dataset level only (D); absent (N); undetermined source (U); (2) the similarity between evaluation series and their most similar sibling; (3) a projection, by scenario, of the sibling effect on evaluations restricted to unseen series, in units of the total effect tau of exposure measured in this study (a projection, not a measurement).
- Scope: Chronos-2, TimesFM 2.5, Moirai-2, TiRex (models whose training corpus is publicly described); GIFT-Eval (test split), fev-bench, Chronos Benchmark II; every dataset and series of each benchmark is counted.
- Identity: the same series by equal canonical identifiers, checkable against the source, or by identical values (at least 128 valid common timestamps, agreement on at least 99% of them, at least 16 distinct values); a different series only on entity evidence (two different canonical identifiers). Identical values under two different canonical identifiers are an identity conflict: different only when the source confirms two entities, otherwise undetermined and outside every determined count. Disagreeing values alone never establish a different series; a flag at 50% agreement is used in a pre-specified sensitivity analysis only.
- Time: every coverage record of a corpus copy counts (its own data, metadata, training records) and contradicting records are refused. Each present series has a set of possible time classes; X, E and F are used only when determined. Lower bounds count determined classes; upper bounds count every series for which a class is possible. Shares are reported by series and with equal dataset weights.
- Similarity: the frozen daily measure of this study's worlds, at the forecast origin of the earliest test window of each series; other frequencies descriptive only.
- Projection: one scenario per measurement of the stratum-wise sibling spillover ratio (domain, model family, policy, batch); the main table uses confirmed unseen daily series; series of undetermined status enter a separate sensitivity scenario; signs are kept.

## Order and conditions

1. The design, the script and the Chinese text were frozen at 2026-11-18T15:54:58.372450+00:00 UTC; none of `data/prevalence_v01`, `evidence/prevalence_v01`, `protocol/prevalence_registration_record_v01.json` existed.
2. The second coder was determined on 2026-11-18, before this registration, and is anonymous in this registration and in the public records. The two coders code independently the correspondence of datasets to sources, the canonical identifiers, the distinct entities confirmed by the sources, list completeness, the coverage records and the variable class; every disagreement and every identity conflict is recorded with its resolution and basis.
3. Corpus descriptions, training records and benchmark lists are opened only after this registration is effective and the files of this folder, downloaded from OSF, have the SHA-256 given here; the registration record `protocol/prevalence_registration_record_v01.json` states this.
4. The series-level classification and the similarity are computed by the frozen script and recomputed independently; lists, coding tables, scripts and results are published.

## Decisions of 2026-11-18

- 2026-11-18: draft v06 approved after review; the design is finalised and frozen locally.
- 2026-11-18: coverage records follow the rules as written; when the own data and a metadata coverage record of one copy are both coded, they must agree.
- 2026-11-18: the 50% agreement is a flag for the pre-specified sensitivity analysis only; 128 common timestamps, 99% agreement and 16 distinct values are unchanged.
- 2026-11-18: the second coder is named before the OSF registration; corpus and benchmark lists are opened only after the OSF registration.

## Access note

2026-11-18: while the chronos-forecasting code was checked for the from-scratch pretraining study, an evaluation-results file of that repository (scripts/evaluation/results/chronos-bolt-small-zero-shot.csv) showed the names of ten Chronos Benchmark II datasets. No corpus list was opened and no overlap was counted. The definitions of the first draft were written before this; the revisions of the same day (drafts v02 to v06) were written after it, use none of these names and target no particular dataset.

## Archive contents

`Prevalence_design_v01.zip` (16 files):

| Path | SHA-256 |
|---|---|
| `evidence/prevalence_design_v01/AFTER_FREEZE_TESTS_v01.log` | `38969d55e21e15acb91536efec7e9b08ddabcab8f1279f5007a46fd62024c40f` |
| `evidence/prevalence_design_v01/REVIEW_CASES_v06.json` | `a87d0e56558c2bd31adc0e43edd79c4330c20b4bec6e8b9ee8321740fe353a2e` |
| `evidence/prevalence_design_v01/TESTS_FREEZE_v01.log` | `3e1e36153a98e1f29acee7c0cf17dcd2fd49666e1f798118f9e8102dffa12305` |
| `evidence/prevalence_design_v01/reviewed_v06/PREVALENCE_DESIGN_DRAFT_v06.md` | `47015b2fbbdaea0636ee37e96cb36875550d4428842d8fc7adb10a33eb9884bd` |
| `evidence/prevalence_design_v01/reviewed_v06/prevalence_classify_v01.py` | `e9146d152babf9c90053259e861b37a6f767e16c542e13665385087aceaef3e0` |
| `evidence/prevalence_design_v01/reviewed_v06/prevalence_design_v01.json` | `04ea0ffcb8b039e02e3288e56c21b598fd2232f05de978f382ac66d7543c1b96` |
| `evidence/prevalence_design_v01/reviewed_v06/prevalence_review_cases_v01.py` | `edcb42a7358074ad24d45112ae686006321635a879d32af16d007eb70e027679` |
| `evidence/prevalence_design_v01/reviewed_v06/test_prevalence_classify_v01.py` | `f20762c8234b041b4483252d62e28ae0469e4a4ef07a6b6ff4817ef2ea787abf` |
| `protocol/PREVALENCE_DESIGN_DRAFT_v06.md` | `6b78c7689e81d364c6654becb90556f250d5ab061324c167a56a1b9b52488275` |
| `protocol/prevalence_design_freeze_record_v01.json` | `c1ede4daea3f5acaa6d95a9ff4ce46dba0d41fbaca2c3be39df97f1dc00a27ab` |
| `protocol/prevalence_design_v01.json` | `e15e051539c3c766d2f0b7c0f4ef06812bb9906d97a22bfdfb65e5931af30d39` |
| `scripts/freeze_prevalence_design_v01.py` | `1e78ad045564d312858f4d93d23f8c004c35495d9ce2cf228ec51bfe468e17a0` |
| `scripts/prevalence_classify_v01.py` | `e9e15df5a086fb1bd46dfc118494b6262020d3fad3a7d7b54969cd65b793df56` |
| `scripts/prevalence_review_cases_v01.py` | `edcb42a7358074ad24d45112ae686006321635a879d32af16d007eb70e027679` |
| `scripts/test_freeze_prevalence_design_v01.py` | `6ddd7022afef4fbb331d220514b1426ba64c0e2c296aac926ae48a3ee994cb41` |
| `scripts/test_prevalence_classify_v01.py` | `f20762c8234b041b4483252d62e28ae0469e4a4ef07a6b6ff4817ef2ea787abf` |

## How to check

- Hashes: `sha256sum` of every file against the table; the freeze record lists the same values for the files it pins and records.
- Freeze: `python3 -c "import sys; sys.path.insert(0, 'scripts'); import freeze_prevalence_design_v01 as F; print(F.verify_frozen())"` from the project root.
- Tests: `python3 -m pytest -q scripts/test_prevalence_classify_v01.py scripts/test_freeze_prevalence_design_v01.py` (fictitious lists only). The test of the frozen daily similarity imports `scripts/analyze_tpami_main_wiki_v01.py` (SHA-256 `959bc14e2056c280099182cc83d035be9dc8ed6587fbb9aabb8b3079b07053d3`), `scripts/analyze_tpami_domain_v01.py` (SHA-256 `32038c0c9db54c79e61af84effb49d48e12afbdafbfa30b6004b75acb7ee205c`), which are part of the study's earlier materials and not of this archive.
