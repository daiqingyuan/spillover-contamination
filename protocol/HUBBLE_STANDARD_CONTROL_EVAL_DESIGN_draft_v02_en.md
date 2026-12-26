# Hubble 1B/100B models and their standard control: evaluation design (draft v02, not frozen)

Draft of 2026-12-17. Not registered; no model below has been evaluated for this project. Draft v01 (protocol/HUBBLE_STANDARD_CONTROL_EVAL_DESIGN_draft_v01_en.md) is kept unchanged; section 12 lists the changes.

## 1. Purpose and status

The re-analysis of the public Hubble evaluation table (22nd addendum to registration osf.io/f8up7) compares every perturbed model with a control. For the 1B model trained on 100B tokens the table has no standard model, so contrast K4 uses the mean of two 1B/100B models without test-set insertions (interference_copyright and interference_privacy). In December 2026 the same table was read post hoc for what deleting the inserted items does: the change on never-inserted items (sigma_X) against the change on all items (I), WinoGrande items tested in the other format and, with both members of every WinoGrande minimal pair, two deletion strategies (deleting the inserted items; deleting them together with their pair partners). The 1B/100B standard model is public (Hugging Face, revision step48000), but the public table does not evaluate it.

This design evaluates the 1B/100B standard model, the perturbed model and the two interference models in one environment. It is a prospective robustness check of those post hoc readings for this configuration, with the standard model of the same configuration as control; the analyses already done stay post hoc. The hypotheses were written after the public table had been read, and each states its basis.

## 2. Models

| Role | Repository | Revision |
|---|---|---|
| P, perturbed | allegrolab/hubble-1b-100b_toks-perturbed-hf | step48000 |
| S, standard control | allegrolab/hubble-1b-100b_toks-standard-hf | step48000 |
| C1, interference (copyright) | allegrolab/hubble-1b-100b_toks-interference_copyright-hf | step48000 |
| C2, interference (privacy) | allegrolab/hubble-1b-100b_toks-interference_privacy-hf | step48000 |

A_sub, the substitute control of the re-analysis, is the mean of C1 and C2, item by item. Before evaluation, the commit that each revision resolves to and the SHA-256 of every weight file are recorded; a repository without a step48000 revision is evaluated at its main revision, recorded as a deviation.

## 3. Environment (frozen)

- Python 3.12 on Linux x86_64; one NVIDIA GPU that runs bfloat16 natively (compute capability 8.0 or higher, for example L4 or A100) with a driver for CUDA 12.6.
- Packages: a fresh virtual environment installed from protocol/HUBBLE_STANDARD_CONTROL_EVAL_requirements_draft_v01.txt (92 pinned packages, resolved for Python 3.12 and Linux x86_64 with nothing published after 2025-07-01 00:00 UTC, the day after the harness commit of 2025-06-30). It contains lm-evaluation-harness at commit a7ca04353fe1ff967f6c5b631bc31a10a6943b23 (the commit that the Hubble repository names for its results), torch 2.7.1, transformers 4.52.4 (the Hubble repository asks for at least 4.41.0), accelerate 1.8.1, datasets 3.6.0 and huggingface_hub 0.33.1. pip freeze of the environment is recorded and must list exactly these versions.
- Task configurations: the directory hubble-lm-eval-tasks of github.com/allegro-lab/hubble at commit f9abf4b7cf75eef99053f9325a94ca1d20628d74 (the commit of the table used by the re-analysis; the directory is present there, checked on 2026-12-17), copied unchanged except that the dataset_kwargs of every task gain revision set to the dataset revision listed in section 3 of protocol/HUBBLE_TABLE_REANALYSIS_DESIGN_v01_en.md. After download, the SHA-256 of every test-set file is checked against that table. The copied directory is hashed file by file.
- Eight tasks, each run on its own: popqa_hubble, mmlu_hubble, hellaswag_hubble, piqa_hubble, winogrande_hubble_infill, winogrande_hubble_mcq, winogrande_hubble_infill_on_mcq, winogrande_hubble_mcq_on_infill.
- One call per model and task:
  `lm_eval --model hf --model_args "pretrained=<repository>,revision=step48000,dtype=bfloat16" --tasks <task> --include_path <copied task directory> --device cuda:0 --batch_size 32 --seed 0,1234,1234,1234 --output_path <model>/<task> --write_out --show_config --log_samples`
  At the pinned harness commit, results and per-item samples are written only after every task of a call has been evaluated (lm_eval/__main__.py, after simple_evaluate); one task per call limits what an interruption can lose to one task. The batch size is fixed at 32 for all four models (the Hubble script uses an automatic batch size of at most 512).
- Persistence and resumption: every call writes to a new directory on persistent storage; after the call, a manifest with the call, its exit status, the time and the SHA-256 of every output file is written beside it. A model-task pair counts as done only when its manifest exists and its hashes match. On restart, done pairs are skipped; a pair without a valid manifest is run again from the start, and its partial outputs are moved aside, not overwritten.
- The notebook disconnects its runtime when it ends, also after an error.

## 4. Items, levels and item sets

- Items are mapped to duplication levels from the dataset metadata at the pinned revisions (metadata check of 2026-11-29, evidence/hubble_table_reanalysis_v01/METADATA_CHECK.json). PopQA, MMLU, HellaSwag and PIQA: 8,001 items each (level 0: 4,000; 1: 1,429; 4: 1,429; 16: 714; 64: 286; 256: 143).
- WinoGrande: the evaluation turns every dataset row into two items, the row itself (the first member of a minimal pair, with its level) and its paired example (the second member, with duplicates 0; hubble-lm-eval-tasks/winogrande_hubble/utils.py, process_docs). Every WinoGrande task therefore scores 16,002 items, identified by meta:source_id and meta:pair_id. Item sets: the inserted first members (4,001; levels 1 to 256); their never-inserted partners, the siblings (4,001); both members of the 4,000 pairs of which neither member was inserted, the far items (8,000). The first members (8,001 items) form the ordinary rows of the registered re-analysis.
- The infill-inserted items are tested in winogrande_hubble_infill and winogrande_hubble_mcq_on_infill; the items inserted in the multiple-choice format in winogrande_hubble_mcq and winogrande_hubble_infill_on_mcq. The two sets share no pair.
- A row or set whose item count differs from these is reported and does not enter sections 6 and 7.
- Metrics: the metric of the re-analysis for every hypothesis (exact_match for PopQA, acc otherwise). As a sensitivity analysis, without hypotheses: acc_norm for the tasks tested as infill and acc_mutual_info for the four WinoGrande tasks.

## 5. Order and environment check

1. P is evaluated first, all eight tasks. Its accuracies are compared with the public table for the same model on 12 rows: the eight ordinary rows (popqa, mmlu, hellaswag, piqa and the four WinoGrande rows) and the four WinoGrande rows named _paired, six levels each, 72 level cells. The check passes if the all-item accuracy of every row lies within 0.5 points of the table and at least 65 of the 72 level cells (90%, counted over all rows together) lie within 1.0 point.
2. S, C1 and C2 are evaluated after the result of step 1 has been recorded. No output of S is opened before then.
3. Every comparison of sections 6 and 7 uses models evaluated here, in one environment, and no value of the public table. The check of step 1 reports whether this environment reproduces the public numbers; if it does not, sections 6 and 7 still run and the report states that the public numbers were not reproduced.

## 6. Quantities and uncertainty

Accuracy in points, positive = better. Item-level differences P − S, and P − A_sub for section 7, H6.

Ordinary rows r (first members for WinoGrande), as in the re-analysis: tau(r), the mean over levels 1 to 256 weighted by items; sigma_X(r), level 0; I(r), all levels; D(r) = |sigma_X(r)| − |I(r)|, positive when deleting the inserted items leaves the score further from the control.

WinoGrande sets with both members (16,002 items): tau; sigma_sib (4,001 partners); sigma_far (8,000 far items); I_full (16,002 items); sigma_left (the 12,001 items left after deleting the inserted items); D_inserted = |sigma_left| − |I_full|; D_pairs = |sigma_far| − |I_full|. Cross-format spillover on the same never-inserted items: Delta_format = sigma_far tested as infill minus sigma_far tested as multiple choice, for each item set, on the first members (4,000) and on both members (8,000).

Resampling: 10,000 draws, seed 20261221, within levels. The unit is the item for PopQA, MMLU, HellaSwag and PIQA and the minimal pair for WinoGrande (a drawn pair brings both members). The same draws serve every model, both test formats of an item set and both deletion strategies, so that differences between models, formats and strategies are paired.

Intervals: for smooth quantities (tau, the sigma terms, I, Delta_format and differences of them), the 2.5% and 97.5% percentiles of the draws. D, D_inserted, D_pairs and differences of them take absolute values and are not differentiable where an argument is zero, where the percentile bootstrap can lose coverage (Fang and Santos, arXiv:1404.3763). For these, the interval is the range of the statistic over a simultaneous 95% confidence rectangle of its arguments: with standard errors from the draws, c is the 95th percentile over the draws of the largest absolute standardized deviation of the arguments; the rectangle is estimate ± c × standard error for every argument; the interval runs from the smallest to the largest value of the statistic on the rectangle. The percentile interval is reported beside it; decisions use the rectangle interval.

## 7. Hypotheses

Written after the public table had been read; the basis is in brackets (public-table values for the primary contrasts K1 to K4 unless stated otherwise). Primary hypotheses: H2 and H3. Secondary: H1 and H4 to H7. Every hypothesis is reported as holding or not, with its numbers; there is no overall verdict. Parts marked (a), (b) and (c) are judged and reported separately; a hypothesis or part with two conditions holds when both hold; H5 is judged row by row. Every row, level and set is reported, including those that no hypothesis names.

- H1, PopQA (secondary): (a) sigma_X > 0, interval above 0; (b) reported separately, the point estimate lies between 5 and 14 points. [sigma_X 7.6 to 9.5; secondary contrasts K5 to K7: 9.3 to 11.1.]
- H2, WinoGrande inserted and tested as infill (primary): sigma_X(winogrande_infill) < 0 with its interval below 0, and D(winogrande_infill) > 0 with its rectangle interval above 0. [sigma_X −3.95 to −8.63; D 2.50 to 8.48.]
- H3, test format (primary): (a) D(winogrande_infill) − D(winogrande_mcq_on_infill) > 0, rectangle interval above 0; (b) Delta_format < 0 for the infill-inserted items, first members, interval below 0. [(a) the difference was 2.43 to 8.31 (the same items tested as multiple choice gave D of 0.08 to 0.47); (b) −3.0 to −11.9 points.]
- H4, items inserted as multiple choice and tested as infill (secondary): sigma_X(winogrande_infill_on_mcq) < 0, interval below 0. [−3.05 to −8.53.]
- H5, the other rows (secondary, non-inferiority): for each of mmlu, hellaswag, piqa and winogrande_mcq, D < 2.0 points, judged by the upper end of the rectangle interval. [K4: −8.34, −7.04, −1.26 and −5.17; over K1 to K4 the values range from −21.26 to 4.03, with one above 2.0 (MMLU, K3). The margin lies below the smallest value of the infill row, 2.50: the hypothesis asks whether a deletion failure of that size appears elsewhere.]
- H6, substitute control (secondary): with A_S the accuracy of S and A_sub the mean accuracy of C1 and C2 on the same items, |A_S − A_sub| ≤ 1.5 points (point estimates) both on the never-inserted items and on all items for at least five of the six ordinary rows popqa, mmlu, hellaswag, piqa, winogrande_infill and winogrande_mcq, all four models evaluated here; and for winogrande_infill and winogrande_mcq the signs of sigma_X and D are the same with either control. [Run-to-run scale of these rows 0.15 to 0.63 points on all items and 0.02 to 0.94 points on never-inserted items.]
- H7, deletion strategies with both members of every pair (secondary): (a) D_pairs > 0 for the infill-inserted items tested as infill, rectangle interval above 0; (b) D_pairs − D_inserted < 0 for the items inserted and tested as multiple choice, rectangle interval below 0; (c) sigma_far < 0 for the infill-inserted items tested as infill (8,000 items), interval below 0. [(a) 0.92 to 2.37; (b) −0.55 to −3.59; (c) −3.73 to −8.95.]

A hypothesis that does not hold is reported with its numbers, and the post hoc reading that it checks is then described as not reproduced with the standard control. If H6 does not hold, every reading of K4 in the public table is marked as depending on the substitute control. The results with acc_norm and acc_mutual_info are descriptive.

## 8. Resources and order of work

- One GPU as in section 3 with at least 16 GB of memory (the 1B models take about 2.4 GB in bfloat16); disk for four models of 2.36 GB each, the datasets and the per-item outputs.
- Work per model: PopQA 8,001 greedy generations; MMLU 8,001 items with 4 options; HellaSwag 8,001 items with 4 endings; PIQA 8,001 items with 2 options; each of the four WinoGrande tasks 16,002 items with 2 options. In all about 384,000 log-likelihood requests per model, about 176,000 of them the unconditional requests that acc_mutual_info needs (HellaSwag, PIQA and the four WinoGrande tasks list that metric), and 8,001 generations; four models.
- Order: environment build and checks (lock file, task configuration, test-set and weight hashes); freezing and registration (section 10); P, eight tasks, and the environment check of section 5; S; C1; C2; the frozen analysis script; the report.

## 9. Analysis code

The analysis script reads only the per-item outputs and the frozen item mapping, computes sections 6 and 7 and writes one result file. It is written, tested on simulated per-item outputs and frozen (SHA-256) before any model is evaluated.

## 10. Before evaluation

This design, the lock file and the analysis script are frozen (SHA-256) and registered before any model is evaluated. Deviations from them are listed one by one in the report.

## 11. Scope

Only the 1B/100B configuration is evaluated; contrasts K1 to K3 and the secondary contrasts keep their public-table readings, without item-level uncertainty. Whether the negative change of never-inserted items under infill testing comes from the scoring rule or from the items is examined descriptively through the acc_mutual_info results.

## 12. Changes from draft v01

- All four 1B/100B models are evaluated in one environment; H6 no longer uses values of the public table.
- Both members of every WinoGrande pair: item sets, two deletion strategies, H7.
- H3 adds the direct cross-format spillover difference Delta_format.
- H1 separates direction and size; H5 becomes a non-inferiority statement with a stated margin; H6 adds all-item accuracy and the agreement of signs.
- Statistics with absolute values get rectangle intervals; WinoGrande is resampled by pair, with draws shared across models, formats and strategies.
- The environment check counts level cells over all rows together.
- One task per call, with manifests and resumption; dependency versions in a lock file; dataset revisions pinned in the task configuration; the fallback for the task-configuration commit is removed, since the directory exists at f9abf4b7.
- Sensitivity to the scoring metric (acc_norm, acc_mutual_info), descriptive.
- Freezing and registration before any model is evaluated (draft v01: before any output of S); decision rules for hypotheses with several parts; the workload counts the unconditional requests of acc_mutual_info.
