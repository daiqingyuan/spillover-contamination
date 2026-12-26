# Fifth addendum to registration osf.io/f8up7: exposure-intensity and dilution study (Wikipedia domain)

Frozen on 2026-11-14T13:01:14.684700+00:00 UTC, before any training job of the study. This archive holds the frozen design, the freeze record, the scripts that build the inputs, run the jobs and build the session bundle, their tests, and the manifest of the inputs.

## What is fixed here

- Design: `protocol/intensity_wiki_design_v01.json`, SHA-256 `254d0563b1e9162e20338e25b237d830b0d722f6c0705220bafd0399658f94df`
- Freeze record: `protocol/intensity_wiki_freeze_record_v01.json`, SHA-256 `96d724c229efabbb1909a58e2d3f06853ef8eee03e1980b66526fa29a4ce7640`; it lists the SHA-256 of every script.
- Inputs: `data/controlled/intensity_wiki_v01/manifest.json`, SHA-256 `707925c8fed3ae5d889a90d6e2b095f90e66b837531aa377833c5f92f2047ffe` (432 files, built by the frozen input builder from the pinned files of the main grid; no data were requested).

## Question

Exposure-intensity and dilution study on the Wikipedia domain. The main grid exposes a target window three times in 96 steps of continued training, with the probe slots as one quarter of the training fragments. This study changes only the strength of the exposure (how often the true window is presented, how large its share of the training fragments is, and the learning rate) and reads how the exposure effect, the sibling spillover ratio and the recovery of the between-group comparison change against the baseline on the same worlds.

## Worlds, families, policies

- world_01..world_16 of the main grid. Evaluation units, similarity strata, exposure assignments, evaluation arrays and training seeds are those of the main grid and are not rebuilt. No data are requested.
- Families: chronos2, timesfm25; base learning rate 1e-06 for both (the frozen values of the main grid).
- Policies: C: control: every probe slot holds the placebo fragment (reserve page of the slot, same dates); Z: one member of every pair exposed (main grid); Z_complement: the other member of every pair exposed.
- Baseline inputs: 256 fragments per world: ids 0..63 background (reserve pages, 2024 window), 64..127 early history of the evaluation units, 128..191 internal pre-context of the evaluation units, 192..255 probe slots (exposed unit: its true pre target window; otherwise the placebo fragment). Three rounds; a round is a permutation of the 256 fragments in 32 batches of 8; 96 steps.

## Conditions

| condition | what changes | steps | trained | control | learning rate |
| --- | --- | --- | --- | --- | --- |
| B | baseline | 96 | C, Z, Z_complement | B/C | 1e-06 |
| A1 | true window presented once | 96 | Z, Z_complement | B/C | 1e-06 |
| A9 | probe slots presented nine times | 144 | C, Z, Z_complement | A9/C | 1e-06 |
| D | diluted: 768 further background fragments per round | 384 | C, Z, Z_complement | D/C | 1e-06 |
| D1 | diluted and true window presented once | 384 | Z, Z_complement | D/C | 1e-06 |
| LP | learning rate x 10 | 96 | C, Z, Z_complement | LP/C | 1e-05 |
| LM | learning rate x 0.1 | 96 | C, Z, Z_complement | LM/C | 1e-07 |

- Input set B: the files of the main grid, copied byte for byte (train.npz and schedule.json of C, Z, Z_complement)
- Input set A1: fragments: the 256 baseline fragments of the policy followed by the 64 placebo probe fragments of the world (ids 256..319 = fragments 192..255 of C). Batches: those of the baseline, except that in rounds 0 and 2 the probe slot of an exposed unit i (id 192+i) is replaced by its placebo (id 256+i). The true window of every exposed unit is presented once, in round 1 (the middle round, whose mean learning rate equals the mean over the whole run). The control of the condition is the baseline control, with which the schedule coincides batch for batch.
- Input set A9: fragments: the 256 baseline fragments. Three rounds of three sub-rounds each. For round r the ids 0..191 are permuted with rng([master_seed, 31, world, r]) and split in that order into three groups of 64; sub-round j presents the list [group j, then the probe slots 192..255] reordered by rng([master_seed, 32, world, r, j]).permutation(128), in 16 batches of 8. 144 steps; every probe slot is presented nine times, every other fragment three times.
- Input set D: fragments: the 256 baseline fragments followed by 768 further background fragments (ids 256..1023): the background blocks (ids 0..63 of C) of the twelve worlds that follow the world cyclically among world_01..world_16, in that order. Three rounds; round r is rng([master_seed, 33, world, r]).permutation(1024) in 128 batches of 8; 384 steps. Probe slots are 6.25% of the fragments of a round.
- Input set D1: fragments: those of D followed by the 64 placebo probe fragments of the world (ids 1024..1087). Batches: those of D, except that in rounds 0 and 2 the probe slot of an exposed unit i is replaced by its placebo (id 1024+i). The control of the condition is the control of D.
- The further background fragments of a world are fragments of reserve pages of other worlds (windows train_background_reserve, 2024). Reserve pages are evaluation units of no world; the builder checks this by language and title and checks that the 1,024 background fragments of the 16 worlds are distinct. Worlds therefore share part of their dilution material; evaluation units and exposure assignments stay disjoint across worlds.
- 19 trained models per world and family (B 3, A1 2, A9 3, D 3, D1 2, LP 3, LM 3); 608 in total.

## Checks of the inputs

- no training fragment of any input set contains a 16-day window byte-identical to a post_near or post_far target of the world
- the pre target of an evaluation unit appears only in the probe slot of that unit and only under a policy that exposes it; C contains no pre target
- in every schedule a batch holds eight distinct fragment ids; every fragment that is not a probe slot or a placebo is presented three times; the true window of an exposed unit is presented exactly true_window_presentations times; probe slot and placebo of a slot together are presented three times (nine in A9)
- A1 and D1 under policy C would equal B/C and D/C batch for batch (checked by construction: no unit is exposed)
- no page that supplies dilution material is an evaluation unit of any of the 16 worlds

## Training and sessions

- The recipe of the main grid (AdamW without fusion, weight decay 0, betas (0.9, 0.999), eps 1e-8, gradient clipping 1.0, linear decay to zero without warmup over the steps of the condition, batch 8, FP32, native training loss of the family, a fresh model per training job, training seed of the world); the number of steps is that of the condition and the learning rate is learning_rate_base of the family times learning_rate_factor.
- Sessions: chronos2_int_a..d (world_01..04, 05..08, 09..12, 13..16) and timesfm25_int_a, timesfm25_int_b (world_01..08, 09..16). A session holds every condition of its worlds, so no comparison between conditions crosses sessions.
- Order: gates of the family, F for every world of the session, then for each world in ascending order the conditions B, A1, A9, D, D1, LP, LM with their policies in the order C, Z, Z_complement, then one repeat of the session's first training job.
- GPU: NVIDIA A100-SXM4-40GB or NVIDIA A100-SXM4-80GB, one model per session, recorded in every job record.
- Failures: a non-finite loss, gradient norm or prediction ends the job with status nonfinite and the session continues (TimesFM 2.5: amendment A of the execution code; Chronos-2: the execution code raises on a non-finite loss, gradient or model state, and the runner of this study records such a job as nonfinite); a condition without all its models in a world is undefined in that world, and the pooled values use the worlds where it is defined and report the number excluded. Other failures stop the session; completed jobs are kept; the session is not rerun, reseeded or reordered without a written amendment.

## Analysis and readings

- Per condition: the scoring of the main grid (scripts/score_tpami_wiki_v01.py) and the estimands of the registered analysis plan (protocol/tpami_analysis_plan_v01.json), applied per family and condition to the control of the condition and to its Z and Z_complement models; primary metric: scaled MAE with the frozen lag-7 scale. Pooled quantities are ratios of means over every defined world-and-policy record of Z and Z_complement of the 16 worlds (the rule of half_pooled of the analysis plan, with the two half-saturation policies of this study): tau; sigma_X (under these policies every unexposed unit is the sibling of an exposed unit, so sigma_X equals sigma_sib); lambda_X = sigma_X / tau; Ghat and recovery_G = Ghat / tau. lambda_X is also pooled within the highest similarity stratum (stratum_3, each batch with its own stratum numbers).
- Comparisons: every condition other than B against B on the same worlds: ratio tau(condition) / tau(B); difference of lambda_X; difference of recovery_G. Intervals: the world bootstrap of the analysis plan (its generator and draws: 10,000 draws, both batches of worlds resampled; 2.5% and 97.5% quantiles), with the pooled quantities of the condition and of B recomputed in every draw from the same resampled worlds; a draw in which a quantity is undefined is dropped and counted
- Readings (difference of lambda_X (all units) and difference of recovery_G, per family and condition):
  - changed: the interval of the difference excludes 0
  - stable: the interval of the difference lies inside [-0.10, 0.10] for lambda_X or inside [-0.15, 0.15] for recovery_G
  - undetermined: every remaining case, and every interval for which a draw was dropped
  - no_detectable_exposure_effect: if the interval of tau of the condition includes 0, its ratios are not read
  - summary: per family and quantity the number of conditions read stable, changed and undetermined
- Descriptive: the ratio of tau, the highest stratum, the temporal and combined comparisons of the main-grid tables, the secondary metric and the lag-1 scale are reported without readings.
- Baseline: the predictions of B are compared with those of the main grid for the same family, world and policy; the result is reported and is not a condition for the analysis.
- Stated before the runs: A first-order argument (small learning rate, few steps) predicts that lambda_X does not depend on the learning rate or on the number of presentations, so A1 and LM are expected to be read stable; A9 and LP move the model further and may differ; there is no expectation for D and D1. The readings are not changed for these expectations.

## State at the freeze and order from here

- Training jobs: none: no model was trained under any condition of the study other than the control trainings of the rehearsal on a learning-rate-pilot world; exports: none.
- Prior contact: The 16 worlds are those of the main grid, whose results for both families are known (base.main_grid_results). No model has been trained under any condition of this study other than B.
- Rehearsal (not evidence): engineering rehearsal, not evidence: world pilot_01 of the learning-rate pilot (reserve pages only; no evaluation unit of the study), control policy only, input sets B, A9 and D built with world key 16 and the background blocks of world_01..world_12; sessions chronos2_int_rehearsal and timesfm25_int_rehearsal (environment variable INTENSITY_REHEARSAL=1): gates, F, the three control trainings and one repeat. No exposure effect can be formed from it. It checks that jobs of 144 and 384 steps run and measures their time. Run on 2026-11-14 (runs intensity_wiki_chronos2_int_rehearsal_20261114T121134_935296Z and intensity_wiki_timesfm25_int_rehearsal_20261114T120958_742706Z, NVIDIA A100-SXM4-40GB): all checks passed; for both families the 96-step control was identical bit for bit to the job of the learning-rate pilot on the same world (2026-11-07), and the repeated job was identical bit for bit (evidence/intensity_wiki_v01/rehearsal/summary_v01.json). Result: chronos2 passed (17 checks), timesfm25 passed (23 checks) (`evidence/intensity_wiki_v01/rehearsal/summary_v01.json`).
- Step 1: input builder, runner, bundle builder and their tests are written; the engineering rehearsal (rehearsal) is run.
- Step 2: this design, these scripts and the manifest of the inputs are frozen together (first freeze record).
- Step 3: registration on OSF (fifth addendum); no training session before it is in effect.
- Step 4: training sessions.
- Step 5: the session verifier and the analysis script are written and frozen with their own record (second freeze record) before any export of a training session is opened; the analysis script implements the item analysis of this design and nothing else.
- Step 6: verification of every session, the analysis run once, independent recomputation.
- The session verifier and the analysis script are frozen with protocol/intensity_wiki_analysis_freeze_record_v01.json before any export of a training session is opened. Until then the exports of the training sessions stay unopened.

## What this addendum does not change

No design, analysis plan, reading rule or script of the earlier registrations is changed. The study adds conditions on the worlds of the Wikipedia main grid; its readings are new and are fixed here.

## Interpretation

The size of tau under a condition follows from the strength of the exposure and is not a finding. The findings are how lambda_X and recovery_G change with it. The study speaks for continued training at these strengths; it is offered as support for, not as proof of, extrapolation to pretraining.

## Files

26 files under `files/`, listed with their SHA-256 in `MANIFEST.json`. `NOT_INCLUDED.json` lists 5 items that are named here and are not in the archive, with the reason.
