> Public redacted version (2026-12-23). The original `osf_addendum_20261111/README.md` (SHA-256 018c8ef57267d5b6ab991cc03a6ccbeae241d9cc696a1a431aaaaccf47493568) is pinned by `osf_addendum_20261111/MANIFEST.json` and is not part of this release. One internal remark is removed. No rule, number or conclusion is changed.

# Second addendum to OSF registration osf.io/f8up7: spillover predictions made before training, and the GPU rule

This addendum belongs to a study on how exposure of evaluation data during continued pretraining changes the forecasting error
of time-series foundation models, and on how the effect of exposure spills over to similar series that were not exposed.
Registration osf.io/f8up7 holds the frozen designs of three additional data domains (USGS daily streamflow, GHCN-Daily maximum
temperature, AEMO wind generation). This addendum adds two things. It changes no estimand, pooling rule or reading rule of the
registered designs and of the analysis plan.

1. A prediction design for the two station domains (USGS, GHCN). Before any model is trained on a domain, the near-sibling
   spillover ratio of every model family and similarity stratum is predicted from gradients of the released model, and the
   predictions are registered. After training they are compared with the measured values under the rules fixed here.
2. An amendment of the GPU rule of the three domains: a session runs on an NVIDIA A100-SXM4-40GB or on an NVIDIA A100-SXM4-80GB
   (the registered designs name the 40 GB model only).

It also archives the exploratory test of the predictor on the Wikipedia domain that preceded the prediction design.

## Timeline (UTC)

- 2026-11-10T10:13:57: design of the Wikipedia test frozen (protocol/gradpred_wiki_design_v01.json, SHA-256
  a180cd880e3679aa18866b42a65f15cf0002a197c6c0c1280ddde765c872f136), before any emulated forecast existed. The training results of the Wikipedia domain were already
  known, so this test is exploratory; the design says so.
- 2026-11-10T11:07 to 2026-11-10T12:23: emulation session of three model families under the frozen design. A session of the fourth
  family (TiRex) stopped at its third world on a stopping rule of the design: the gradient of a policy batch composed from
  one-series gradients differed from the gradient of the actual batch by more than 1%. Its completed worlds are not used.
- 2026-11-10T12:29:26: amendment A of that design frozen (protocol/gradpred_wiki_design_v01_amendment_a.json, SHA-256
  3da85dd5a17654c107c747940fe0149deb328225f682a6fe4c801bbd679a824a), before any job of the amended sessions and before any emulated
  forecast was scored: for TiRex the gradient of every policy batch is taken from the actual batch. The two criteria were not changed.
- 2026-11-10T13:19 to 2026-11-10T16:08: the two amended TiRex sessions. All sessions ran on an NVIDIA A100-SXM4-40GB.
- 2026-11-10T16:13:04: the frozen analysis was run once. Over the 16 cells (4 similarity strata x 4 model families) the Spearman
  rank correlation between predicted and measured spillover ratios is 0.979 (criterion: at least 0.6); of the
  6 cells whose measured 95% interval excludes 0, 6 have a predicted value within a factor of two of the measured
  one (ratios 0.81 to 1.47; criterion: at least two thirds). Result: evidence/gradpred_wiki_v01/analysis_v01a/RESULT.json.
- 2026-11-11T07:20:09: prediction design of the station domains and GPU amendment frozen
  (protocol/gradpred_domain_prediction_freeze_record_v01.json; design SHA-256 74424c9e7ca45edb4ab53ee0f59f0f0d3aad18fcdbdfb16fb73ba20295f3a39c;
  amendment SHA-256 10e8c7075f42c97f537362ec62f7e3731ba9e31cf94e563fabc648e89be1e2bc). No formal data of the station domains existed;
  their formal acquisition starts on 2026-11-20 (Australia/Perth). The formal acquisition of the wind domain was run, and its
  eight worlds were built, on 2026-11-11 between the drafting and this freeze; none of these
  files was read for the design or the amendment. No wind runs design existed, and under the frozen wind design no model
  forecast of the wind worlds is generated before one is frozen. Wind is a non-blind supplementary domain.

## The predictor

Every gradient is taken at the parameters of the released model, in evaluation mode; no optimizer step is applied to the model.
For every world and training step, the gradient of the actual training batch of every exposure policy is taken. The training
recipe of the run design (96 steps, AdamW, gradient clipping, linear decay of the learning rate) is replayed on these gradients.
The emulated model is the released model plus the resulting displacement; its forecasts are scored with the scorer and the pooling
of the frozen analysis. No measured loss, forecast or spillover value of a trained model enters the emulation.

## Order, and how the predictions are fixed before training

Formal acquisition; worlds; run design and analysis plan of the domain frozen; emulation sessions; prediction archive written and
hashed; archive manifests registered on OSF; training bundle built (the manifests are among its files, so the bundle hash that
every training session records commits to them); training. No training session of a station domain starts before its prediction
archive is complete and its manifest is registered, and no export of a training session is opened before that registration.

The design of the Wikipedia test names "the second OSF addendum" as the place where the predictions are archived. The predictions
do not exist yet: this addendum registers the rules. The archive manifests, with the predicted values and the reference values,
are registered separately before the first training session.

## The comparison rules in brief

The authoritative text is protocol/gradpred_domain_prediction_design_v01.json; PREDICTION_RULES_v01.md prints its entries
unchanged; scripts/gradpred_domain_criteria_v01.py holds the rules as functions, with tests.

- Cells: per domain, 4 similarity strata x 4 model families. Primary quantity: lambda_sib, the pooled spillover to the sibling of an
  exposed series divided by the pooled exposure effect (half-saturation policies, scaled MAE), as in the frozen analysis.
- A family is complete when its four cells have a measured value with interval and a predicted value. A domain with fewer than
  three complete families is "not evaluable".
- rho: Spearman rank correlation of predicted and measured point estimates over the cells. n: number of cells whose measured 95%
  interval excludes 0. m: number of those with predicted / measured in [0.5, 2]. S: stability of the measured ranking, the median
  rank correlation of the measured point estimates with their own bootstrap draws; stable when S >= 0.8.
- Statement of a domain: "close agreement" when rho >= 0.8, n >= 4 and 5m >= 4n; otherwise "consistent" when rho >= 0.6, n >= 3
  and 3m >= 2n; otherwise "not confirmed" when a criterion fails (n >= 3 and 3m < 2n, or rho < 0.6 while the measured ranking
  is stable); otherwise "not informative".
- Both levels can be reached with stratum information alone. A separate comparison therefore sets the mean absolute error of the
  emulation against four references: the Wikipedia value of the same cell (R1), the Wikipedia mean of the stratum (R2), a line on
  pair similarity fitted on Wikipedia (R3), and the stratum mean of the emulated values (R4). "Closer than the references" is
  claimed only when the difference is positive with a bootstrap interval above 0 for each of R1, R2 and R3; "family-specific
  information" only when this holds for R4. Otherwise the numbers are reported without a claim.
- No p-values. The secondary quantities (tau, sigma_sib and others) are reported without a criterion.

## What is known from Wikipedia, and the limits

These figures are exploratory: the Wikipedia results were known when the rules were written
(evidence/gradpred_wiki_v01/criteria_exploration_v01/RESULT.json).

- Under the rules of this design the Wikipedia comparison reads "close agreement" (rho 0.979, n = 6, m = 6, S = 0.912).
- The emulation is computed on the worlds on which the models are then trained. The measured cells of the two halves of the
  Wikipedia worlds have a rank correlation of 0.21, so much of the variation between cells belongs to the particular worlds, and
  the emulation shares it. Agreement shows that the exposure effects of this recipe follow, to first order, from gradients of the
  released model on the planned batches; it does not show that a pattern of the population of worlds is predicted.
- The stratum means of the emulated values (no family information) also read "close agreement" on Wikipedia. Against that reference
  (R4) the difference in mean absolute error is 0.017 with interval -0.003 to 0.039: the family-specific part was not
  established on Wikipedia by the rule above.
- When the 16 Wikipedia worlds are resampled 2000 times, the statements "close agreement" / "consistent" / "not confirmed" /
  "not informative" occur 1961 / 37 / 2 / 0 times for the emulation recomputed on the resampled worlds,
  1118 / 161 / 721 / 0 for the emulated values kept fixed, and 0 / 5 / 1992 / 3 for the emulated values in random order.
- On Wikipedia the emulated forecast changes were larger than the trained ones, and the predicted exposure effect of one family
  (Chronos-2) was 1.39 times the measured one; the agreement tested is that of the ratio lambda_sib (design: limits).

## The GPU amendment in brief

Every session of the station domains and of the wind domain runs on an NVIDIA A100-SXM4-40GB or an NVIDIA A100-SXM4-80GB. A session uses one GPU model (one Colab runtime); the model and the driver are recorded in every job record; the notebook stops when a job reports another GPU than the one checked at the start of the session. The sessions of one family and domain may run on different models of the two.

Reason: the 40 GB model was often not available when sessions were started. The amendment concerns the GPU model only and uses no
data. No design item requires equal numbers across sessions; every estimand is a contrast between models trained in the same
session on the same world. Bit-identical results on the two models are neither assumed nor required. The Wikipedia sessions ran on
the 40 GB model only. The amendment is implemented in the run scripts before the run design of the domains is frozen.

## Status of other files

The run design and the analysis plan of the station domains are still drafts (registration osf.io/f8up7 and its first addendum hold
them); they are frozen after the formal worlds exist. The scripts that build the formal emulation sessions, score the emulated
forecasts and compare them with the measured values are written after this addendum; each is frozen before it is used, and the
hashes of the scoring and comparison scripts are part of the registered archive manifests. The rules they implement are fixed here.

## Contents

- README.md: this file.
- PREDICTION_RULES_v01.md: the entries of the prediction design, printed unchanged.
- files/protocol/: the prediction design, its freeze record and the GPU amendment; the design of the Wikipedia test, its freeze
  record and amendment A; the design and analysis plan of the Wikipedia main grid that these records pin.
- files/scripts/: the emulation code, the runners, the decision functions, the analysis of the Wikipedia test, the exploration, the
  tests, the notebook builders, and the execution code of the main grid that the emulation imports.
- files/evidence/: the result of the Wikipedia test (RESULT.json, CELLS.csv, run log) and the exploration result.
- files/dist/, files/dist_rehearsal/: manifests of the session bundles.
- NOT_INCLUDED.json: 6 files that the freeze records name and that are not in this archive, with their SHA-256 and the reason.
- MANIFEST.json: SHA-256 of every other file in this archive (46 files).

The freeze records list what was tested, what was checked outside the test suites, what was not tested, and any review made before
the freeze. Every file here can be checked against MANIFEST.json and against those records.
