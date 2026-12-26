> Public redacted version (2026-12-23). The original `osf_addendum_20261111/PREDICTION_RULES_v01.md` (SHA-256 1e3623c30c9c1dae473f2668ba60b9f74fe230ab2f92fa4a056f640bd8644bfb) is pinned by `osf_addendum_20261111/MANIFEST.json` and is not part of this release. Internal remarks are removed. No rule, number or conclusion is changed.

# Prediction rules of the station domains, printed from the frozen design

Source: protocol/gradpred_domain_prediction_design_v01.json (SHA-256 74424c9e7ca45edb4ab53ee0f59f0f0d3aad18fcdbdfb16fb73ba20295f3a39c). Every entry below is printed unchanged from the JSON; the JSON is the authoritative text.

## Question and role

**/question**

Can the near-sibling spillover ratio of a continued-training run be predicted, before the run, from gradients of the released model on the planned training batches?

**/role**

Confirmatory test of the frozen-gradient predictor on the two station domains (USGS daily streamflow, GHCN-Daily TMAX), following gate G0 of protocol/NMI_UPGRADE_PLAN_v01.md. G0 was passed on the Wikipedia domain on 2026-11-11 (exploratory: evidence/gradpred_wiki_v01/analysis_v01a/RESULT.json). This design is written before any formal data of the station domains exist (formal acquisition from 2026-11-20) and is frozen and registered before that date. It adds no estimand, pooling rule or reading rule to the registered domain designs and analysis plan; it adds predictions made before training and the rules for comparing them with the measured values. The wind domain is non-blind and supplementary.

## Predictor

**/predictor/definition**

Every gradient is taken at the parameters of the released model, in evaluation mode, in FP32; no optimizer step is applied to the model. Per world and training step, the gradient of the actual batch of every policy (the control batch with the exposed probe slots holding the true pre windows of their units) is taken once per distinct set of exposed slots, with the eight series of the batch evaluated together as in training. The recipe of the domain run design is replayed on each policy's 96 gradients; the emulated model is the released model plus the resulting displacement; its forecasts are those of the family's official forecasting interface on the 64 units and three periods of the world.

**/predictor/not_modelled**

- the change of the gradients along the training trajectory
- training-mode behaviour such as dropout (Chronos-2 trains with dropout 0.1)
- rounding of every update into the float32 parameters

**/predictor/uses_no_outcome**

no measured loss, forecast or spillover value of any trained model enters the emulation; no training log of the domain exists when it runs

## Order

**/order/steps**

- formal acquisition of the station domains under their frozen designs
- worlds built by the frozen world builder
- domain run design and domain analysis plan frozen (input pins filled)
- emulation sessions of the station domains (this design)
- prediction archive of each domain written and hashed (archive)
- the archive manifests registered on OSF (deposit)
- training bundle built; training sessions

**/order/rules**

- no training session of a station domain starts before the prediction archive of that domain is complete (completeness) and its manifest is registered
- the training bundle contains the archive manifest of every domain whose training sessions it holds: evidence/gradpred_domain_v01/usgs/ARCHIVE_MANIFEST.json and evidence/gradpred_domain_v01/ghcn/ARCHIVE_MANIFEST.json for the bundle of the two station domains (scripts/build_tpami_domain_colab_v01.py, one ZIP). The builder lists both paths among its files before it is frozen and cannot build without them; the bundle is therefore built after the emulation, not at the freeze of the run design. Every training session records the SHA-256 of the bundle, which commits to the manifests
- the registration on OSF precedes the first training session of the domain
- no export of a training session is opened before that registration

## Completeness of the predictions

**/completeness/required**

per domain, one passed emulation job for every family and every world of the worlds manifest

**/completeness/failures**

an emulation job that fails is reported with its error and may be run again, in the same session or in a new run. The emulation uses no outcome, and no outcome exists when it runs, so a repeated job cannot be informed by one. Every attempt, passed or failed, is kept and listed in the archive manifest with its status

**/completeness/choice**

the passed job with the earliest start time of a family and world enters the predictions; any later passed job of the same family and world is listed and not used

**/completeness/incomplete_family**

if a family cannot be emulated on every world of a domain, this is stated in the registered archive manifest before the training starts; its four cells are then not predicted (comparison.cells)

**/completeness/input_checks**

before the first GPU job of a domain the input checks of the runner (--check-inputs) are run on all its formal worlds

## Archive and deposit

**/archive/folder**

evidence/gradpred_domain_v01/<domain>/

**/archive/per_domain**

- the job folders of all emulation attempts (result.json; emulation.npz with the arrays F, C and the seven policies, float32; emulation_info.json)
- PREDICTIONS.json: the predicted quantities below, computed from the forecasts of the chosen jobs by the scorer and the pooling of the frozen domain analysis
- REFERENCES.json: the reference predictions R1, R2 and R3 below, with the mean pair similarity of the domain strata
- ARCHIVE_MANIFEST.json: the SHA-256 of every file above, of the prediction scoring script and of the comparison script, of this design and of the worlds manifest of the domain; the list of attempts with their status; the chosen jobs

**/archive/deposit/what**

ARCHIVE_MANIFEST.json, PREDICTIONS.json and REFERENCES.json of the domain

**/archive/deposit/how**

an OSF registration (OSF Registries) made by the author before the first training session of the domain; it names the earlier registrations of this study. A registration keeps a frozen, time-stamped copy of its files; files in the storage of an OSF project can be replaced and are not relied on

**/archive/deposit/arrays**

the forecast arrays stay with the project evidence and are released with the paper; their hashes are in the registered manifest

**/archive/deposit/also**

the manifests are files of the training bundle (order.rules)

## Predicted quantities

**/predicted_quantities/primary**

lambda_sib = pooled sigma_sib / pooled tau, scaled MAE, policies Z, Z_complement and R pooled (half_pooled), batch set all, one value per similarity stratum (stratum_0..stratum_3) and family: 16 cells per domain

**/predicted_quantities/secondary**

- tau and sigma_sib per cell
- lambda_sib, lambda_far and the recovery fraction of the group comparison per policy group (Q, L, S, T, half_pooled), overall scope
- (sigma_sib - sigma_far)/tau at Q, overall scope (the quantity of the registered replication rule)

**/predicted_quantities/scoring**

emulated policies against the emulated control, base forecasts of the emulation job; the same functions as for the trained forecasts

**/predicted_quantities/no_criterion_for_secondary**

the criteria below concern the primary quantity only; the secondary quantities are reported (limits)

## Comparison with the measured values

**/comparison/measured**

pooled.scaled_mae.half_pooled.stratum_<k>.all.quantities.lambda_sib (point estimate and 95% world-bootstrap interval) of evidence/tpami_domain_v01/<domain>/<family>/RESULT.json, the output of the frozen domain analysis; the measured values are taken as they are

**/comparison/same_records**

The frozen analysis leaves out the record of a world and policy whose training job ended non-finite (records_excluded_nonfinite) and pools every quantity over the records in which it is defined. The predicted value of a cell is pooled over exactly the world-and-policy records, quantity by quantity, that enter the measured value, with the pooling functions and the bootstrap index of the frozen domain analysis. When nothing is left out the recomputed predictions must equal PREDICTIONS.json; otherwise the deposited and the recomputed values are both reported and the recomputed values enter the criteria

**/comparison/binding**

- the worlds manifest, the evaluation arrays and, per policy, the batch digest recorded by every chosen emulation job must equal the worlds manifest of the frozen domain analysis, the evaluation pin of the world and the digest of the intended_batches recorded by the training job of the same family, world and policy
- the base forecast of the emulation job (array F) and the base forecast of the training session for the same family and world must agree: relative L2 difference at most 0.01, the tolerance of the Wikipedia analysis (observed there: identical for three families, 3.9e-07 for Chronos-2)
- a violation stops the comparison of the domain and is reported; nothing is compared before it is explained

**/comparison/cells**

a cell (family, stratum) is defined when its measured point estimate and interval and its predicted point estimate are finite numbers. A family is complete when its four cells are defined. The criteria use the cells of the complete families

**/comparison/evaluable**

a domain with at least three complete families (12 or 16 cells) is evaluable; otherwise its statement is 'not evaluable' and the defined cells are described

## Statement of a domain

**/comparison/criteria/unit**

one domain: the cells of its complete families

**/comparison/criteria/rho**

Spearman rank correlation (average ranks for ties) between predicted and measured point estimates over the cells; when one side is constant rho is undefined and counts as below every threshold

**/comparison/criteria/n**

the number of informative cells: cells whose measured 95% interval excludes 0 (lower bound > 0 or upper bound < 0)

**/comparison/criteria/m**

the number of informative cells with predicted / measured in [0.5, 2]

**/comparison/criteria/S**

stability of the measured ranking: per draw of the domain bootstrap in which every cell has a finite measured value, the Spearman rank correlation between the measured point estimates and the measured values of the draw; S is the median over these draws. The measured ranking is stable when S >= 0.8 and at least half of the draws are used. On Wikipedia S = 0.912

**/comparison/criteria/statement/close_agreement**

rho >= 0.8 and n >= 4 and 5*m >= 4*n

**/comparison/criteria/statement/consistent**

otherwise, when rho >= 0.6 and n >= 3 and 3*m >= 2*n

**/comparison/criteria/statement/not_confirmed**

otherwise, when a criterion fails: n >= 3 and 3*m < 2*n, or rho < 0.6 while the measured ranking is stable

**/comparison/criteria/statement/not_informative**

in every remaining case: fewer than three informative cells, or rho < 0.6 while the measured ranking is not stable, with no failed criterion. The two criteria are then reported separately and no agreement is claimed

**/comparison/criteria/integers**

the shares are tested with integers (3*m >= 2*n for two thirds, 5*m >= 4*n for four fifths)

**/comparison/criteria/changed_after_g0**

G0 on Wikipedia used rho >= 0.6 and m/n >= 2/3 with n >= 1. Added here, before any station-domain data exist: the second level, at least three (four) informative cells, and the outcomes 'not informative' and 'not evaluable'. With the rules of this design the Wikipedia comparison reads 'close agreement' (rho 0.979, n = 6, m = 6)

**/comparison/criteria/no_p_values**

True

## Comparison with the reference predictions

**/comparison/beyond_references/why**

Both levels can be reached with stratum information alone: on Wikipedia the stratum means of the emulated values, and the emulated values with the family labels permuted in every one of the 24 ways, reach at least 'consistent'. Whether the gradients add information is therefore a separate comparison.

**/comparison/beyond_references/error**

MAE: the mean absolute difference between predicted and measured point estimates over the cells used in the criteria

**/comparison/beyond_references/compared_with**

- R1
- R2
- R3 (fixed before the domain data exist)
- R4: per stratum, the mean of the emulated values over the complete families (the emulation without its family information)

**/comparison/beyond_references/difference**

D_X = MAE(X) - MAE(emulation) for X in R1, R2, R3, R4

**/comparison/beyond_references/interval**

per draw of the domain bootstrap the measured and the emulated cell values are recomputed from the drawn worlds, R4 from the emulated values of the draw; R1, R2 and R3 stay fixed; the 2.5% and 97.5% quantiles of D_X over the draws in which every cell is finite on both sides (their number is reported); a claim needs at least half of the draws to be usable

**/comparison/beyond_references/statement/closer_than_the_references**

claimed for a domain only when D_X > 0 and its interval excludes 0 for each of R1, R2 and R3

**/comparison/beyond_references/statement/family_specific_information**

claimed for a domain only when D_R4 > 0 and its interval excludes 0

**/comparison/beyond_references/statement/otherwise**

the differences and intervals are reported without a claim

**/comparison/beyond_references/wikipedia**

exploratory (exploration below). With the measured stratum means as the fixed reference (in-sample, which favours the reference): D = 0.017, interval 0.008 to 0.103. Against R4: D = 0.017, interval -0.003 to 0.039, so on Wikipedia the family-specific part was not established by this rule. Among the 24 assignments of the emulated family profiles to the families the true one has the smallest MAE (0.033; median of the assignments 0.079)

## Reference predictions

**/comparison/references/purpose**

Predictions that use no gradient, fixed before the domain data exist. They are reported beside the emulation under the same statistics (rho, n, m, MAE) and enter beyond_references; they are not part of the statement of the criteria.

**/comparison/references/R1_wikipedia_same_cell/rule**

the measured Wikipedia lambda_sib of the same family and stratum

**/comparison/references/R2_wikipedia_stratum_mean/rule**

the mean over the four families of the measured Wikipedia lambda_sib of the stratum

**/comparison/references/R3_similarity_line/rule**

per family, the least-squares line of the four Wikipedia lambda_sib values (R1) on the mean pair similarity of the four Wikipedia strata, evaluated at the mean pair similarity of the domain stratum; no clipping

**/comparison/references/R3_similarity_line/range**

the Wikipedia strata span 0.18 to 0.58; outside this range the line is extrapolated without clipping and gives negative values at low similarity (below 0.21 for chronos2, 0.20 for timesfm25, 0.10 for moirai2, 0.18 for tirex)

## Descriptive comparisons

**/comparison/descriptive**

- the paired interval of rho: per draw of the domain bootstrap, the Spearman correlation between the emulated and the measured cell values recomputed from the drawn worlds (Wikipedia, exploratory: median 0.962, 2.5% and 97.5% quantiles 0.879 and 0.988)
- predicted and measured values of the secondary quantities with intervals and their paired difference
- unit level and forecast level agreement as in G0
- step 0 of the control against the training log (possible only after training)
- gradient alignment of sibling pairs by stratum
- the MAE of the emulated values under the 24 assignments of the family profiles to the families

## Wind domain

**/wind**

the same procedure before any wind training, reported as supplementary and non-confirmatory; wind is not part of any statement above. Its emulation sessions are run by a separate runner file written when the wind run design exists; the runner frozen with this design is not changed

## What was known

**/known_when_written**

The Wikipedia main-grid results and the G0 comparison (measured and emulated) are known. No formal station-domain data exist. The 2020 rehearsal worlds of both station domains exist; one rehearsal training session (Moirai-2, GHCN, test mode with two training steps per job) was verified for integrity and, according to the project records, not scored. On 2026-11-11 two rehearsal emulation sessions were run for engineering (check_ghcn and check_usgs: the first 2020 rehearsal world of each station domain, four families, the full emulation in the runner test mode, NVIDIA A100-SXM4-40GB): the eight jobs passed; their job records were read (status, timings, memory, diagnostics); their forecasts were not downloaded, decoded or scored. On 2026-11-11 an independent review of this design and of the runner examined the criteria on the Wikipedia cells (measured and emulated values and their bootstrap draws); the Wikipedia figures quoted under comparison and limits were then computed with scripts/explore_gradpred_domain_criteria_v01.py (comparison.exploration). They are exploratory. No outcome of a station domain exists. On 2026-11-11, between the drafting and the freeze of this design, the formal acquisition of the wind domain was run after AEMO had published its 2026-10 archive (none of its files was read for this design). Under the frozen wind design no wind prediction is generated before a wind runs design is frozen; no wind runs design was in the project folder at this freeze.

## Deviations

**/deviations**

any deviation from this design is reported with its date and reason; a changed predictor would be a new, post hoc design

## Limits

**/limits**

- The emulation is computed on the worlds on which the models are then trained, from their planned training batches. Agreement shows that the exposure effects of this recipe (96 steps at small learning rates) follow, to first order, from gradients of the released model; it does not show that spillover can be predicted without the exposed data, nor that the same holds for longer or stronger training.
- The measured cell values of one set of worlds differ from those of another: on Wikipedia the 16 cells of the two halves of the worlds (8 worlds each) have a Spearman correlation of 0.21, and fixed predictions taken from one half miss the other half (MAE 0.20). The emulation shares the worlds with the measurement, so its agreement includes this world-specific part; the references do not use the domain worlds (R1, R2) or use only their similarity (R3). A smaller error of the emulation than of the references shows the value of the gradient information on these worlds; it does not show that a pattern of the population of worlds is predicted better.
- The two levels of the statement can be reached with stratum information alone (comparison.beyond_references); information beyond the stratum and the family is claimed only under the separate rule given there.
- The agreement tested is that of the ratio lambda_sib per cell. On Wikipedia the emulated forecast changes were larger than the trained ones (ratio of norms, control against base and half-saturation policies against control: 1.04 to 1.11 for TimesFM-2.5 and 1.36 to 1.84 for the other three families, up to 2.67 for a sparse policy; cosine of the half-saturation changes 0.78 to 0.89 for these three); at half saturation, over all strata, the predicted tau of Chronos-2 was 1.39 times the measured one (0.94 to 0.98 for the other families) and the predicted sigma_sib was 1.20 times the measured one for Moirai-2 and 0.79 times for TiRex. No criterion is attached to tau or sigma_sib.
- Twelve or sixteen cells per domain, all from the same worlds; cells whose measured interval includes 0 carry no information about calibration. The Wikipedia comparison that preceded this design is exploratory.
