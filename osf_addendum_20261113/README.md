# Third addendum to registration osf.io/f8up7: the language-model module (formal run)

Frozen on 2026-11-13T01:49:59.435486+00:00 UTC, before any article of the formal window was requested. This archive holds the three frozen designs of the formal run, their freeze record, the code with its tests, and the pilot material that the designs rest on.

## What is fixed here

- Formal design: `protocol/llm_module_formal_design_v01.json`, SHA-256 `7c630ca4569ffa6496afd274d98af6ce1d5ca89b35572d31f676516859e93ab8`
- Acquisition design: `protocol/llm_module_formal_acquisition_design_v01.json`, SHA-256 `0f93deb19186d224ef9b679199175a09c0407583e6de697e97a639af5315fb7f`
- Worlds design: `protocol/llm_module_formal_worlds_design_v01.json`, SHA-256 `253d16de0b7c44f45b35631897137d3c0065b2321bd2f57786bdc60afcf7f5a4`
- Freeze record: `protocol/llm_module_formal_freeze_record_v01.json`, SHA-256 `948e7755c0e753d7b1e80d9c328d2571e19cc08ca97bad8c929f2f384900b181`; it lists the SHA-256 of every script.

## Question

Formal run of the language-model module: whether sibling spillover exists in language models, whether it rises with the similarity of the two language versions, and whether the between-group comparison undercounts the exposure effect; with predictions from gradients at the released weights archived and registered before any training.

## State at the freeze

- Formal data: not started: no page of the formal window was requested; formal worlds: not built; sessions: none.
- Pilot (articles created in 2025, a separate pool): decision gate G1 passed = True (`evidence/llm_module_v01/pilot/analysis/G1_RESULT.json`). The pilot decided whether the formal run is made and fixed the learning rates; its values also serve as reference predictions.
- Learning rates, selected by the rule frozen in the pilot design over seven values on two pilot worlds (`evidence/llm_module_v01/lr_extension/SELECTION.json`): qwen3_17b 1e-07, eurollm_17b 1e-07, granite4_1b 3e-08.
- Engineering rehearsals, not evidence: the gradient emulation on background fragments of a pilot world, and the formal runner on the first pilot world with the control policy only (`evidence/llm_module_v01/formal_rehearsal/summary_v01.json`: qwen3_17b passed, eurollm_17b passed, granite4_1b passed). No exposure effect can be formed from them.

## Data

- Pool: Wikipedia articles whose German and English versions were both created inside the window 2026-01-01T00:00:00Z to 2026-11-10T11:09:00Z; the acquisition stops at 1024 accepted pairs and 1536 background pages per language.
- Worlds: W (16 when 1,024 pairs were accepted); fewer accepted pairs give fewer worlds by the rule of the worlds design, and the run needs at least eight. Each world has 64 evaluation units (32 pairs of language versions in four similarity strata).
- Policies: C, Z, Z_complement, R, Q, L, S, T (control C; saturation from 1/32 to 1/2).

## Models and training

- qwen3_17b: Qwen/Qwen3-1.7B-Base at revision ea980cb0a6c2ae4b936e82123acc929f1cec04c1, learning rate 1e-07
- eurollm_17b: utter-project/EuroLLM-1.7B at revision c730cd9b616799ace3c65e927d63191446f59374, learning rate 1e-07
- granite4_1b: ibm-granite/granite-4.0-1b-base at revision 649d9472fd3bcf45920f13e6e1dcf7bab32ec40e, learning rate 3e-08
- Recipe: 96 steps, batch size 8, AdamW non-fused, foreach=False, linear decay to 0 over 96 steps, no warm-up, fp32; a fresh model per training.

## Confirmatory reading rules

confirmatory; read for each family from its training result, primary loss.

- **R1, sibling spillover**: (sigma_sib - sigma_far) / tau at policy Q, overall; passes when the lower end of the 95% interval is above 0.
- **R2, audit bias**: Ghat / tau pooled at half saturation (half_pooled), overall; passes when the upper end of the 95% interval is below 1.
- **R3, spillover rises with similarity**: lambda_sib at policy Q, stratum_3 minus stratum_0; the difference is recomputed in every draw; passes when the lower end of the 95% interval is above 0.
- A rule passes only when its interval is defined and no bootstrap draw was dropped. Conclusion of the module: per rule the number of families that pass: 'all 3 families reproduce', 'k of 3 families reproduce' or 'no family reproduces'; a family without a training result is 'undetermined' and does not count as passing.
- Stated before the run: in the pilot at Q, Ghat / tau was 0.97 [0.91, 1.04], 0.99 [0.90, 1.08] and 1.01 [0.85, 1.22], and sigma_X / tau was 0.025, 0.030 and 0.024 (exploratory, evidence/llm_module_v01/pilot/exploratory/recovery_at_Q_v01.json): the undercount of the between-group comparison is a few percent, and R2 may stay undecided; the rules are not changed for that reason.

## Analysis

- the quantities of the frozen scorer of the main grid (scripts/score_tpami_wiki_v01.py, first period only): tau, sigma_X, sigma_sib, sigma_far, DE = tau - sigma_X, I, Ghat; the control is policy C of the same world; under Z, Z_complement and R every unexposed unit has an exposed sibling, so that sigma_far is not defined there
- Pooling: the functions of the frozen main analysis (scripts/analyze_tpami_main_wiki_v01.py; protocol/tpami_analysis_plan_v01.json), called with the worlds, quantities and ratios of this module: ratios of means over the worlds; the four strata weighted equally; T by its stratum rule; Z, Z_complement and R also pooled together (half_pooled); a record that is undefined (non-finite job) is left out and listed
- Intervals: world bootstrap: numpy default_rng(SeedSequence([master_seed, 40])).integers(0, W, (10000, W)); numpy.quantile [0.025, 0.975]; no p-values
- Losses: the primary loss (loss_target) decides the rules; loss_all and loss_target_per_char are reported in the same tables
- Fixed bins: edges 0.5, 0.6, 0.7, 0.8 (five bins) of the target coverage: unit level, pooled over the worlds without stratum weights, recomputed in every draw; tau, sigma_sib and sigma_far per bin; the same bins are also computed with the second similarity measure of the worlds (the cosine between the two targets); reported, not part of the rules

## Gradient emulation: predictions made before training

- for a world and a policy: the released weights are loaded and are never updated; the batches of the policy and the training seed of the world are those of the training job; at each of the 96 steps the gradient of the training loss is taken at the released weights and clipped to norm 1.0, and AdamW with the settings of `training` and the learning-rate schedule of the family is applied to a displacement that starts at zero and receives this gradient; the emulated model is the released weights plus the final displacement, and it is evaluated on the 64 units exactly as a trained model
- Order: the six emulation sessions are run, verified and analysed and the predictions are archived (REFERENCES.json, ARCHIVE_MANIFEST.json) before any training session; the archive manifest is registered on OSF and goes into the training bundle; before that registration no training session is run
- Cells: 12 cells: family x similarity stratum (stratum_0 to stratum_3); the quantity is lambda_sib pooled at half saturation (half_pooled), primary loss. Measured = the analysis of the training sessions. Predicted = the same analysis of the emulation sessions, recomputed over the world-and-policy records that are defined on the measured side (a non-finite training job removes the emulated record as well); the archived predictions are reported beside the recomputed ones
- Criteria: the decision functions of the registered station prediction design, called unchanged: scripts/gradpred_domain_criteria_v01.py (evaluate, beyond_references, reference_statistics, paired_rho, family_assignments) (SHA-256 `58c98d4974105b746141e671426fd01e2aa4ba8784c305b5494d292298ff8cc3`; registered with the second addendum).
  - inputs: over the cells of the complete families: rho = Spearman rank correlation of predicted and measured point estimates; n = number of cells whose measured interval excludes 0; m = those with predicted / measured in [0.5, 2]; S = stability of the measured ranking (median Spearman correlation of the measured points with their own draws)
  - close_agreement: rho >= 0.8 and n >= 4 and 5*m >= 4*n
  - consistent: otherwise, rho >= 0.6 and n >= 3 and 3*m >= 2*n
  - not_confirmed: otherwise, n >= 3 and 3*m < 2*n, or rho < 0.6 while the measured ranking is stable (S >= 0.8 and at least half of the draws usable)
  - not_informative: every remaining case
  - not_evaluable: fewer than three complete families; the cells are then described and nothing else is computed
- Reference predictions: predictions that use no gradient, named R1, R2, R3 as in the criteria module (they are not the reading rules R1 to R3); computed and archived with the predictions, before any training session
- Binding: an emulation job and the training job of the same family, world and policy must have used the same batches, world arrays, training seed and learning rate; the F evaluations of the two kinds of session must agree (relative L2 difference of the unit losses at most 0.01); the training bundle holds the archive manifest and every verified training run used that bundle
- The statement about the gradient emulation is reported beside the reading rules and does not enter them.
- The archive manifest of the predictions is registered on OSF in a later addendum, before the first training session.

## Sessions

- <family>_emu_a, <family>_emu_b, <family>_train_a, <family>_train_b; part a = the first ceil(W / 2) worlds, part b = the others (W = 16: world_01..08 and world_09..16).
- Non-finite jobs: a job with a non-finite loss or gradient norm ends with the status nonfinite and the session continues; quantities that need it are undefined for that family and world
- Interrupted sessions: an interrupted session is not rerun: its Drive mirror is repacked (scripts/repack_llm_module_formal_mirror_v01.py) and verified as an incomplete run; a continuation (--resume-after <resume point> --part k) runs the gate, the first emu/train job of the session once more when the session had completed it (required identical to its first run) and the jobs after the resume point; the resume point is the last job of the job list that the session completed (the gate when it completed no other job); all parts are kept and verified
- GPU: one of the GPUs allowed by the pilot runner; one GPU model for all jobs of a session, its continuations included

## What this addendum does not change

No estimand, pooling rule or reading rule of the registered designs of the other domains and of the analysis plan is changed. The language-model module is an additional module with its own designs.

## Files

59 files under `files/`, listed with their SHA-256 in `MANIFEST.json`. `NOT_INCLUDED.json` lists 6 files that the designs name and that are not in the archive, with their SHA-256 and the reason.
