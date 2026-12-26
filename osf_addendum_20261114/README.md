# Fourth addendum to registration osf.io/f8up7: predictions of the language-model module, archived before training

The designs, the reading rules and the code of the formal run of the language-model module were frozen on 2026-11-13T01:49:59.435486+00:00 UTC and registered with the third addendum (https://osf.io/gfn5z, 2026-11-13T04:08:09 UTC). Since then the formal pool was acquired, the worlds were built, and the six gradient-emulation sessions were run, verified and analysed. The predictions were archived on 2026-11-14T04:26:18.378450+00:00 UTC. At that time no training session of the formal run had been run, and no training record, training result or training bundle existed. This archive holds the archive manifest of the predictions, the reference predictions, the analysis of the emulation sessions, the verification records of the six sessions, the two pins of the formal data and the manifest of the emulation bundle.

## What is fixed here

- Archive manifest of the predictions: `evidence/llm_module_v01/formal/predictions/ARCHIVE_MANIFEST.json`, SHA-256 `66f49fb0eb68515709ab598e598fe304f82ae6457d53e748f3e80c236b9e1cfd`. It lists the SHA-256 of the files below and of the scripts.
- Reference predictions: `evidence/llm_module_v01/formal/predictions/REFERENCES.json`, SHA-256 `262354b7f3bfdaf38795f1fdbe18d3d9a51209f2b1564bdf676e066a0a917ac4`.
- Formal design (unchanged): `protocol/llm_module_formal_design_v01.json`, SHA-256 `7c630ca4569ffa6496afd274d98af6ce1d5ca89b35572d31f676516859e93ab8`.
- Worlds manifest: SHA-256 `d8710a98c9dd71b235ff6ffad4d416c1fa94ad165ce1ec0f66c1580138e1ebd6`.
- Scripts: the 6 scripts named by the archive manifest have the SHA-256 of the freeze record of the third addendum.

## Formal data

- Acquisition pin `protocol/llm_module_formal_acquisition_pin_v01.json` (2026-11-13T16:06:42.386854+00:00 UTC): 1024 accepted pairs; background pages 1536 (en) and 1536 (de).
- Worlds pin `protocol/llm_module_formal_worlds_pin_v01.json` (2026-11-13T16:11:30.276171+00:00 UTC): 16 worlds; cuts of the four similarity strata at 0.5132, 0.6064, 0.7215.
- Mean target coverage of the four strata in the formal worlds: 0.4415, 0.5654, 0.6576, 0.8081 (pilot: 0.4395, 0.5693, 0.6617, 0.8036).

## Emulation sessions

All six sessions used the bundle `pretraining_exposure_llm_formal_emulation_v01.zip` (SHA-256 `905266116cf47c5589f8d836f6350b196e87d7cac114578c10895a94e4939f29`) and were verified by the frozen verifier. A session of half a holds worlds 01 to 08, a session of half b worlds 09 to 16. The first emulation job of a session is run twice; a session of half b also repeats the first job of half a.

| session | run | GPU | jobs finished | non-finite jobs | repeated jobs | median seconds per job | peak GPU memory (GiB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| qwen3_17b_emu_a | llm_formal_qwen3_17b_emu_a_v01_20261113T170601_260614Z | NVIDIA A100-SXM4-40GB | 74 of 74 | 0 | identical (1) | 109 | 35.93 |
| qwen3_17b_emu_b | llm_formal_qwen3_17b_emu_b_v01_20261113T170430_006594Z | NVIDIA A100-SXM4-40GB | 75 of 75 | 0 | identical (2) | 110 | 35.89 |
| eurollm_17b_emu_a | llm_formal_eurollm_17b_emu_a_v01_20261113T171324_019881Z | NVIDIA A100-SXM4-40GB | 74 of 74 | 0 | identical (1) | 84 | 33.84 |
| eurollm_17b_emu_b | llm_formal_eurollm_17b_emu_b_v01_20261113T171114_074154Z | NVIDIA A100-SXM4-40GB | 75 of 75 | 0 | identical (2) | 83 | 33.88 |
| granite4_1b_emu_a | llm_formal_granite4_1b_emu_a_v01_20261114T000229_289676Z | NVIDIA A100-SXM4-40GB | 74 of 74 | 0 | identical (1) | 103 | 34.10 |
| granite4_1b_emu_b | llm_formal_granite4_1b_emu_b_v01_20261114T000239_761659Z | NVIDIA A100-SXM4-40GB | 75 of 75 | 0 | identical (2) | 103 | 34.17 |

## Predictions

12 cells: family x similarity stratum (stratum_0 to stratum_3); the quantity is lambda_sib pooled at half saturation (half_pooled), primary loss. Values of the archive manifest:

| family | stratum_0 | stratum_1 | stratum_2 | stratum_3 |
| --- | --- | --- | --- | --- |
| qwen3_17b | 0.0147 | 0.0255 | 0.0628 | 0.1563 |
| eurollm_17b | 0.0234 | 0.0516 | 0.0729 | 0.1949 |
| granite4_1b | 0.0178 | 0.0332 | 0.0471 | 0.1396 |

Reference predictions (predictions that use no gradient, named R1, R2, R3 as in the criteria module (they are not the reading rules R1 to R3); computed and archived with the predictions, before any training session):

R1: the pilot lambda_sib at Q of the same family and stratum (evidence/llm_module_v01/pilot/analysis/<family>/RESULT.json)

| family | stratum_0 | stratum_1 | stratum_2 | stratum_3 |
| --- | --- | --- | --- | --- |
| qwen3_17b | 0.0206 | 0.0456 | 0.0444 | 0.1199 |
| eurollm_17b | 0.0251 | 0.0386 | 0.0837 | 0.1327 |
| granite4_1b | 0.0239 | 0.0193 | 0.0526 | 0.1077 |

R2: the mean of R1 over the three families, per stratum

| family | stratum_0 | stratum_1 | stratum_2 | stratum_3 |
| --- | --- | --- | --- | --- |
| qwen3_17b | 0.0232 | 0.0345 | 0.0602 | 0.1201 |
| eurollm_17b | 0.0232 | 0.0345 | 0.0602 | 0.1201 |
| granite4_1b | 0.0232 | 0.0345 | 0.0602 | 0.1201 |

R3: per family the least-squares line of the four pilot values on the mean target coverage of the pilot strata, evaluated at the mean target coverage of the formal strata (inputs only)

| family | stratum_0 | stratum_1 | stratum_2 | stratum_3 |
| --- | --- | --- | --- | --- |
| qwen3_17b | 0.0121 | 0.0440 | 0.0677 | 0.1065 |
| eurollm_17b | 0.0154 | 0.0536 | 0.0821 | 0.1285 |
| granite4_1b | 0.0083 | 0.0381 | 0.0603 | 0.0965 |

## How the predictions are compared

- Criteria: the decision functions of the registered station prediction design, called unchanged: scripts/gradpred_domain_criteria_v01.py (evaluate, beyond_references, reference_statistics, paired_rho, family_assignments) (SHA-256 `58c98d4974105b746141e671426fd01e2aa4ba8784c305b5494d292298ff8cc3`; registered with the second addendum, https://osf.io/hkcs6).
  - inputs: over the cells of the complete families: rho = Spearman rank correlation of predicted and measured point estimates; n = number of cells whose measured interval excludes 0; m = those with predicted / measured in [0.5, 2]; S = stability of the measured ranking (median Spearman correlation of the measured points with their own draws)
  - close_agreement: rho >= 0.8 and n >= 4 and 5*m >= 4*n
  - consistent: otherwise, rho >= 0.6 and n >= 3 and 3*m >= 2*n
  - not_confirmed: otherwise, n >= 3 and 3*m < 2*n, or rho < 0.6 while the measured ranking is stable (S >= 0.8 and at least half of the draws usable)
  - not_informative: every remaining case
  - not_evaluable: fewer than three complete families; the cells are then described and nothing else is computed
- Measured and predicted cells: the quantity is lambda_sib pooled at half saturation (half_pooled), primary loss. Measured = the analysis of the training sessions. Predicted = the same analysis of the emulation sessions, recomputed over the world-and-policy records that are defined on the measured side (a non-finite training job removes the emulated record as well); the archived predictions are reported beside the recomputed ones
- Binding: an emulation job and the training job of the same family, world and policy must have used the same batches, world arrays, training seed and learning rate; the F evaluations of the two kinds of session must agree (relative L2 difference of the unit losses at most 0.01); the training bundle holds the archive manifest and every verified training run used that bundle
- The statement about the gradient emulation is reported beside the reading rules and does not enter them.

## Quantities of the reading rules on emulated models

The analysis of the emulation sessions is the analysis of the training sessions applied to emulated models, so its `RESULT.json` files also hold the quantities of the three reading rules. On emulated models they are predictions. The reading rules are read from the training sessions only.

| family | rule | quantity | point | 95% interval |
| --- | --- | --- | --- | --- |
| qwen3_17b | R1 | (sigma_sib - sigma_far) / tau at Q | 0.0741 | [0.0574, 0.0942] |
| qwen3_17b | R2 | Ghat / tau, half_pooled | 0.9461 | [0.9251, 0.9661] |
| qwen3_17b | R3 | lambda_sib at Q, stratum_3 minus stratum_0 | 0.1503 | [0.0997, 0.2149] |
| eurollm_17b | R1 | (sigma_sib - sigma_far) / tau at Q | 0.0813 | [0.0525, 0.1190] |
| eurollm_17b | R2 | Ghat / tau, half_pooled | 0.9082 | [0.8778, 0.9390] |
| eurollm_17b | R3 | lambda_sib at Q, stratum_3 minus stratum_0 | 0.2133 | [0.1116, 0.3590] |
| granite4_1b | R1 | (sigma_sib - sigma_far) / tau at Q | 0.0616 | [0.0477, 0.0759] |
| granite4_1b | R2 | Ghat / tau, half_pooled | 0.9589 | [0.9338, 0.9850] |
| granite4_1b | R3 | lambda_sib at Q, stratum_3 minus stratum_0 | 0.1031 | [0.0610, 0.1504] |

## Order from here

- The six emulation sessions are run, verified and analysed and the predictions are archived (REFERENCES.json, ARCHIVE_MANIFEST.json) before any training session; the archive manifest is registered on OSF and goes into the training bundle; before that registration no training session is run.
- The training bundle is built after this registration and holds the archive manifest; the comparison refuses a training run that used another bundle.

## What this addendum does not change

No design, reading rule, analysis or script is changed. The estimands, the pooling and the reading rules are those registered with the third addendum.

## Files

17 files under `files/`, listed with their SHA-256 in `MANIFEST.json`. `NOT_INCLUDED.json` lists 11 files that the included files name and that are not in the archive, with their SHA-256 and the reason.
