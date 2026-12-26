# Sixteenth addendum to registration https://osf.io/f8up7: predictions of E4 archived before any training session, amendment A of E4, and the wind domain

E4, registered with the fifteenth addendum, https://osf.io/sqxjg, repeats the formal run of the language-model module, registered with the third and fourth addenda, https://osf.io/gfn5z and https://osf.io/twqfg, with ten times the learning rate of each family: 1e-6 for Qwen3-1.7B-Base and EuroLLM-1.7B and 3e-7 for Granite-4.0-1B-base. Its six emulation sessions, two per family on worlds 1 to 8 and 9 to 16, ran after that registration on NVIDIA A100-SXM4-40GB with the registered emulation bundle and were verified with the frozen verifier. Every session is complete, no job is non-finite, the repeated job within each session is identical bit for bit, and in every family the job of part a repeated in part b is identical bit for bit. One session, qwen3_17b_emu_b, stopped after 71 of its 75 jobs when its runtime was ended. As the design prescribes, it was not rerun: its Drive mirror was repacked and verified as an incomplete run, and a continuation on the same GPU model ran the remaining jobs; the first job of the session, run once more in the continuation, was identical to its first run.

Earlier addenda: https://osf.io/dyg8e, https://osf.io/hkcs6, https://osf.io/gfn5z, https://osf.io/twqfg, https://osf.io/2pk5x, https://osf.io/fgmcu, https://osf.io/suy6g, https://osf.io/bm6k2, https://osf.io/btqaw, https://osf.io/2eqj4, https://osf.io/9e4ng, https://osf.io/y42m7, https://osf.io/5dcxg, https://osf.io/urhs2 and https://osf.io/sqxjg.

## What is fixed here

- Prediction archive: `evidence/llm_strength_v01/predictions/ARCHIVE_MANIFEST.json`, SHA-256 `8fcadce92b5dabcd27dba75e2038493e2b9a8c6cbe87c2ba9eabfdf8db3bd03e`, written on 2026-11-25T14:47:02.573691+00:00 UTC by the frozen `scripts/compare_llm_module_strength_predictions_v01.py archive`; the reference predictions `evidence/llm_strength_v01/predictions/REFERENCES.json`, SHA-256 `f5cda9bf0971c89bfe50c86225d835daed53393a429a1160b8ed90f53df90ff7`.
- Training bundle, built after the archive and holding its manifest: `dist/pretraining_exposure_llm_strength_training_v01.zip`, SHA-256 `61d83eabc86c0f259a62e7aaa1c04d2ce1030c680a6fb0ab80de0f413e02e4db`; its manifest `dist/llm_strength_training_bundle_manifest_v01.json`, SHA-256 `16393bcdf067797df54b5c9203eeb1098e9fb9c318b1dd5f3e63b573d677736a`, lists the six training notebooks (130 to 135) with their SHA-256.
- Amendment A of E4: `protocol/llm_module_strength_amendment_a_v01.json`, SHA-256 `122fb4b7242f9fb9a368d3973bc75a6e8a9d45cffb6db2316fdf0b2f5e5db37b`.
- Decision on the wind domain: `protocol/wind_domain_decision_v01.json`, SHA-256 `2fd7e6ce7398fb449afc2441ac90ca7b4c81666429c784a2d9cc6e8d0fe32f8b`.
- Unchanged: the design of E4, `protocol/llm_module_strength_design_v01.json`, SHA-256 `1e1fd82f57edb75c07932d212d223c3063a4527daaea264c0fab25edb5fd99df`, and its freeze record, SHA-256 `75377ae98ea68cd369822855a20f8ff180faa6f90f638589d1e9c90e4415dc2e`, registered with the fifteenth addendum; every file they pin was checked unchanged when this archive was built.

## Emulation sessions

All seven runs used the registered emulation bundle (SHA-256 `de4246765ddee727ed20d136934715cf3ff4296679d9882ee7df4e61c7785431`) on NVIDIA A100-SXM4-40GB and passed the frozen verifier. Each session a holds the gate, the F evaluations of worlds 1 to 8, the emulation of the eight policies on each world and one repeated job; each session b the same on worlds 9 to 16 plus the first emulation job of session a, repeated.

| Session | Run | Jobs | State | Export archive (SHA-256, first 16) | Verification record (SHA-256, first 16) |
|---|---|---|---|---|---|
| qwen3_17b_emu_a | llm_strength_qwen3_17b_emu_a_v01_20261125T042250_070545Z | 74 of 74 | complete | c91c763ed73cbd39 | 071c13b0838da790 |
| qwen3_17b_emu_b | llm_strength_qwen3_17b_emu_b_v01_20261125T045527_679090Z | 71 of 75 | interrupted, verified as incomplete | 712f4507316ef8e2 | 6502d2799a3cd81c |
| qwen3_17b_emu_b_r1 | llm_strength_qwen3_17b_emu_b_r1_v01_20261125T094819_799208Z | 6 of 6 | continuation, part 1 | 9facab4b59a0360d | 73dad39ac634f465 |
| eurollm_17b_emu_a | llm_strength_eurollm_17b_emu_a_v01_20261125T093826_683903Z | 74 of 74 | complete | 051d14646f9474f4 | 0217c449e1a53a75 |
| eurollm_17b_emu_b | llm_strength_eurollm_17b_emu_b_v01_20261125T051650_750795Z | 75 of 75 | complete | e673c08c642388e7 | 3dd2c60d6ec841d6 |
| granite4_1b_emu_a | llm_strength_granite4_1b_emu_a_v01_20261125T103855_801076Z | 74 of 74 | complete | c0a38f4f2028ec74 | abb1d616fa5361f1 |
| granite4_1b_emu_b | llm_strength_granite4_1b_emu_b_v01_20261125T095429_202641Z | 75 of 75 | complete | 73928af3adf14886 | 735f601e067e5da3 |

Session qwen3_17b_emu_b stopped after 71 of its 75 jobs when its runtime was ended. Its Drive mirror was repacked by the frozen `scripts/repack_llm_module_strength_mirror_v01.py` and verified as an incomplete run with resume point emu_qwen3_17b_world_16_L. The continuation, part 1, ran on the same GPU model with the same bundle: the gate, the first emulation job of the session once more (identical to its first run), the two remaining jobs, the repeated job and the job of session a.

## Predictions

lambda_sib pooled at half saturation, primary loss, by similarity stratum from the least to the most similar (values rounded here; the archive holds them in full):

| Family | Stratum 1 | Stratum 2 | Stratum 3 | Stratum 4 |
|---|---|---|---|---|
| Qwen3-1.7B-Base | 0.019 | 0.029 | 0.065 | 0.155 |
| EuroLLM-1.7B | 0.027 | 0.046 | 0.081 | 0.199 |
| Granite-4.0-1B-base | 0.024 | 0.043 | 0.066 | 0.153 |

The spillover ratio of every family and similarity stratum, 12 cells of lambda_sib pooled at half saturation on the primary loss, was predicted from these sessions by the frozen analysis and archived on 2026-11-25T14:47:02.573691+00:00 UTC, together with the three reference predictions that use no gradient.

After the six training sessions the twelve cells are measured by the frozen analysis and compared with these predictions by the decision functions registered with the second addendum, https://osf.io/hkcs6, called unchanged by `scripts/compare_llm_module_strength_predictions_v01.py compare`, which first checks that every training run used the training bundle that holds this archive manifest. The statement is reported beside the reading rules R1 to R3 and beside the statement of the formal run, and does not enter the rules.

## Amendment A

This addendum registers amendment A of E4, recorded on 2026-11-25 before any training bundle existed: protocol/llm_module_strength_amendment_a_v01.json with SHA-256 122fb4b7242f9fb9a368d3973bc75a6e8a9d45cffb6db2316fdf0b2f5e5db37b. The notebooks of the training sessions, 130 to 135, and every continuation notebook built after the amendment release the Colab runtime when the session ends: after the export is written, and after any cell that fails, once the records are mirrored to Drive. They are built by a script that calls the frozen builder of E4 unchanged and adds only this release code, which is that of the exposure-strength notebooks, one heading, one paragraph and one line of the instructions. The zip of the bundle is the frozen builder's byte for byte, and the runner, the job lists, the jobs, the export, the verification and the analysis are unchanged. The emulation notebooks ran before the amendment, without the release.

## Wind domain

This addendum also records a decision of 2026-11-25 on the wind domain. Neither the non-blind supplementary wind domain of the original registration nor the supplementary wind predictions of the second addendum are run for this paper. The two blind station domains were completed and read under their registered rules, https://osf.io/bm6k2 and https://osf.io/btqaw, and the wind domain enters no registered statement. The formal wind data were acquired and the eight wind worlds built on 2026-11-11; no wind runs design or wind analysis plan was frozen, no wind prediction was generated, and no model was trained or evaluated on the wind worlds. The record is protocol/wind_domain_decision_v01.json with SHA-256 2fd7e6ce7398fb449afc2441ac90ca7b4c81666429c784a2d9cc6e8d0fe32f8b.

## Contents of the archive

No design, reading rule or frozen script is changed by this addendum. The archive addendum_llm_strength_predictions_v01/Llm_strength_predictions_addendum_v01.zip contains the archive manifest, the reference predictions, the analysis of the emulation sessions, the verification records and export indexes of the seven runs, the Drive mirror receipt and the continuation record of the interrupted session, the manifests of the emulation and training bundles with the instructions of the training bundle, the record and code of amendment A, the pin of the formal worlds, the record of the wind decision and the script that built the archive.
