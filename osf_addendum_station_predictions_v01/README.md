# Addendum to registration osf.io/f8up7: predictions of the station domains, archived before training

Ninth addendum. Earlier addenda: https://osf.io/dyg8e, https://osf.io/hkcs6, https://osf.io/gfn5z, https://osf.io/twqfg, https://osf.io/2pk5x, https://osf.io/fgmcu, https://osf.io/suy6g, https://osf.io/bm6k2. The rules of the second attempt of the two station domains were registered with the eighth addendum (https://osf.io/bm6k2, 2026-11-20T09:19:50Z). Since then: the start record of the second attempt was written (2026-11-20T09:27:41Z); the formal worlds were built and both domains admitted; the design of the domain runs and its analysis plan were frozen (2026-11-20T12:40:23Z); the emulation bundles were built and the gradient-emulation sessions were run; the scoring script and the comparison script were frozen (2026-11-20T14:51:32Z), before the export of any emulation session was fetched; and the predictions of USGS daily streamflow and GHCN-Daily maximum temperature were scored once with the frozen scoring script and archived (usgs 2026-11-20T16:11:12Z; ghcn 2026-11-20T16:53:36Z). The rules allow two archives that are ready at the same time to be registered together (progress_by_domain.archives). No training session of a station domain has been started. When this archive was built, no registration record of a prediction archive, no training bundle and no training output of these domains existed in the project (checked by the builder of this archive). The training bundle of a domain is built after this registration and holds the registration record of its archive.

## What is fixed here

- Prediction archive of usgs: `evidence/gradpred_domain_v01/usgs/ARCHIVE_MANIFEST.json`, SHA-256 `312f1b798258fc664d1bdbd7dc81fc3d991da87d7a1b6336fff312e7c2b9a33e`; `PREDICTIONS.json`, SHA-256 `587f52b4f0f3105fec2d954a1664c99f60229cced4eb94427bcf2515a04c1999`; `REFERENCES.json`, SHA-256 `1ac4974a5693371709b068b5477e50fea02c4d179ad909eb2c94ac31e3a71d0c`. The manifest lists the SHA-256 of every archived file, of the designs, the freeze records and the two scripts, every attempt with its status, and the chosen jobs.
- Prediction archive of ghcn: `evidence/gradpred_domain_v01/ghcn/ARCHIVE_MANIFEST.json`, SHA-256 `fbcbf64d1a33fe88933863f705fdf5a8b4f4331607f927584da749d8f035e418`; `PREDICTIONS.json`, SHA-256 `f81d0d657fccb87c03fc5a4e1ad7c39dc48dede484a63a0b71d696b35362d522`; `REFERENCES.json`, SHA-256 `92793aa27ec3db8fd6b23ba14a7a242217c3b933f73f9bb6b1480a15abe0368d`. The manifest lists the SHA-256 of every archived file, of the designs, the freeze records and the two scripts, every attempt with its status, and the chosen jobs.
- Design of the domain runs (frozen): `protocol/tpami_domain_runs_design_v01.json`, SHA-256 `371e866bca4c1db5d8e2838716fb28744f1115689deb957cfb08856a2adb5b52`; analysis plan `protocol/tpami_domain_analysis_plan_v01.json`, SHA-256 `ed549f75f6fccc68f7f07fbf539029b683b04bd30f44750398b3039742438d96`; freeze record `protocol/tpami_domain_runs_freeze_record_v01.json`, SHA-256 `ec63179addefb8a7cfaaf8394a179cbd01cdbf65ff65820f326daad73f16febe` (42 files pinned; input pins of usgs and ghcn: worlds manifest, world metadata and candidate list).
- Scoring script `scripts/score_gradpred_domain_v01.py`, SHA-256 `d3465d3992c0b505e88422aa3817b7bcc1524801711e0c15abb40ca12ee2bde7`; freeze record `protocol/gradpred_domain_scoring_freeze_record_v01.json`, SHA-256 `142da3e59663a5511b18057a2aeb64143cff64f6f2b58546b269f8a6acc472d2`.
- Comparison script `scripts/analyze_gradpred_domain_v01.py`, SHA-256 `1b5d806fa48abeb9c89bee2b2c986ea6b5ca15cebe67c176e37d020d57efa215`; freeze record `protocol/gradpred_domain_comparison_freeze_record_v01.json`, SHA-256 `a60b2d918b9fc6d5104f9e5e66b51bd57b5b4a29f4df331cb457bc58c9eda0d5`.
- Prediction design, unchanged since the second addendum (https://osf.io/hkcs6): `protocol/gradpred_domain_prediction_design_v01.json`, SHA-256 `74424c9e7ca45edb4ab53ee0f59f0f0d3aad18fcdbdfb16fb73ba20295f3a39c`. The decision functions and the reference predictions R1, R2 and R3 are those of that design.
- No design, rule or threshold is changed by this addendum.

## The station domains

### USGS daily streamflow (usgs)

- Calendar as registered (shift 0 days; rule A window 2026-05-01 to 2026-10-16). The acquisition of the first attempt is used unchanged (2,578 candidate pairs, 1,276 screened, 512 passed); the admission checked 501 request records with their cached responses.
- Worlds: built on 2026-11-20T09:28:15Z by the world builder of the second attempt; 16 constructed, world_06 was left out as a whole by the world rule of the second attempt (`data/domains_v02/usgs/world_build_v02.json`); 15 worlds, which keep their numbers.
- Rule A (report `data/domains_v02/usgs/a_removed_v02.json`): 960 selected units in these worlds, 64 units of the world left out; 199 removed pairs, 231 units failing rule A, 167 siblings removed with them, 23 possibly a reporting delay.
- Admission record `protocol/station_second_attempt_admission_usgs_v01.json` (2026-11-20T09:28:38Z), SHA-256 `85ba548269da5a4be2c4d1687ee3610f6030b90516f7e82179940f85bd95a610`. Worlds manifest `data/domains_v02/usgs/worlds/manifest.json`, SHA-256 `fbbe510cfec598ff6b24b74317cf1ed123e71206f92008e5329c84c9ac7ce035`.
- Emulation bundle `pretraining_exposure_gradpred_domain_usgs_v01.zip` (SHA-256 `f8117e0554d27bae31206e1abb55b7ed667864c5b26953826fbe98b331871c36`), built by the builder frozen on 2026-11-20T12:40:49Z (`protocol/gradpred_domain_bundle_freeze_record_usgs_v01.json`, SHA-256 `c6a572dfc5364410b7f922f03cdcb18700ad94a0d2e26103af3339973fe96dbd`).

Emulation sessions (from the attempts of the archive manifest and the export indexes):

| session | run | GPU | jobs passed | emulation jobs | first job started (UTC) | last job finished (UTC) | export (joined archive) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fast3_usgs | gradpred_domain_fast3_usgs_20261120T130511_716735Z | NVIDIA A100-SXM4-40GB | 47 of 47 | 45 | 2026-11-20T13:10:57Z | 2026-11-20T14:14:52Z | 5,293,704 bytes, `c13ed72b0f8baca5e910785e8db49cf2dddb116febbc709a1c3b3f16307a07e2` |
| tirex_usgs_a | gradpred_domain_tirex_usgs_a_20261120T131046_071460Z | NVIDIA A100-SXM4-40GB | 8 of 8 | 7 | 2026-11-20T13:16:53Z | 2026-11-20T15:29:22Z | 1,052,428 bytes, `37d67c4bff2710a1c082dee6287759956242eb3d9a2404d86d7af7f3b213b3fb` |
| tirex_usgs_b | gradpred_domain_tirex_usgs_b_20261120T133118_115826Z | NVIDIA A100-SXM4-80GB | 9 of 9 | 8 | 2026-11-20T13:37:05Z | 2026-11-20T16:09:04Z | 1,155,556 bytes, `a507b09bc29f8e77c9c3df81ccac572c427148e3bb1443cb19a43b7f9a99a9e1` |

Archive written on 2026-11-20T16:11:12Z: status `prediction_archive_complete`; 64 attempts, 60 chosen jobs (per family and world the passed job with the earliest start, prediction design, completeness.choice); every family is complete.

Primary predicted quantity (`PREDICTIONS.json`: lambda_sib, half_pooled (Z, Z_complement, R), batch set all, per stratum and family; metric scaled_mae), with the interval of the emulated value (world bootstrap of the frozen domain analysis, 10,000 draws, 2.5% and 97.5% quantiles):

| family | stratum_0 | stratum_1 | stratum_2 | stratum_3 |
| --- | --- | --- | --- | --- |
| moirai2 | 0.2175 [-0.0224, 0.4189] | 0.5116 [0.2819, 0.6557] | 0.6392 [0.3940, 0.8071] | 0.7802 [0.6365, 0.8758] |
| timesfm25 | 0.0931 [-0.0351, 0.2092] | 0.2843 [0.1892, 0.3797] | 0.4171 [0.3223, 0.5338] | 0.7937 [0.6734, 0.9058] |
| chronos2 | 0.2075 [-0.0205, 0.3925] | 0.3328 [0.1754, 0.4404] | 0.6343 [0.5324, 0.7216] | 0.8081 [0.7232, 0.8701] |
| tirex | 0.2396 [0.0615, 0.4296] | 0.3832 [0.2586, 0.4958] | 0.4181 [0.2752, 0.6117] | 0.8287 [0.7388, 0.9147] |

### GHCN-Daily maximum temperature (ghcn)

- Branch S: every date of the registered design is moved back by 61 days (rule A window 2026-03-01 to 2026-08-16). The four by_year files (2023 to 2026) of GHCN-Daily 3.35-upd-2026111517 were downloaded and accepted on 2026-11-20T09:45:08Z; the version read before and after the download is the same. Index: 10,202 stations, 13,546,772 records (13,116,455 TMAX).
- Screening of the candidate pairs of the first attempt in their order, the values answered from the index: 2,922 candidate pairs, 2,922 screened, 397 passed; the candidate list was exhausted.
- Cached service responses of the first attempt against the answers of the index (a check of the channel, made before the world build): 585 responses, 549 identical, 36 different; every difference is listed in `data/domains_v02/ghcn/acquisition/first_attempt_channel_check.json`.
- Invariance test of the station selection on the formal data (cutoff 2026-02-28; perturbed: every value and QFLAG after the cutoff; MFLAG and SFLAG everywhere): invariant; negative control (one record dropped): the selection changed.
- Worlds: built on 2026-11-20T10:01:19Z by the world builder of the second attempt; 12 constructed, none was left out; 12 worlds, which keep their numbers.
- Rule A (report `data/domains_v02/ghcn/a_removed_v02.json`): 768 selected units; 141 removed pairs, 182 units failing rule A, 100 siblings removed with them, 0 possibly a reporting delay.
- Admission record `protocol/station_second_attempt_admission_ghcn_v01.json` (2026-11-20T10:01:51Z), SHA-256 `379ed2c3f19454bcb12b13b721898d3a4b50f0d393eb2ff29a5604e0b835464f`. Worlds manifest `data/domains_v02/ghcn/worlds/manifest.json`, SHA-256 `6e515560ef044f598d3ed57c8550146255f0f00c45da792c279242d073fe65b9`.
- Emulation bundle `pretraining_exposure_gradpred_domain_ghcn_v01.zip` (SHA-256 `1b5cf3f36aff3565926b38474a9c089c1a0ca101159cbb06d0eb300fbdf671bb`), built by the builder frozen on 2026-11-20T12:40:56Z (`protocol/gradpred_domain_bundle_freeze_record_ghcn_v01.json`, SHA-256 `17483f991e1086602850bcb4adf85973887f60bc57a8c3360be23d19aefb7116`).

Emulation sessions (from the attempts of the archive manifest and the export indexes):

| session | run | GPU | jobs passed | emulation jobs | first job started (UTC) | last job finished (UTC) | export (joined archive) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fast3_ghcn | gradpred_domain_fast3_ghcn_20261120T131413_764215Z | NVIDIA A100-SXM4-80GB | 38 of 38 | 36 | 2026-11-20T13:19:49Z | 2026-11-20T14:10:35Z | 4,020,444 bytes, `0d175c87d05c470fb2f3a48d832c68dc41a64cda1746509f86591d8f02a6dec5` |
| tirex_ghcn_a | gradpred_domain_tirex_ghcn_a_20261120T141443_031688Z | NVIDIA A100-SXM4-80GB | 9 of 9 | 8 | 2026-11-20T14:20:32Z | 2026-11-20T16:51:46Z | 1,079,516 bytes, `448492664046ee7f62adcfc7a465eac906f03a93f03f5141b9760c544f2431b1` |
| tirex_ghcn_b | gradpred_domain_tirex_ghcn_b_20261120T143919_283135Z | NVIDIA A100-SXM4-80GB | 5 of 5 | 4 | 2026-11-20T14:44:36Z | 2026-11-20T16:02:25Z | 704,576 bytes, `b1548e6f58edfd6cab98671513a88e4932718b5dd2f299c6e329b0261b1a7a1f` |

Archive written on 2026-11-20T16:53:36Z: status `prediction_archive_complete`; 52 attempts, 48 chosen jobs (per family and world the passed job with the earliest start, prediction design, completeness.choice); every family is complete.

Primary predicted quantity (`PREDICTIONS.json`: lambda_sib, half_pooled (Z, Z_complement, R), batch set all, per stratum and family; metric scaled_mae), with the interval of the emulated value (world bootstrap of the frozen domain analysis, 10,000 draws, 2.5% and 97.5% quantiles):

| family | stratum_0 | stratum_1 | stratum_2 | stratum_3 |
| --- | --- | --- | --- | --- |
| moirai2 | 0.8124 [0.5661, 1.0449] | 1.0027 [0.8986, 1.1388] | 0.9907 [0.9323, 1.0518] | 0.9308 [0.6138, 1.0493] |
| timesfm25 | 0.8523 [0.7987, 0.8905] | 0.9313 [0.9055, 0.9579] | 0.9546 [0.9389, 0.9690] | 0.9757 [0.9647, 0.9862] |
| chronos2 | 0.7860 [0.5632, 0.9926] | 0.9388 [0.8080, 1.0837] | 0.9721 [0.9200, 1.0062] | 0.9916 [0.9244, 1.0547] |
| tirex | 0.9067 [0.7265, 1.0471] | 0.9075 [0.8448, 0.9691] | 0.9765 [0.9279, 1.0191] | 1.0035 [0.9506, 1.1001] |

## Later scripts: frozen versions, and changes since the registration of the rules

The rules of the second attempt recorded the later-step scripts and the two drafts as they were at the freeze of the rules (`protocol/station_second_attempt_v01.json`, implementation.recorded_at_the_freeze; SHA-256 in `protocol/station_second_attempt_freeze_record_v01.json`) and state that a change of one of them before its own freeze is reported with both versions. The versions recorded then are in the archive of the eighth addendum (https://osf.io/bm6k2); the present versions of the files that changed are in this archive. First 16 characters of the SHA-256:

| file | recorded at the freeze of the rules | now | state |
| --- | --- | --- | --- |
| `scripts/run_tpami_domain_v01.py` | `de28f3bd3aea1a08` | `0ccde1544c290596` | frozen, changed |
| `scripts/freeze_tpami_domain_runs_v01.py` | `2abf8647fdd5395e` | `4178be71b76c8c57` | frozen, changed |
| `scripts/build_gradpred_domain_colab_v01.py` | `65415a7d5914d5f4` | `65415a7d5914d5f4` | frozen, unchanged |
| `scripts/freeze_gradpred_domain_later_v01.py` | `e6efb39c04aa3035` | `e6efb39c04aa3035` | frozen, unchanged |
| `scripts/score_gradpred_domain_v01.py` | `d3465d3992c0b505` | `d3465d3992c0b505` | frozen, unchanged |
| `scripts/analyze_gradpred_domain_v01.py` | `4bbbb8afd992ed65` | `1b5d806fa48abeb9` | frozen, changed |
| `scripts/build_tpami_domain_colab_v01.py` | `76a04002cfaa6dcd` | `b28956387ae30a0d` | frozen, changed |
| `scripts/verify_tpami_domain_session_v01.py` | `5f183981154131fc` | `ed1723b946b7479e` | frozen, changed |
| `scripts/run_tpami_wind_v01.py` | `b4351e68942217bf` | `b4351e68942217bf` | not frozen yet, unchanged |
| `protocol/tpami_domain_runs_design_v01.json` | `9b81139d0ac29b9e` | `371e866bca4c1db5` | frozen, changed |
| `protocol/tpami_domain_analysis_plan_v01.json` | `41327fb20be4efb3` | `ed549f75f6fccc68` | frozen, changed |

`scripts/analyze_tpami_domain_v01.py` (`32038c0c9db54c79` in the archive of the eighth addendum, `8b8271bbe3769c78` frozen) differs in one line, PLAN_SHA, which the freeze of the domain runs wrote; the rules name this line (implementation.not_changed).

What changed, and why:

- An independent review of the later-step scripts (report of 2026-11-20, before the freeze of the domain runs) gave nine points on files that were not frozen and two findings on frozen files. Its two main counter-examples were reproduced on the earlier code (`evidence/station_second_attempt_review_v01/COUNTER_EXAMPLES_ON_EARLIER_CODE_v01.json`): a registration record dated 2099 still let the training bundle be built, and a file put into a worlds folder beside the files of the manifest became a member of the training bundle. Both are refused by the frozen code. Eight of the nine points were adopted. The ninth concerns a domain admitted after the freeze of the domain-run design; both domains were admitted before that freeze, a supplementary pin record is then refused, and that path is not executed, so the code was left as it was. For the two findings on frozen files the frozen files were not changed; checks were added in callers that were not yet frozen (for one of the two findings in part).
- `scripts/build_tpami_domain_colab_v01.py` (training bundle): the registration record must name the archive of this domain and the admission record of the domain with its SHA-256, the archive must be later than the admission, and the registration must not be dated after the build; the registration record is a file of the bundle and is named in the bundle manifest; the world files are taken by the worlds manifest, and a worlds folder with an additional, a missing or a changed file is refused before anything is written; the bundle is read back after it is written; every file pinned by the freeze record of the domain runs must be unchanged before the build.
- `scripts/verify_tpami_domain_session_v01.py` (session verifier): before the export of a session is read, the domain must be admitted with the pins of its admission, the training bundle on disk is read itself (SHA-256 of the zip, its members and the SHA-256 of every member against the bundle manifest), and the freeze record of the domain runs and the registration record inside the bundle must equal those of the project.
- `scripts/freeze_tpami_domain_runs_v01.py` (freeze of the domain runs): before anything is written, the paths of both domains must be those of the rules, a domain that is not admitted has no pins, no output of a later step exists, the freeze is later than the admission of every pinned domain, and the pins equal the admission records; a worlds folder must hold the files of its manifest and no other; four more files are pinned (two builders from which the session code comes, the common module of the domain analysis, and the freeze record of the Wikipedia main grid that the analysis reads).
- `scripts/run_tpami_domain_v01.py` (runner): when a domain is opened, the pin of the metadata of every world must equal the SHA-256 that the pinned worlds manifest lists for that file. The line DESIGN_SHA was written by the freeze.
- `scripts/analyze_gradpred_domain_v01.py` (comparison script, before its own freeze): the registration record given to the comparison must be the record of the domain, the training bundle of the domain must hold that record with the same SHA-256, and every analysed session must be a run of that bundle.
- `protocol/tpami_domain_runs_design_v01.json`: after the review and before the freeze, one entry was added (second_attempt.delivery) and one sentence each in predictions_before_training.bundle, predictions_before_training.exports and freeze, so that the text states the checks above. The freeze wrote status, frozen_utc, input_pins and the section station_second_attempt. No other entry differs from the draft: paths, sessions, training, evaluation and failure rules are unchanged. `protocol/tpami_domain_analysis_plan_v01.json`: the freeze wrote status and frozen_utc; nothing else differs from the draft.
- Evidence: the difference of the changed scripts is `evidence/station_second_attempt_review_v01/CHANGES_v01.diff`, the versions before the changes are in `evidence/station_second_attempt_review_v01/before_review/` (they are the versions recorded at the freeze of the rules), and the tests, the regression runs and the equivalence record, which states its own scope, are in the same folder. The tests that changed with the scripts are in this archive. The changes had no second independent review.

## Rehearsals and tests

The later steps were rehearsed in copies of the project outside it, with stand-in runs on the real worlds, records and bundles (`evidence/gradpred_later_scripts_rehearsal_v01/`). Nothing of the project was written by a rehearsal, no export of a formal session was read for one, and the stand-in runs are not results.

- Before the freeze of the scoring and comparison scripts (SEQUENCE_v01.log): in the copy both freezes pass and a second freeze is refused; stand-in emulation runs with random numbers as forecasts are scored and archived, a second scoring is refused, and with stand-in registration records the training bundles of both domains build.
- Before that freeze (CHAIN_usgs_v01.log, CHAIN_ghcn_v01.log): the whole chain of each domain with stand-in runs that are consistent between emulation and training: freezes, scoring and archive, registration record, training bundle, training sessions with verification records written directly, the frozen domain analysis of the four families, and the comparison.
- After that freeze, in a copy that holds the freeze records of the project (CHAIN_WITH_VERIFIER_usgs_v01.log, CHAIN_WITH_VERIFIER_ghcn_v01.log): the same chain with stand-in training exports of the eight sessions of each domain verified by the session verifier; 21 steps per domain, each with exit 0. The stand-in exports were written to satisfy the verifier: this tests the verifier, the analysis and the comparison, and it does not test the files that a training notebook writes.
- The exports of the formal emulation sessions were scored by the frozen scoring script at its first run. At the build of this archive the freeze records of the bundle builders, the scoring script and the comparison script pass their checks: every pinned file is unchanged.
- Tests written for the state before the start record of the second attempt fail or are skipped where the second attempt has started; two files give the counts and the reason of each (`evidence/gradpred_later_scripts_rehearsal_v01/TESTS_WHERE_THE_SECOND_ATTEMPT_HAS_STARTED_v01.txt`, `evidence/TPAMI_DOMAIN_FROZEN_STATE_TESTS_20261120.txt`): a later step called without a named domain, a synthetic domain or session with pins of its own, or a record expected as the first attempt writes it. These tests pass in a copy where the second attempt has not started. The frozen state under the second attempt is stated by `scripts/test_domain_runs_frozen_state_v02.py`, which passes.
- The tests of the emulation-bundle builder, of the freeze of the later scripts and of the scoring and comparison scripts (`scripts/test_build_gradpred_domain_colab_v01.py`, `scripts/test_freeze_gradpred_domain_later_v01.py`, `scripts/test_score_and_compare_gradpred_domain_v01.py`) are in this archive; they were in no earlier registration. They pass in a copy where the second attempt has not started (`evidence/station_second_attempt_review_v01/REGRESSION_v02.log`).

## Execution notes

- The six emulation sessions ran on 2026-11-20 (UTC) on NVIDIA A100-SXM4-40GB and NVIDIA A100-SXM4-80GB, the two A100 models of the GPU amendment (second addendum); every job passed, no session was repeated and no job ran twice.
- Seen before the scoring and comparison scripts were frozen, as the project log records it: on the storage of the sessions, the names and times of the files, the stage lists (stage names and return codes), the counts of completed jobs and the export indexes of the two sessions that had finished by then, fast3_usgs and fast3_ghcn (names, sizes and SHA-256 of the export files); and the state of the notebook pages (connection, queued and finished cells). No job result, forecast file or emulation record was read before that freeze, and no export was fetched before it.
- Session fast3_usgs: the browser page lost its connection to the runtime at about 13:40 UTC, while the job loop (one notebook cell) was running. The loop went on in the same runtime and ran to its end. Reconnecting that page did not attach it to the runtime of the jobs: the page got a second, new runtime of the same notebook, and the export cell started from the page ran there. It stopped at its second line (NameError; the set-up cell had not run in that runtime), before any file operation. The notebook was then opened from the session list on the runtime of the jobs, and the export cell and the release cell were queued there behind the job loop at about 14:11 UTC; they ran after the loop, in their order. The second runtime was terminated afterwards. No job ran twice, no cell of the run was repeated and no setting was changed.
- Session tirex_usgs_a: its page lost its connection at about 13:52 UTC. Nothing was run from that page afterwards; the notebook was opened from the session list on the runtime of the jobs, the export cell and the release cell were queued there and ran after the job loop.
- For the other sessions no event of this kind was noted. In every session the export was written by the export cell of the notebook in the runtime that ran the jobs.

## Order from here

- After this registration is effective and its files are read back, the registration record of each archive is written (one per domain: the three registered files with their SHA-256 and the admission record of the domain).
- Then, per domain: training bundle (it holds the registration record), training sessions, verification of every session, the frozen analysis of every family, and the comparison of the predictions with the measured values by the decision functions of the prediction design. That statement is reported beside the registered estimands and does not enter them.

## Files in the archive

101 files under `files/` with their project paths (MANIFEST.json lists their SHA-256), README.md, NOT_INCLUDED.json and MANIFEST.json. Files that an earlier registration holds with the same SHA-256 are not repeated. NOT_INCLUDED.json names, with their SHA-256 or their manifest, the files that are kept with the project: `protocol/STATION_SECOND_ATTEMPT_LATER_STEPS_REVIEW_v01.md`; `protocol/STATION_SECOND_ATTEMPT_LATER_STEPS_REVIEW_RESPONSE_v01.md`; `protocol/gradpred_wiki_amendment_a_freeze_record_v01.json`; `evidence/gradpred_later_scripts_rehearsal_v01/make_dress5.sh`; and, for each domain, the emulation bundle, the attempts of the archive, the export parts of the sessions and the formal worlds (18 entries).
