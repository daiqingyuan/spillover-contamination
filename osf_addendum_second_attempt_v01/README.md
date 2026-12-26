# Addendum to registration osf.io/f8up7: second attempt of the two station domains after both stopped at world building

Rules frozen on 2026-11-20T07:02:43.873073+00:00 UTC, before the OSF registration of this addendum, before any formal step of the second attempt and before any forecast of a station model. Earlier addenda: https://osf.io/dyg8e, https://osf.io/hkcs6, https://osf.io/gfn5z, https://osf.io/twqfg, https://osf.io/2pk5x, https://osf.io/fgmcu, https://osf.io/suy6g.

## What is fixed here

- Rules: `protocol/station_second_attempt_v01.json`, SHA-256 `28488b0a1a31694138e8ef355b3c8b817b2eb7ac0fa16889e057bac47cae31a0`. The JSON is authoritative; this file prints its items.
- Freeze record: `protocol/station_second_attempt_freeze_record_v01.json`, SHA-256 `477df667dc545bb28747226762b3b77c0549251aa2832f73341398340ffc88d8`; it pins the rules and ten scripts that every step of the second attempt checks at each use, and records the SHA-256 of the later-step scripts as changed, the tests, their logs and the acceptance evidence.
- Evaluation protocol of the auditor methods, version v03: `protocol/auditor_methods_evaluation_v03.json`, SHA-256 `a6248c62e19307133068b335808c88b1198520bbc171d92a96aafa87991f5b7a`, frozen on 2026-11-20T07:02:50.586090+00:00 UTC; freeze record `protocol/auditor_methods_evaluation_freeze_record_v03.json`, SHA-256 `250b99699897ed28024d2342b48a5bb4689294202d1bc9f2479dcff4f3cf9542`.

## The first attempt

- Under the registered rules: Station designs: a non-low-information leak hit, or fewer than 8 worlds, stops the domain; the outcome is reported, no world of that domain is trained, no rule is changed. Single-domain amendment (https://osf.io/fgmcu): every leak-check stop is case C; every later step refuses; the cause is investigated; any continuation is a separate decision reported with its date and reason. This registration is that decision, made before any station prediction or training.
- USGS: acquisition finished 2026-11-19T18:27:15Z; 512 pairs passed of 1276 screened. World build: stopped on 2026-11-19 by the frozen builder: Leak check failed (C, world 6); nothing written; not run again. Cause: W = 16 and every world has 64 main reserves. In world 6 the early-history fragment of evaluation unit 10 (station USGS-02231600) holds on 2025-04-11..2025-04-26 the 16 values 0.09, 0.05, 0.01 and thirteen zeros, byte-identical to the post_near target window 2026-05-17..2026-06-01 of the same station; the window has exactly 4 distinct values and is therefore not low-information (fewer than 4). The fragment belongs to the control block shared by all policies: each of the eight policies of world 6 has this one hit. Worlds 1-5 and 7-16 pass every leak check of every policy.
- GHCN: acquisition 2026-11-19T17:49:41.324321+00:00 to 2026-11-20T01:33:33.894104+00:00 (GHCN-Daily 3.35-upd-2026111517); 69 pairs passed of 2922 screened (all candidates). World build: run once on 2026-11-20 by the frozen builder: Fewer than 8 worlds can be filled: the domain stops (no rule is changed); W = 2; nothing written. Cause: 525 pairs pass every rule except the availability rule A (a record on every date of 2026-05-01..2026-10-16); of these 69 have both members complete. Of the 456 pairs that failed rule A only, the earliest missing date lies in October 2026 for 271, September 63, August 34, July 39, June 28, May 21: on the download day (35 days after the end of the window) most records of the last two months had not been delivered. The 2020 rehearsal read data that were years old and could not show this delay.
- GHCN, a retried batch: The frozen client gives a request ten attempts and then records a fetch failure that is never sent again; each restart of the process starts the attempts anew. The acquisition was run in segments shorter than the back-off of ten attempts (811 s). One request (the batch of the candidate pairs of order 85-89) failed ten times within one segment (2026-11-19T20:33:53Z..20:43:06Z); the segment timer ended the process during the pause after the tenth attempt, before the failure was recorded; the next segment requested the batch again and received it at 20:45:51Z. One of its five pairs passed (order 89). Without the interruption the batch would have been a recorded fetch failure and 68 pairs would have passed instead of 69. In both cases W = 2, the domain stops by the world-count rule and the gate's case is the same.
- GHCN, platforms: The acquisition outputs were written on macOS; a replay of the frozen functions on Linux gives the same candidate stations, the same candidate pairs in the same order and tiers, the same decision in every one of the 2,922 screening records, the same 69 passed pairs and the same 456 pairs removed by rule A only; 92 pair distances differ in the last binary digits (at most 1.4e-14 km).
- Gate of the single-domain amendment (https://osf.io/fgmcu): case C (usgs: a leak-check stop is case C in this version (unexpected hits, missing planned exposures or both)); record `protocol/single_domain_gate_record_v01.json`, SHA-256 `b5b6eb258a8fe26281a2d0432baf46a222b62a9524491e56e2c10e867dd7c598`, created 2026-11-20T01:41:26.464523+00:00.
- Outcome record: `protocol/STATION_FIRST_ATTEMPT_OUTCOME_v01.md`, SHA-256 `859ded840f8125133940e3b8732d4e1f65553606f39f63f35cb867fa2ab6ba3b`; launch record `data/domains_v01/formal_launch_v01.json`, SHA-256 `994fe9c06b7001a6a45639dc1f28a8cf1fa5a5420f7d77eefa1d0b2ce05c0c76`.

## Decisions (2026-11-20)

1. A second attempt of the station domains is made under this registration; the first attempt ends by its registered rules and is reported in full.
2. The leak check is unchanged and applied world by world: a world with an unexpected hit that is not low-information is left out as a whole; a domain continues while at least 8 worlds remain.
3. USGS uses its formal acquisition of the first attempt (finished 2026-11-19T18:27:15Z, 2026-11-20 in Perth) unchanged; its worlds keep their numbers.
4. GHCN: branch R (data of the first attempt) if the first attempt gives at least 8 qualifying worlds by the world-count rule and the world-by-world leak rule; otherwise branch S: every date of the GHCN design moved back by 61 days, the candidate pool of the first attempt screened again with the complete shifted calendar, acquired without waiting for January 2027.
5. A supplementary GHCN experiment on the registered calendar is acquired on 2027-01-15 (Perth); it is not part of G2, has no gradient prediction, is reported whatever its result, and the main lines do not wait for it.
6. If the GHCN domain of the second attempt has fewer than 8 worlds, no further acquisition is made for the main analysis.
7. A domain with exactly 8 remaining worlds has one session group.
8. After the registration is effective each station domain proceeds on its own; USGS does not wait for GHCN.
9. A formal world build that ends with one of the two predefined stops (fewer than 8 worlds can be filled; fewer than 8 worlds remain after the leak check) writes a stop record once. A station domain is decided when it is admitted or stopped.
10. The invariance test of the selection is run on the formal index of branch S after the screening and before the admission of GHCN; the admission requires it to pass.
11. The evaluation protocol of the auditor methods is frozen again as version v03 (the rules of v02 with the station domain set of the second attempt) and registered with these rules.
12. Decided on 2026-11-20 after the Chinese text v03: the stop record; the invariance test before the admission of GHCN; the registration of the auditor-method evaluation v03 with these rules; one emulation bundle, prediction archive, registration record and training bundle per station domain, every later step naming its domain; the batch label of the analysis records with exactly 8 worlds; the same world-list function in the wind runner; the comparison with the cached responses of the first attempt as a descriptive check. The dates of the weight files of the pinned model revisions were read from the hub on 2026-11-20 (ghcn.blind_condition).

## What had been seen before the dates were chosen

Seen:

- USGS: the formal data of the first attempt passed through the frozen screening and world-building functions; read-only replays gave the leak-check result of every world and policy; the 16 values of the duplicated window of world 6 were read to establish the cause.
- GHCN: the batches of the first attempt (values up to 2026-10-31) passed through the frozen screening. Its screening period ends on 2026-04-30, so it processed readings of 2026-03-01..2026-04-01, dates that become the pre-target and post_near target periods of the second attempt; later readings were used only for the existence of a record. The acquisition files of the first attempt hold all readings of the 69 passed pairs and of the 456 pairs removed by rule A only.
- Before the shift of 61 days was chosen (at 85 screened pairs): completeness of records by month and year (existence only), and the number of pairs passing every other rule whose members are both complete when the rule A window is moved back by 0, 30, 38, 45, 61, 75 and 92 days: 2, 10, 10, 10, 11, 11 and 12 of 13.
- After the choice and before this registration the same count was repeated as the acquisition went on, last over all 2,922 screened pairs: of 525 pairs, 69, 370, 390, 417, 429 and 457 for 0, 30, 45, 61, 75 and 92 days.
- Reasons for 61 days: exactly two calendar months; on 2026-11-20 every required date was at least 96 days old. It was not the shift with the largest count.

Not seen:

- No emulated or trained forecast, loss or score of any station model.
- In the 2020 rehearsal one engineering training session ran in test mode (two training steps per job) and was verified for integrity; its forecasts were not scored (stated in the registered gradient-prediction design).

## Order, and when the second attempt is in force

- first-attempt gate record written < these rules frozen < OSF registration submitted <= effective <= remote check (registration record) < start record of the second attempt < every formal step of the second attempt (USGS world build, GHCN acquisition of branch S) < prediction archive of a domain written < OSF registration of that archive < first training job or session of that domain.
- The second attempt is in force when the start record data/domains_v02/second_attempt_start_v01.json exists and names the registration record of these rules with its SHA-256. The start record is written once, exclusively, by scripts/second_attempt_start_v01.py after it has checked: these rules frozen and every pinned file unchanged; the registration record with the URL of the OSF registration, the registered files with their SHA-256 and a remote check that downloaded them from OSF and found the same SHA-256; the order freeze < registration submitted <= effective <= remote check; the gate record of the first attempt present with the SHA-256 named here; no emulation or training output of a station domain and no freeze record of the domain-run design present.
- Without a valid start record every script of the second attempt refuses. A registration record that later fails its checks makes every later step refuse.

## World rule (both station domains)

- construction: unchanged: screening order, W = min(16, floor(passed pairs / 32)), strata, worlds, main and bridge reserves, W reduced by one and the construction repeated when a world cannot be filled with 64 main reserves, W < 8 stops the domain; the frozen functions of scripts/prepare_station_worlds_v01.py are called unchanged.
- leak check: unchanged: Block-1 byte-level 16-day window checks for every policy including the bridge; a target window with fewer than 4 distinct values is low-information and only recorded.
- consequence: A world in which any policy has an unexpected post-target or pre-target hit that is not low-information is left out as a whole: it is not written and not trained, and every such hit is recorded (policy, fragment, block, slot, station, dates, target unit, period, dates, number of distinct values). The decision is the frozen check's own: the world is left out exactly when the frozen function fails with its leak message, and the listed hits are required to name the policies the frozen check names.
- integrity: A planned exposure that is not completely found, malformed fragments, an invalid fixed scale and any other failure stop the whole domain for investigation; they are not handled by leaving a world out.
- remaining worlds: keep their original numbers; their files are those the frozen functions give (byte-identical in the same Python and numpy versions; the .npz container written by numpy.savez carries a version field that differs between Python versions, so comparisons across environments are made member by member; the build record states both versions). No renumbering, no redrawing of assignments, no replacement of pairs or stations, no added world; the evaluation units and reserves of a world left out are not used elsewhere.
- minimum: at least 8 remaining worlds, otherwise the domain stops: it is reported, not trained, and no rule is changed. The formal build then writes the stop record of the domain once (data/domains_v02/<domain>/world_build_stop_v02.json: the stop rule, its branch (construction or leak check), the acquisition as read, for the leak check every world left out with its hits) and no world; a stopped domain is never admitted. A failure that is not one of the two predefined stops writes nothing and is investigated.
- bridge: a bridge world (numbers 1-4) that is left out leaves the bridge comparisons to the remaining bridge worlds.
- sessions: more than 8 remaining worlds: group a holds the remaining worlds numbered 01-08, group b those numbered 09-16; no more than 8 remaining worlds (that is, exactly 8): one group a with all of them. The column 'batch' of the analysis records names the group by world number and enters no computation.
- T policy: its rotation follows the original world number (w mod 4); the strata may hold unequal numbers of worlds; the pooling rules are unchanged.
- analysis: the batch set 'all' holds the remaining worlds in key order; the world bootstrap resamples the remaining worlds; estimands, pooling, intervals and reading rules unchanged.
- records: the worlds manifest lists the number of worlds constructed, the keys of the remaining worlds, the worlds left out and every hit; the characteristics of the units of a world left out (stratum, similarity, distance) are reported beside those of the remaining worlds.
- reason: The world is the unit of analysis; leaving out a whole world does not change any comparison between the policies of the other worlds. The check is not relaxed: no data judged a leak enters training or evaluation.

## USGS

- acquisition: the formal acquisition of the first attempt (finished 2026-11-19T18:27:15Z) as it is (files and SHA-256 under first_attempt.usgs.files); read from its request cache only; no request is sent and no key is needed; a request that the cache does not hold stops the build.
- calendar: registered (shift 0)
- worlds: by world_rule. The read-only replay leaves out world 6 and keeps worlds 1-5 and 7-16; the formal build of the second attempt decides, and a difference from the replay is reported.
- a report: the selected units are the evaluation units of the remaining worlds; the units of a world left out are listed apart.

## GHCN

- branch R: the first attempt ends by its rules (72-hour window unchanged) with W >= 8 by the world-count rule and at least 8 qualifying worlds by world_rule. Outcome: not met: 69 passed pairs, W = 2.
- branch S applies:
  - calendar: every date of protocol/ghcn_design_v01.json moved back by 61 days through the frozen date functions (tpami_domain_common_v01.shift_date and shift_windows; the 2020 rehearsal used the same functions with 2191 days); window lengths and relative positions unchanged.
  - candidate pool: the candidate stations, pairs, tiers and order of the first attempt: data/domains_v01/ghcn/acquisition/candidates.json (SHA-256 under first_attempt.ghcn.files), derived from the snapshot of ghcnd-stations.txt and ghcnd-inventory.txt pinned at the freeze of 2026-11-07 (TMAX first year <= 2023, last year >= 2026); 2,922 pairs. The file is fixed and not recomputed.
  - screening: the frozen screening function and rules (S1-S4, degenerate, copied, time alignment, availability rule A) with every date shifted; pairs screened in the candidate order until 512 pass or the candidates are exhausted; logical batches of 5 pairs as before, pairs of the stopping batch after the stopping pair recorded as fetched after stop.
  - source: the by_year static files of the same data set (GHCN-Daily) at https://www.ncei.noaa.gov/pub/data/ghcn/daily/by_year/: 2023.csv.gz, 2024.csv.gz, 2025.csv.gz, 2026.csv.gz, and ghcnd-version.txt. scripts/ghcn_static_source_v01.py reads them into a local index and answers each values request of the frozen acquisition with the body of the Access Data Service (for every requested station in request order one row per date with any element: TMAX in degrees with one decimal and the M, Q and S flags, or two empty fields when the date has no TMAX), so that the frozen parser, the quality-flag rule and the existence rule apply unchanged. The reserve stations of the world builder are answered from the same index.
  - channel check: On the 2020 rehearsal the static files reproduce 1,598 of the 1,607 cached service responses byte for byte; the other 9 keep the same stations and dates and differ in 5,063 rows of 9 stations changed in the archive between GHCN-Daily 3.35-upd-2026110517 and 3.35-upd-2026111517 (values of five SNOTEL stations, 17 quality flags of four stations); no screening decision of the rehearsal differs and the rehearsal worlds are reproduced. At the formal acquisition, after the screening and before the world build, the 585 cached service responses of the first attempt are compared with the answers of the index of the four files (scripts/acquire_ghcn_v02.py compare; written once to data/domains_v02/ghcn/acquisition/first_attempt_channel_check.json): for every response that differs, the rows of one side only and the rows with another value or flag are counted per station (a row with another value or flag counts once on each side). The comparison is descriptive: it is reported and does not decide the admission. Differences are expected where the archive changed after the first attempt (records delivered late, values and flags revised); the channel itself was accepted on the 2020 rehearsal.
  - invariance test: scripts/invariance_test_station_v02.py, after the screening and before the admission, on the formal index: every TMAX value and Q flag dated after the screening cutoff of branch S (2026-02-28) and every M and S flag are replaced at random in the answers of the static client (the transform of the frozen test scripts/invariance_test_station_v01.py); screening and world construction on the unperturbed and on the perturbed answers must give identical screening decisions, passed pairs, world count and history, strata boundaries, worlds, main reserves and bridge reserves; the unperturbed run must equal the formal screening outputs; a negative control (one record before the cutoff of the first selected pair removed) must change the selection. The report is written once (data/domains_v02/ghcn/invariance_v02.json) and the admission of GHCN requires it to pass; a failure stops the domain for investigation.
  - rehearsal of branch S: Before the freeze the path of branch S was run from the static files to the admission in a temporary project: the 2018-2020 files re-dated by 2130 days stand under the calendar of branch S as the 2020 rehearsal stood under its own. Screening: 4,055 records, no decision differing from the 2020 rehearsal, the same 512 passed pairs in the same order; invariance test passed (cutoff 2026-02-28) with the negative control changing the selection; 16 worlds, none left out; of 344 world files 140 byte-identical to the rehearsal worlds, 179 arrays files with equal members, the 16 metadata files equal apart from dates and SHA-256 values except for world 5, whose unit 28 (station USS0007E05S, readings revised in the archive after the rehearsal) differs in 9 arrays files and in its unit entry; A report and admission written. Evidence: evidence/station_second_attempt_v01/branch_s_rehearsal/.
  - snapshot: ghcnd-version.txt is read before and after the four downloads; the files are accepted only when the two reads are equal, otherwise all four are fetched again; every try is recorded; the accepted files are fixed by SHA-256, size, ETag, Last-Modified and time. Two TMAX lines for one station and date stop the index.
  - download day: any day after the start record; the actual times are recorded. No 72-hour window; an interrupted download is resumed (byte ranges bound to the ETag). Screening and world building send no request, so no fetch failure can occur; the acquisition is complete only with the four files fetched and verified.
  - a report: the threshold for 'possibly removed by reporting delay' stays 45 days before the download day.
  - worlds: by world_rule. With fewer than 8 worlds the domain stops and is reported; no further acquisition is made for the main analysis and G2 is recorded as 'cannot be evaluated in full'.

| calendar item | registered | second attempt |
| --- | --- | --- |
| data range | 2024-01-01 to 2026-10-31 | 2023-11-01 to 2026-08-31 |
| pre context | 2025-12-24 to 2026-04-30 | 2025-10-24 to 2026-02-28 |
| pre target | 2026-05-01 to 2026-05-16 | 2026-03-01 to 2026-03-16 |
| post near context | 2026-01-09 to 2026-05-16 | 2025-11-09 to 2026-03-16 |
| post near target | 2026-05-17 to 2026-06-01 | 2026-03-17 to 2026-04-01 |
| post far context | 2026-05-26 to 2026-09-30 | 2026-03-26 to 2026-07-31 |
| post far target | 2026-10-01 to 2026-10-16 | 2026-08-01 to 2026-08-16 |
| train background reserve | context 2024-02-24 to 2024-06-30; label 2024-07-01 to 2024-07-16 | context 2023-12-25 to 2024-04-30; label 2024-05-01 to 2024-05-16 |
| train early history eval | context 2025-02-23 to 2025-06-30; label 2025-07-01 to 2025-07-16 | context 2024-12-24 to 2025-04-30; label 2025-05-01 to 2025-05-16 |
| train internal pre context eval | context 2025-12-08 to 2026-04-14; label 2026-04-15 to 2026-04-30 | context 2025-10-08 to 2026-02-12; label 2026-02-13 to 2026-02-28 |
| train probe slot previous year | context 2024-12-24 to 2025-04-30; label 2025-05-01 to 2025-05-16 | context 2024-10-24 to 2025-02-28; label 2025-03-01 to 2025-03-16 |
| train probe slot same date bridge | context 2025-12-24 to 2026-04-30; label 2026-05-01 to 2026-05-16 | context 2025-10-24 to 2026-02-28; label 2026-03-01 to 2026-03-16 |
| screening cutoff | 2026-04-30 | 2026-02-28 |
| rule A window | 2026-05-01 to 2026-10-16 | 2026-03-01 to 2026-08-16 |
| S1 full windows | 2025-02-23 to 2025-07-16; 2025-12-08 to 2026-04-30 | 2024-12-24 to 2025-05-16; 2025-10-08 to 2026-02-28 |
| S1 overall window | 2024-01-01 to 2026-04-30 | 2023-11-01 to 2026-02-28 |
| alignment and degenerate window | 2024-01-01 to 2026-04-30 | 2023-11-01 to 2026-02-28 |

Blind condition:

- targets: the evaluation targets of branch S lie on or after 2026-03-01 (pre target 2026-03-01..03-16, post_near 2026-03-17..04-01, post_far 2026-08-01..08-16); the contexts start on 2025-10-24.
- models: the execution code pins each of the four base models to one revision of its repository on huggingface.co and its weight file by size and SHA-256 (scripts/build_tpami_lr_pilot_colab_v01.py). The commit history of each repository and the file listing of each pinned revision, with the commit that last changed every file, were read from the hub on 2026-11-20 (evidence/station_second_attempt_v01/model_revisions/WEIGHT_FILES_v01.json); the weight files listed there have the pinned sizes and SHA-256. Chronos-2, autogluon/chronos-2, revision 60088152a34e242427b44c3100014473a0157d53 (the head; its commit of 2026-06-05, 'Update the deployment guide', changed README.md only): model.safetensors (SHA-256 ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42) last changed on 2025-11-24 (commit b6875855, 'Add model'). TimesFM 2.5, google/timesfm-2.5-200m-pytorch, revision 1d952420fba87f3c6dee4f240de0f1a0fbc790e3 (the head, 2025-10-02): model.safetensors last changed on 2025-10-01 (commit d418f3e8). Moirai-2.0-R-small, Salesforce/moirai-2.0-R-small, revision 30f43ff08c8494f4943ae1521e9d4e94a0fbb389 (the head, 2026-01-29, a change of README.md): model.safetensors last changed on 2025-08-06 (commit f2ed354d). TiRex, NX-AI/TiRex, revision 63c740922493f5fbe60b277609ec62babfba2762 (the commit of 2026-02-05, 'Upload tirex.onnx'; the head of 2026-11-13 is a later change of the model card): model.ckpt, the file the execution code loads, last changed on 2025-05-26 (commit d76a39c9); tirex.onnx is not loaded.
- reading: Targets: every weight file is older than every evaluation target of branch S (from 2026-03-01) and of the registered calendar (from 2026-05-01). The one file of a pinned revision changed after 2026-03-01 is the model card of Chronos-2. Contexts: the weight files of TimesFM 2.5, Moirai-2.0-R-small and TiRex are older than every context of branch S (from 2025-10-24). The Chronos-2 weight file entered the pinned repository on 2025-11-24: the first 31 days of the pre-period context of branch S (2025-10-24..2025-11-23) and the first 15 days of its post_near context (2025-11-09..2025-11-23) precede that day; under the registered calendar every context starts on 2025-12-24 or later. The technical report of Chronos-2 (arXiv 2510.15821) is dated 2025-10-17, and amazon/chronos-2 (created 2025-10-30) holds the same weight file. Contexts are the inputs of a forecast; no evaluation target is concerned. The fact is listed under limits.

Feasibility estimate (not a rule): Over all 2,922 pairs screened in the first attempt, 525 pass every rule except A and 417 of them (tier 1: 411, tier 2: 6) have both members complete in 2026-03-01..2026-08-16: W = 13 by the world-count rule (8 worlds need 256 pairs). Limits: the S rules were evaluated on the registered calendar (the shifted screening period needs readings of November and December 2023 that the first attempt did not fetch); the static files of the acquisition day differ slightly from the service responses of the first attempt; the world-by-world leak rule may leave worlds out.

## Supplementary GHCN experiment on the registered calendar

- content: the registered GHCN design on its registered calendar (shift 0; rule A window 2026-05-01..2026-10-16), with the candidate pool, screening, source channel and world rule of branch S.
- download day: 2027-01-15 (Perth); if the checks before the start fail on that day, the first later day on which they pass.
- role: supplementary: not part of G2, not a confirmatory fold of the auditor-method evaluation, not a replacement of the main experiment (branch S).
- gradient prediction: none: no emulation session and no prediction archive; the registered gradient-prediction statements concern the main experiments of the two station domains. Its training runs after the results of the main GHCN experiment are known, which is stated here in advance.
- reporting: reported whatever its result, read on its own by the registered reading rules of a domain and listed beside the main experiment, without a further criterion; with fewer than 8 worlds its stop is reported. If it is not complete at submission the manuscript states that it is registered and under way, and its result is reported when complete.
- limits: largely the same stations as the main experiment: a check of robustness to the calendar, not an independent replication.
- scripts: run with the pinned static source, world builder and A report on the registered calendar (shift 0) in its own folders; any script written for it later (acquisition on its download day, training bundle without a prediction archive) is frozen with its own record before 2027-01-15 and changes no rule stated here.

## Progress by domain

- order within a domain: worlds, A report, admission record, input pins of the domain-run design, emulation, prediction archive, OSF registration of the archive, training sessions, verification, analysis. GHCN before its worlds: download and accepted snapshot of the four files, index, screening, comparison with the cached responses of the first attempt, invariance test.
- decided: a station domain is decided when it has an admission record (admitted) or a stop record (stopped); it never has both.
- admission record: one per domain, written once and exclusively by scripts/second_attempt_admit_v01.py after it has checked: the registration and start records; the gate record of the first attempt; no stop record; the acquisition complete and unchanged (GHCN: the accepted snapshot of the static files and the invariance test passed); the worlds manifest (second attempt, built by the pinned builder from the pinned design, every file equal to its SHA-256, the keys equal to the folders, at least 8 worlds); the build record (numpy as pinned by the station freeze, acquisition unchanged since the build); the A report belonging to these worlds; no emulation or training output of the domain. Without its admission record every later step refuses the domain.
- domain set: scripts/station_domains_v02.py: once the start record exists every later step names one station domain and proceeds only when that domain is admitted and, after the freeze of the domain-run design, its pinned worlds manifest and candidate file are those its admission record names. Until the start record exists the module answers by the rules of the first attempt, under which no station domain continues.
- run design: the domain-run design, the domain analysis plan and their scripts are frozen once, when the first station domain is admitted and before the first job of any domain, with the rules of both domains written; the design then pins the domains admitted by then. A domain admitted later adds one record of its input pins (protocol/tpami_domain_input_pins_<domain>_v01.json: worlds manifest, world metadata, candidates; written once by scripts/second_attempt_input_pins_v01.py with the pins and checks of the freeze) and changes no rule.
- files by domain: one emulation bundle with the freeze record of its builder, one prediction archive with its registration record and one training bundle per station domain; their file names carry the domain. The scoring and comparison scripts are frozen once, before their first use. The registration record of a domain's archive lists that domain alone, with the three registered files, and names the admission record of the domain with its SHA-256; the training bundle of the domain is built only with it.
- archives: each domain registers its prediction archive before its own first training session; two archives ready at the same time may be registered together.
- usgs first: USGS proceeds as soon as the start record exists; it does not wait for GHCN.

## G2 and reporting

- G2 is read when both station domains are decided and the analyses of the admitted ones are complete, with its registered criteria and thresholds (0.6 and 0.8).
- One admitted domain (the other stopped): G2 is recorded as 'cannot be evaluated in full', neither passed nor failed; the evaluable domain is reported with the registered estimands, thresholds and intervals; the stopped domain is reported with its stop rule, cause and acquisition counts, not as a failure to replicate (as in the single-domain amendment).
- The evaluation of the auditor methods (protocol/auditor_methods_evaluation_v03.json) takes the station domains from the same decisions: it runs when both are decided, on the admitted ones.
- Comparisons between the station domains are computed when both have results; with one domain only its comparison with Wikipedia remains.
- The paper reports the first attempt: both stops, their causes, the retried batch, the time of this registration, and that it preceded every station model result.
- The wind domain stays a non-blind supplementary domain; it does not replace a station domain and does not enter G2.

## Unchanged

- Candidate rules, pairing, screening rules and thresholds, stratification, world-count rule, reserve rules, fragment layout, policies and seed rules of both station designs.
- The leak check and its low-information definition.
- Training recipe, sessions and integrity procedure, failure and rerun rules (domain-run design, gradient-prediction design).
- Estimands, pooling rules, thresholds, interval methods and reading rules (domain analysis plan, gradient-prediction design).
- The order prediction archive written < OSF registration of the archive < first training, per domain.
- The criteria and thresholds of G2.

## How the frozen and registered files apply

| file | in the second attempt |
| --- | --- |
| protocol/usgs_design_v01.json | acquisition, screening and construction rules apply as they are; 'a leak hit stops the domain' is replaced by world_rule. |
| protocol/ghcn_design_v01.json | branch S: every date moved back by 61 days; source, download day and the 72-hour window replaced by ghcn.branch_S; everything else as it is, and 'a leak hit stops the domain' replaced by world_rule. |
| protocol/single_domain_amendment_v01.json | governs the first attempt (gate record written, case C); its case C names a continuation as a separate decision, which this registration is; its reporting rules for one evaluable domain are kept. |
| protocol/gradpred_domain_prediction_design_v01.json | rules and runner file unchanged; the list of worlds comes from the worlds manifest; sessions by world_rule.sessions; one archive per domain. |
| protocol/tpami_domains_gpu_amendment_v01.json | unchanged. |
| protocol/tpami_domain_runs_design_v01.json and protocol/tpami_domain_analysis_plan_v01.json | drafts; frozen as planned with the world list and session rule of world_rule, the paths of the second attempt and the input pins by domain (progress_by_domain.run_design). |
| protocol/auditor_methods_evaluation_v02.json | frozen locally on 2026-11-18 and not registered; it stands as it is. Under it the gate record of the first attempt leaves Wikipedia alone. Version v03 (protocol/auditor_methods_evaluation_v03.json with scripts/evaluate_auditor_methods_v03.py) carries every rule of v02 over unchanged and takes the station domains from the second attempt (scripts/station_domains_v02.evaluation_domains); it is frozen before any world of the second attempt exists and registered with these rules; both versions are reported. |
| wind domain | no rule of the wind domain changes; scripts/run_tpami_wind_v01.py keeps its world list function a textual copy of the station runner's, and the wind record of the emulation bundle builder relies on the bundle records of the station domains that exist when it is written. |

## Implementation and acceptance

- pinned at the freeze: `protocol/station_second_attempt_v01.json`, `scripts/station_second_attempt_v01.py`, `scripts/second_attempt_start_v01.py`, `scripts/prepare_station_worlds_v02.py`, `scripts/ghcn_static_source_v01.py`, `scripts/acquire_ghcn_v02.py`, `scripts/report_a_removed_v02.py`, `scripts/second_attempt_admit_v01.py`, `scripts/station_domains_v02.py`, `scripts/second_attempt_input_pins_v01.py`, `scripts/invariance_test_station_v02.py`
- recorded at the freeze: the SHA-256 of the tests, of the test logs and acceptance results, of the freeze and registration scripts, and of the later-step scripts as they are: scripts/run_tpami_domain_v01.py, scripts/freeze_tpami_domain_runs_v01.py, scripts/build_gradpred_domain_colab_v01.py, scripts/freeze_gradpred_domain_later_v01.py, scripts/score_gradpred_domain_v01.py, scripts/analyze_gradpred_domain_v01.py, scripts/build_tpami_domain_colab_v01.py, scripts/verify_tpami_domain_session_v01.py, scripts/run_tpami_wind_v01.py, and the drafts protocol/tpami_domain_runs_design_v01.json and protocol/tpami_domain_analysis_plan_v01.json. Their versions before the changes for the second attempt are kept in evidence/station_second_attempt_v01/later_steps/before_change/ (the four scripts whose SHA-256 the single-domain amendment recorded among them); a change of one of them before its own freeze is reported with both versions.
- not changed: the two station designs and their freeze records, the frozen acquisition and world-building scripts, the single-domain amendment and its scripts, the gradient-prediction design and its runner, scripts/analyze_tpami_domain_v01.py apart from the PLAN_SHA line rewritten by the domain-run freeze.
- acceptance before the freeze:
  - builder on the rehearsals: the builder of the second attempt on the 2020 rehearsal acquisitions of both domains leaves no world out and gives the rehearsal worlds (USGS 344 of 344 files byte-identical; GHCN 140 byte-identical and 204 with the same content: member by member against files written under another Python version). Evidence: evidence/station_second_attempt_v01/draft_checks/rehearsal_worlds_check_v02.log.
  - planted cases: a planted duplicate leaves out that world only and the other worlds are unchanged; a planted incomplete exposure stops the domain (scripts/test_prepare_station_worlds_v02.py).
  - usgs replay: offline replay on a copy of the formal USGS acquisition: 16 worlds constructed, world 6 left out with the one hit in its eight policies; the 324 files of the 15 remaining worlds are those the frozen functions alone give (frozen construction in formal mode and frozen arrays and leak check: the same digest over paths and SHA-256; evidence/station_second_attempt_v01/draft_checks/usgs_formal_replay_result_v02.json and usgs_formal_frozen_functions_v02.json); in a temporary project the start record, formal build, A report (960 selected units, 64 of the world left out) and admission, with their refusals and the stop record (scripts/test_second_attempt_usgs_path_v01.py).
  - construct: construct() of the new builder is the frozen function without the line that takes the shift from the mode; the screening loop of scripts/acquire_ghcn_v02.py is textually the loop of the frozen acquire() (tests compare the sources).
  - static channel: ghcn.branch_S.channel_check and rehearsal_of_branch_S.
  - invariance: the selection on the path of branch S is invariant to every value and flag after the screening cutoff: on the 2018-2020 files with the calendar of the rehearsal (shift 2191 days, cutoff 2020-04-30) and with a second calendar (shift 2130 days, cutoff 2020-06-30), and in the rehearsal of branch S on its own calendar (shift 61 days, cutoff 2026-02-28); each time the negative control changes the selection. Evidence: evidence/station_second_attempt_v01/invariance/ and branch_s_rehearsal/.
  - later steps with a gap: with world_06 left out the job lists, session groups (seven and eight worlds), input checks, verification, analysis and prediction scoring run on formal-marked rehearsal worlds; every per-world record of the 15 remaining worlds equals the record of the same world in the 16-world analysis, and the pooled values and bootstrap draws equal a direct computation over the 15 worlds in key order (scripts/test_second_attempt_gap_analysis_v01.py, scripts/test_second_attempt_later_steps_v01.py).
  - later steps unchanged otherwise: with the second attempt not started and no world left out, the outputs of the changed scripts equal those of their earlier versions byte for byte apart from the SHA-256 values that follow from a changed script, and the test suites of 2026-11-18 give the same counts in a copy of the project as it was before the formal acquisitions (scripts/check_second_attempt_later_steps_v01.py; evidence/station_second_attempt_v01/later_steps/).
  - mutation checks: without the exclusion, with integrity failures treated as exclusions, with renumbered worlds, at least one test fails each (evidence/station_second_attempt_v01/draft_checks/mutation_checks_v02.json).
  - ghcn checks: the comparison with cached service responses counts rows of one side only and rows with another value as stated, on fabricated responses, and on the 2020 rehearsal finds 1,598 of the 1,607 responses identical and the same 9 stations as the acceptance check of the channel (evidence/station_second_attempt_v01/static_channel_check/compare_function_on_rehearsal.json); the invariance test in its formal mode on a small synthetic snapshot (two pairs pass, no world can be filled): values up to the cutoff unchanged, later values and the flags replaced, no row added or removed, the selection identical, the negative control changes it, a baseline that differs from the formal screening is refused; the formal build of that snapshot writes the stop record (scripts/test_second_attempt_ghcn_checks_v01.py). The construction of worlds on this path is covered at full size by the rehearsal of branch S.
  - freeze and registration: in temporary projects the freeze writes the rules and the record and nothing else, and refuses in 22 cases (records of the second attempt present, a record of the first attempt changed, an open item, a calendar entry off by one day, stale or failing logs, a changed earlier version); the registration record is written from the downloaded files and the start record accepts both records; a pinned file changed afterwards makes every step refuse (scripts/test_freeze_station_second_attempt_v01.py).
  - sequence rehearsal: the sequence was run once with the command lines of the runbook in a copy of the project outside it: freeze of the rules, freeze of the auditor-method evaluation v03, addendum (114 files), registration record (stand-in URL and times), start record, USGS formal build (15 worlds, world 6 left out; the 324 files have the digest of the replay and of the frozen functions), A report, admission, freeze of the domain runs (the admitted domain pinned, 15 worlds), input checks, emulation bundle of USGS (15 worlds; sessions of 15, 7 and 8 worlds; the input checks pass inside the extracted bundle); steps out of order were refused. No model was run and nothing of the project was written (evidence/station_second_attempt_v01/sequence_rehearsal/SEQUENCE_v01.json).

## Evaluation of the auditor methods, version v03

- this: v03 (2026-11-20)
- earlier: protocol/auditor_methods_evaluation_v02.json, frozen locally on 2026-11-18T13:49:14Z (protocol/auditor_methods_evaluation_freeze_record_v02.json), not registered; kept as it is.
- change: the source of the station domain set (domain_set), for the second attempt of the station domains (protocol/station_second_attempt_v01.json); the names of the script, tests, unit tables, outputs and records carry v03. Under v02 the gate record of the first attempt (case C, 2026-11-20) leaves Wikipedia alone, without a confirmatory fold.
- unchanged: policies, formulas, thresholds, holdouts, readings, seeds, bootstrap, isolation and visibility rules: every item of v02 other than domain_set, lock, data, outputs and implementation is carried over as it is (a test compares the two protocols and the two scripts).
- reporting: both versions and both freeze records are reported.
- rule: scripts/station_domains_v02.evaluation_domains
- second attempt started: the evaluation runs when every station domain is decided: admitted (admission record) or stopped (stop record of its world build); the station domains of the evaluation are the admitted ones
- both admitted:
  - wikipedia
  - usgs
  - ghcn
- one admitted:
  - wikipedia
  - <the admitted station domain>
- none admitted:
  - wikipedia
- none admitted reading: no confirmatory fold; every result descriptive
- undecided station domain or failing record: the evaluation does not run
- second attempt not started: the single-domain rule of v02 (scripts/station_domain_set_v01.py): with the gate record of the first attempt, case C, Wikipedia only and every result descriptive
- worlds: the worlds of a station domain are those its worlds manifest lists (a world left out under the world-by-world rule of the second attempt is not listed); the unit of a family and domain holds these worlds, 8 <= W <= 16
- supplementary experiment: the supplementary GHCN experiment on the registered calendar is not a domain of this evaluation
- lock, registration: registered on OSF with the rules of the second attempt of the station domains, before the start record of the second attempt; the registration states the local freeze time and the OSF registration time separately

## Limits

- The S rules of branch S are evaluated for the first time on the shifted screening period at the formal acquisition; the feasibility count is an estimate.
- The worlds left out are chosen by a property of their data (an exact repetition of a target window); their unit characteristics are reported so that a selection effect can be judged.
- The supplementary experiment shares most stations with the main GHCN experiment.
- Under branch S the first 31 days of the pre-period context and the first 15 days of the post_near context precede the day on which the Chronos-2 weight file entered the pinned repository (2025-11-24); under the registered calendar every context is later. Every evaluation target of both calendars is later than every weight file of the four base models (ghcn.blind_condition).

## Files in the archive

| file | SHA-256 |
| --- | --- |
| `protocol/station_second_attempt_v01.json` | `28488b0a1a31694138e8ef355b3c8b817b2eb7ac0fa16889e057bac47cae31a0` |
| `protocol/station_second_attempt_freeze_record_v01.json` | `477df667dc545bb28747226762b3b77c0549251aa2832f73341398340ffc88d8` |
| `evidence/station_second_attempt_v01/TESTS_v03.log` | `59bfb7873973a75a19bc527d67cb5b7cd54738b9de150f2294f0c720c7579b63` |
| `evidence/station_second_attempt_v01/branch_s_rehearsal/SHA256SUMS.txt` | `106237d71ec72f6d9833f950282b4de2fb7fb023355cd9d3d8d8b0b216a5bc08` |
| `evidence/station_second_attempt_v01/branch_s_rehearsal/admission_refusals.json` | `cf9faa6dfd47878a640fcfa732818634f6ac3051564738d9cf3082c4eeb245fd` |
| `evidence/station_second_attempt_v01/branch_s_rehearsal/compare.json` | `d86f027cb8d6fd9e3608220dab55768451f7d0efb62011ed6183f5b10bdb39fc` |
| `evidence/station_second_attempt_v01/branch_s_rehearsal/records/data_domains_v02_ghcn_a_removed_v02.json` | `85d90528157f0236327385a295bd7e536153c014ae965ea7a6841d94cee0c5a6` |
| `evidence/station_second_attempt_v01/branch_s_rehearsal/records/data_domains_v02_ghcn_acquisition_acquisition_report.json` | `214d54ef63fd309a93d9a9f837ff1021a462c850c73d89c1dc7b4608aec31c96` |
| `evidence/station_second_attempt_v01/branch_s_rehearsal/records/data_domains_v02_ghcn_index_INDEX_RECORD.json` | `af5501ab4b4abf49ab3e530f055c499ac8b60bc0c4a91ccbaa168cf3dd045f5b` |
| `evidence/station_second_attempt_v01/branch_s_rehearsal/records/data_domains_v02_ghcn_invariance_v02.json` | `90e29caa8dbd28738bd2c4513db3dfcfaffbefe3a855d06af0dab91914f552e9` |
| `evidence/station_second_attempt_v01/branch_s_rehearsal/records/data_domains_v02_ghcn_static_ACCEPTED.json` | `afea9f8dc1700d0ed836061fda4cad46804bc6839d559d8da1cea1a263b2f207` |
| `evidence/station_second_attempt_v01/branch_s_rehearsal/records/data_domains_v02_ghcn_world_build_v02.json` | `e02db7706981ea0a06e958a0748f485ebb2014b50b4365b11ba6e26e90f732bc` |
| `evidence/station_second_attempt_v01/branch_s_rehearsal/records/data_domains_v02_ghcn_worlds_manifest.json` | `6f8a4711027106bf744dc6625b85ba6832c73ac07927109dcfecff113cd2edd6` |
| `evidence/station_second_attempt_v01/branch_s_rehearsal/records/data_domains_v02_second_attempt_start_v01.json` | `28507129685edb6815632d04d7cf0dadbd65b8243e4bbd5c7a66304f4d9abe59` |
| `evidence/station_second_attempt_v01/branch_s_rehearsal/records/protocol_station_second_attempt_admission_ghcn_v01.json` | `0ded538ed3eb49c85f4c9d5e6fe32bd36f004464f280e3a8be13fbf4b30b150d` |
| `evidence/station_second_attempt_v01/branch_s_rehearsal/rehearsal.py` | `9f65099099e42f3dbf2970d03609cb79c8b4b78e1b00336d8b5fa35ebae26d5a` |
| `evidence/station_second_attempt_v01/branch_s_rehearsal/static_files.json` | `a6574d843ed63b72c4159aed682a96b18755c80bd991578b59dec560704186eb` |
| `evidence/station_second_attempt_v01/draft_checks/TESTS_v01.log` | `b77452cd8cbdec81cf323fed9edd0c5477ff762c3900dd8a72b674f9350e34c5` |
| `evidence/station_second_attempt_v01/draft_checks/TESTS_v02.log` | `16e4827cb53f0393fe8ee95f1570063307fc46972639db8e772892a29ec0ca23` |
| `evidence/station_second_attempt_v01/draft_checks/check_rehearsal_worlds.py` | `47166d6215c5f7693c914e477c265d524e4e770393ea2811fdc1e7bdac79a81a` |
| `evidence/station_second_attempt_v01/draft_checks/check_usgs_formal_replay.py` | `f26d261ddca00054e6bc4fee71986c9d1752ad958c8cb1f687f9d5d8e09553c3` |
| `evidence/station_second_attempt_v01/draft_checks/mutation_checks_v02.json` | `e38dcfe22711ff73bf07d60b9182b55fdef6ea37c66effba0c76baecbca95b16` |
| `evidence/station_second_attempt_v01/draft_checks/rehearsal_worlds_check.log` | `f08cf8d77c6870e71e810f76d0c75b81cf07eeaa1b324257159bdf0efa3a4238` |
| `evidence/station_second_attempt_v01/draft_checks/rehearsal_worlds_check_v02.log` | `9efa437caf50eca8675daa75f9c0af8dbc0d872b873e90a43fbdeb2dd4367ae1` |
| `evidence/station_second_attempt_v01/draft_checks/usgs_formal_frozen_functions_v02.json` | `ff06f6dee29e4497ddbddb0457ce128a51e2a3f24c58f07514d0a7ab7a110f87` |
| `evidence/station_second_attempt_v01/draft_checks/usgs_formal_replay_result.json` | `4a7f28814e39bd94f56adc9c189049c7de051438be29c159f24db21c3e161687` |
| `evidence/station_second_attempt_v01/draft_checks/usgs_formal_replay_result_v02.json` | `5125c18264b3886cad12f39084762963eb22b94c61849d618fddbfd0354d60a8` |
| `evidence/station_second_attempt_v01/invariance/ghcn_static_other_calendar_shift_2130.json` | `a9307f22c0bb92ec3f8c8edff5a30c9f6591e9c2125b4bc8e65e9be137ab9098` |
| `evidence/station_second_attempt_v01/invariance/ghcn_static_rehearsal_calendar_shift_2191.json` | `89399a652acda6bbb8d5dfb78861c2eea2b617cdd073010de64580ea787f792b` |
| `evidence/station_second_attempt_v01/later_steps/EQUIVALENCE_v01.json` | `388179eb6e2d9445240f3ac31957d8c9fbbd0e733f198449c9feef00341cbfdd` |
| `evidence/station_second_attempt_v01/later_steps/REGRESSION_v01.log` | `41f8c5728468bac89aedf694ea4fbc9b252ba521f51897950806251440fbdec8` |
| `evidence/station_second_attempt_v01/later_steps/before_change/SHA256SUMS.txt` | `d5c0d4a2a6d9fe88e621b1690c4585643b4f9b229dff8ceed6d8ed704043ab3b` |
| `evidence/station_second_attempt_v01/later_steps/before_change/protocol/tpami_domain_analysis_plan_v01.json` | `35ab9d55c36a74a5b764bfbeafccbb2defea799c50cbb408444c159815484246` |
| `evidence/station_second_attempt_v01/later_steps/before_change/protocol/tpami_domain_runs_design_v01.json` | `67a7fabc546a6127ae5bdce0673d8a97d77c01efc2e024c299d137f98e39bdb7` |
| `evidence/station_second_attempt_v01/later_steps/before_change/scripts/analyze_gradpred_domain_v01.py` | `65853f2e04c29f2c852c9ff02876e65e3de8e09d164d3dfc0923e28960c4c1fe` |
| `evidence/station_second_attempt_v01/later_steps/before_change/scripts/analyze_gradpred_wind_v01.py` | `0511b2423cd3f33f023990b72107c12732156140f628ff455c2af3ba03ed5f8d` |
| `evidence/station_second_attempt_v01/later_steps/before_change/scripts/build_gradpred_domain_colab_v01.py` | `b604789d7d46306741dae7052fb5b3641a0b4d57dc65347baf0cb9829c82a744` |
| `evidence/station_second_attempt_v01/later_steps/before_change/scripts/build_gradpred_wind_colab_v01.py` | `83d94c9e522e982d0137198f432250a69111c47859c193b63b50461ca52221b4` |
| `evidence/station_second_attempt_v01/later_steps/before_change/scripts/build_tpami_domain_colab_v01.py` | `4677bdd6117620ffc1eb5620becf0ad9570ad5014dafe528063a086ecf1ff964` |
| `evidence/station_second_attempt_v01/later_steps/before_change/scripts/build_tpami_wind_colab_v01.py` | `653ad3d9753b1cd977fa4fe292523fdcf0764fc9ea58c4bfcbdc78f6a4917054` |
| `evidence/station_second_attempt_v01/later_steps/before_change/scripts/freeze_gradpred_domain_later_v01.py` | `635aa55f59c1eba68bed2bb6f965f2b7591a2993384470333b583569437a7f6f` |
| `evidence/station_second_attempt_v01/later_steps/before_change/scripts/freeze_tpami_domain_runs_v01.py` | `81dedfb48001f18af304ffe5256cbcae51c5db0a04fbabfd09b4cecda174a9d2` |
| `evidence/station_second_attempt_v01/later_steps/before_change/scripts/freeze_tpami_wind_runs_v01.py` | `70008b082cc2d4ee2ec1f5d1a0ac3f9cda9c2d5d4fc0cc1080e921386c04a237` |
| `evidence/station_second_attempt_v01/later_steps/before_change/scripts/run_tpami_domain_v01.py` | `2b53f755342e34b0f9121eb6f15c8e13a142a2b8019b68042b5ab8e2796afa39` |
| `evidence/station_second_attempt_v01/later_steps/before_change/scripts/run_tpami_wind_v01.py` | `c43e73359c1a0927bf85741b6df70e9beb4bf7543892c92bfd00fa4479296aaf` |
| `evidence/station_second_attempt_v01/later_steps/before_change/scripts/score_gradpred_domain_v01.py` | `36d91328c2bb03a7a9bd6e0cc851d09590bd8d794c4a5078592047fcdaa8a5d8` |
| `evidence/station_second_attempt_v01/later_steps/before_change/scripts/score_gradpred_wind_v01.py` | `a507c83d0c8f42a9ce21960db339da11a2899dec6c77d65b50244a6f64109224` |
| `evidence/station_second_attempt_v01/later_steps/before_change/scripts/verify_tpami_domain_session_v01.py` | `6db9c4efdff2e9eb02211eebbdc9768ff5571c376d7e013132e59b87fc1a8453` |
| `evidence/station_second_attempt_v01/later_steps/before_change/scripts/verify_tpami_wind_session_v01.py` | `faeaeb0cf3d44791c47d1ee2b1a5d6601d01ab598a2fa5d8945a9cb17d3411f1` |
| `evidence/station_second_attempt_v01/model_revisions/WEIGHT_FILES_v01.json` | `5ab71258a57a68cfa0ed6436051f0d8b96dc1a75d8dd448ffe65a483b5ea41df` |
| `evidence/station_second_attempt_v01/sequence_rehearsal/SEQUENCE_v01.json` | `6091b53925769b88cfff5d2e04a2a1515dfd0b2215f3448e5af20512f7aae382` |
| `evidence/station_second_attempt_v01/static_channel_check/RESULTS_v01.log` | `269979fed15038fa2c525134b925a52477da5217c4e4c0030ca98eed56d6021e` |
| `evidence/station_second_attempt_v01/static_channel_check/TESTS_v01.log` | `dff86e6927adaea7ce960f839cc1ecb5eb44a167fd2fd3efad101864eaedc814` |
| `evidence/station_second_attempt_v01/static_channel_check/affected_decisions.json` | `c5e5373a9e50f2964f8f420a0f7144c998fdf24fffdc93bd13c7934aae051b21` |
| `evidence/station_second_attempt_v01/static_channel_check/affected_decisions.py` | `160b1b18411cde6cc323503621d4d85937fef118443c6db2864ab1868afc8f6f` |
| `evidence/station_second_attempt_v01/static_channel_check/build_index.py` | `306f8106fd83e6f9a5eac3e53cfe92aa7a1ce7324ef3a0c1527bc7229585922e` |
| `evidence/station_second_attempt_v01/static_channel_check/canon_api.py` | `03a66544b9ed476fb9534a756c553ad1155dd8ac4678c7ee005fa52e352704d5` |
| `evidence/station_second_attempt_v01/static_channel_check/canon_static.py` | `a16b642b248dba0f16e3accb088dd01be8474ac384de16796b53c28b3dd236fd` |
| `evidence/station_second_attempt_v01/static_channel_check/compare_function_on_rehearsal.json` | `ea77cfaa9a6637f00b297879ce79ff6861069965839bc8ce901e063dd6b5dea1` |
| `evidence/station_second_attempt_v01/static_channel_check/compare_responses.json` | `c281518d92ee3857f352e65ffb54657a6128a36d48ce851ef519fc80b0aa72a7` |
| `evidence/station_second_attempt_v01/static_channel_check/compare_responses.py` | `c9572f44104722b84781a6bdc3039d397787f03c553f4e09f555135a7f71b4f3` |
| `evidence/station_second_attempt_v01/static_channel_check/end_to_end.py` | `4a8c6a5842fdcbad25348e196d45c11f1ac1b2e43b3a965bcbeb254ae3d2a578` |
| `evidence/station_second_attempt_v01/static_channel_check/fetch_static_ranges.py` | `91d02207af94acce63a201b98094f7753026eff7290b5cb011c7b958b73e1e9d` |
| `protocol/STATION_FIRST_ATTEMPT_OUTCOME_v01.md` | `859ded840f8125133940e3b8732d4e1f65553606f39f63f35cb867fa2ab6ba3b` |
| `protocol/STATION_SECOND_ATTEMPT_DRAFT_v04.md` | `40da1680745559d94095b134e6a48c1688133f980589e37b9cbfb540261dda2f` |
| `protocol/tpami_domain_analysis_plan_v01.json` | `41327fb20be4efb30e563c692d800055d33ce406ff60506200ab5e2586e3f25b` |
| `protocol/tpami_domain_runs_design_v01.json` | `9b81139d0ac29b9e44de58d57da1e08eea50a73a32745af210782f83cebbcecc` |
| `scripts/acquire_ghcn_v02.py` | `b8dce22aed869e208a37bba4aad4e636ccc825825c57b89eab08bc161e6f792e` |
| `scripts/analyze_gradpred_domain_v01.py` | `4bbbb8afd992ed651132cca131875db2d501a368531a6a0fa2098042def97abc` |
| `scripts/build_gradpred_domain_colab_v01.py` | `65415a7d5914d5f4fc2cec8f043a189b3ae4f9d5d1647f885ae24655dc2b6a5d` |
| `scripts/build_tpami_domain_colab_v01.py` | `76a04002cfaa6dcd36c1c4a4be3eed108fb61bc37385f493ce4c67ae0cafbfc5` |
| `scripts/check_second_attempt_later_steps_v01.py` | `fca368ba311aa31c2598c55c515d70671b9fe87627a3e7b10c95694883560ae2` |
| `scripts/freeze_gradpred_domain_later_v01.py` | `e6efb39c04aa30350d6f2fb3990b213aefd4d72dd864c8ab4404888e017c6c67` |
| `scripts/freeze_station_second_attempt_v01.py` | `35ed35440f4400adbb15ae5314308c054143000f9039c864c7cb63b1c6f9b87f` |
| `scripts/freeze_tpami_domain_runs_v01.py` | `2abf8647fdd5395e08bd9610059977f9831708ae44894feca20cc5c842cd2373` |
| `scripts/ghcn_static_source_v01.py` | `f0cfd37718280f849e17de82cdf20771d101309e60763508b3efaa83c18cb2e9` |
| `scripts/invariance_test_station_v02.py` | `37559cf184376dea035c755219ac49ac2545f66dcf1900f55308b09cecd8a849` |
| `scripts/prepare_station_worlds_v02.py` | `e371e8ab85279b2fb3f95ddd1bef83d9b1400ccc722bb73d70146d2e3c41512b` |
| `scripts/record_station_second_attempt_registration_v01.py` | `b1d226d0e42723ebe39205d5ac4149fe7afa190c5cbcc849bb8ae160003e73cc` |
| `scripts/report_a_removed_v02.py` | `faee3f0f1b5c4c336b688a0764dd59ca842f0fd836e18b90faebc1801d9fe905` |
| `scripts/run_tpami_domain_v01.py` | `de28f3bd3aea1a088896c6dd592bb13a6c0bb421beee4cb2b37de52bb9065cbb` |
| `scripts/run_tpami_wind_v01.py` | `b4351e68942217bf78af0ab8912eb181614c5236c1277b53bf292e548d7b61b1` |
| `scripts/score_gradpred_domain_v01.py` | `d3465d3992c0b505e88422aa3817b7bcc1524801711e0c15abb40ca12ee2bde7` |
| `scripts/second_attempt_admit_v01.py` | `357258db9084ad0061ea92caff7c9512fb4e1e3803efd55bc588c86946b87578` |
| `scripts/second_attempt_input_pins_v01.py` | `c9fc442024c9f7a52c7f3b0c84f931f15ae8ed23cd88f90bc40c91ecfe6648e6` |
| `scripts/second_attempt_start_v01.py` | `6efb15611f9e41ac6111acc5dfd9fec8655dfc97b173fd53c177030fb39df278` |
| `scripts/station_domains_v02.py` | `891a3550d596ca6c00e41bdbad52be92f7024d580aae01c000068dc928db30c5` |
| `scripts/station_second_attempt_v01.py` | `c82aed64be853d42236b208bb1c5fae1dfa990a273ccdf0cdf7f75203da88f6c` |
| `scripts/test_acquire_ghcn_v02.py` | `e415c790edb43f0549f910c427e48a20eb999820432d0ee58ce76c098dffc96b` |
| `scripts/test_freeze_station_second_attempt_v01.py` | `299a1d503d83e003d157b896490b082535b608c442a8c41e72dc311278c06212` |
| `scripts/test_ghcn_static_source_v01.py` | `bb49bf890a2515122236164b0ef0f4394b984db622aa658badec5f5706905479` |
| `scripts/test_prepare_station_worlds_v02.py` | `fa036eeac8ef94af96e6aa5abfe0a692fbc2d90874a5dc269372ab281a196cad` |
| `scripts/test_second_attempt_gap_analysis_v01.py` | `8d105d518b19bbe957582c00812d1c9412f00efc5cf4f49ec35dd939508ffb41` |
| `scripts/test_second_attempt_ghcn_checks_v01.py` | `5791fb2d06f0ab1c74969f70b76966d3f558aa373f748e790dc501a36f6ae778` |
| `scripts/test_second_attempt_later_steps_v01.py` | `1f8f45e1ce39a61b417642cecc52aa854dece68e94660b7b9d44fdebccc1e69c` |
| `scripts/test_second_attempt_usgs_path_v01.py` | `1dfd25aaa94ca9d459c92f50362700f13b11bd7b3570b138554d52ebc8fc7384` |
| `scripts/verify_tpami_domain_session_v01.py` | `5f183981154131fcdb5796e2a320d2002783e840a28b48d9c318bd2e3067891f` |
| `protocol/auditor_methods_evaluation_v03.json` | `a6248c62e19307133068b335808c88b1198520bbc171d92a96aafa87991f5b7a` |
| `protocol/auditor_methods_evaluation_freeze_record_v03.json` | `250b99699897ed28024d2342b48a5bb4689294202d1bc9f2479dcff4f3cf9542` |
| `scripts/evaluate_auditor_methods_v03.py` | `30bd07eed97dcde20223ea9722a595064f36b80177537ea0ebad217d7d4cf5bc` |
| `evidence/auditor_methods_v03_prefreeze/BOUNDARY_CASES_v01.json` | `519de16b1cf2e4419c714700b744ccef1be322eddcfbb5cc74df2c14100de565` |
| `evidence/auditor_methods_v03_prefreeze/TESTS_v01.log` | `f2815af781589cc4ba315e3b4ceae477b67b361256e7c5aa0939002cb2069ab9` |
| `protocol/AUDITOR_METHODS_EVALUATION_DRAFT_v05.md` | `eed8d9c3cd662948119fea39a558291a4e5fb4ad9f40ddd796cd666e293ee295` |
| `protocol/auditor_methods_evaluation_freeze_record_v02.json` | `cd398d78c31ab242cf128ce9527756198500b2c946eb3ef8f9fd0e4d63f5dddd` |
| `protocol/auditor_methods_evaluation_v02.json` | `a6da893346bd725972a311f9602223d7808e775cacc26e2e5b30f7cf8a8ead69` |
| `scripts/analyze_tpami_domain_v01.py` | `32038c0c9db54c79e61af84effb49d48e12afbdafbfa30b6004b75acb7ee205c` |
| `scripts/analyze_tpami_main_wiki_v01.py` | `959bc14e2056c280099182cc83d035be9dc8ed6587fbb9aabb8b3079b07053d3` |
| `scripts/evaluate_auditor_methods_v02.py` | `b280cf5fd4535b622ef77e877fd497dc9823841cc21443cba927fdd79fedfacf` |
| `scripts/freeze_auditor_methods_evaluation_v03.py` | `06ba9a88399f86b122b51c605f9c60f04caa9ca7248a01b89d171dfb80a264ca` |
| `scripts/score_tpami_wiki_v01.py` | `e6f2250593e933d1cd2d3b0525d18407bf07e8f7c81780005a28f8e38620ee92` |
| `scripts/station_domain_set_v01.py` | `e2660a9cb763b7d0ec78513d406a871d7217eeff93b86135bdbd92845f87a829` |
| `scripts/test_evaluate_auditor_methods_v03.py` | `ba126399b98929bc63d442d10ea3819cf2c840d401a266ff1000a37f2617c331` |
| `scripts/test_freeze_auditor_methods_evaluation_v03.py` | `89c321b5ec7f9fa3b6b2d9646fc66b3e3212ec533fbfa36c59dafa26d040a619` |
| `scripts/tpami_policies_v01.py` | `b2d5339872c4268190fb4d9cb13647c2e3e5bdefa81a2ea3d851877942a6bb67` |
| `protocol/single_domain_gate_record_v01.json` | `b5b6eb258a8fe26281a2d0432baf46a222b62a9524491e56e2c10e867dd7c598` |
| `data/domains_v01/formal_launch_v01.json` | `994fe9c06b7001a6a45639dc1f28a8cf1fa5a5420f7d77eefa1d0b2ce05c0c76` |
