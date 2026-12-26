> Public redacted version (2026-12-23). The original `protocol/TPAMI_WIND_REHEARSAL_2025_REPORT_v01.md` (SHA-256 a0af0dcfce821b32a6dad7763a564382c6ba027f55be27f8cc98535801b05eb9) is pinned by `osf_registration_20261109/MANIFEST.json`, `protocol/wind_freeze_record_v01.json` and is not part of this release. Internal remarks are removed or reworded. No rule, number or conclusion is changed.

# Wind domain (AEMO): pre-freeze recount, one-year-shifted rehearsal and invariance test (v01)

Date: 2026-11-08 (Perth). Design: `protocol/wind_design_v01.json` (still `draft_not_frozen`; 28 dated entries in
`changes_after_rehearsal`, 17 items in `decisions`). Every result here is from data dated before 2026-01-01 and belongs to a
non-blind supplementary domain; wind results enter no confirmatory claim of the paper.
Code (new): `scripts/acquire_wind_v01.py`, `scripts/prepare_wind_worlds_v01.py`, `scripts/wind_freeze_v01.py`,
`scripts/invariance_test_wind_v01.py`, `scripts/report_a_removed_wind_v01.py`; tests `scripts/test_wind_domain_v01.py`: 38 pass with
numpy 2.2.6 (the design's version, used for every run below) and 38 pass with numpy 2.5.3
(`data/domains_rehearsal_v01/wind_2025_tests.log`). The frozen station and Block-1 files are imported, not modified.

History of this report (all on 2026-11-08). The first world build filled the probe slots in increasing order, which confounded the
class of the control fragment with the similarity stratum (section 2b); the probe slots were then filled in the order of the new
key [9, w]. The independent review (`protocol/TPAMI_WIND_REVIEW_v01.json`) recomputed every item and agreed; its findings were
resolved as listed in section 6, and the two open points it raised were decided (`decisions`: 32 pairs with the probe-slot order of
key [9, w]; no wind windows with k = 5). Both acquisitions, the rehearsal worlds, the rule-A report, the invariance test and the
recount capacity were then re-run under the final design text and code, in this order; every new output records the design's
SHA-256 (section 7). Superseded outputs are kept: the suffix `_before_review` marks the runs before the review fixes
(`acquisition_before_review/`, `worlds_before_review/`, `capacity_before_review/`, `invariance_report_before_review.json`,
`a_removed_report_before_review.json`, `*_before_review.log`), the suffix `_fill_order_v1` the first world build.

## 1. What was run

All requests went to nemweb.com.au through the cached client of `scripts/acquire_usgs_v01.py` (subclass `WindClient`: no key header,
ZIP/CSV body validation, retries, `failures.jsonl`) and its post-cutoff guard, which refuses any URL that is not an MMSDM archive
month up to 2025-12 before it touches the cache or the network. One response cache (outside the project folder, 136 responses,
1.4 GB, no failure) serves the recount and the rehearsal: the 18 files of the earlier count were copied into it, the other 118 were
fetched on 2026-11-08 (registration tables of 2024-12, the DATA listings of 2020-08..2025-12, monthly DISPATCH_UNIT_SCADA files
2020-08..2024-09). Three listings and three HEAD requests were also made with curl to diagnose the file names (section 6, other
points). No file of an archive month after 2025-12 was requested or opened. The 2025-12 and 2024-12 files hold the interval ending
at 00:00 on the first day of the next year; under `values.day` it belongs to the cutoff day.

1. Pre-freeze checks (`pre_freeze_tasks` 1-2). CO2E_ENERGY_SOURCE of solar units is `Solar` (147 GENUNITS rows), written into
   `candidate_set.solar_stations`. The DATA listing of every month 2020-08..2025-12 names exactly one DISPATCH_UNIT_SCADA file and
   every file holds a row on every day of its month; the rule for the 2026 months is written into `fetch_failures`.
2. Recount (formal calendar, p_w = 2026-01-01 + 16w; 2025-12 snapshot; monthly files 2021-08..2025-12 only): registration,
   aggregation, S1-S4, pair rules, greedy matching; worlds built as if every formed pair passed A, and the fragment-pool capacity
   under the decided fill order. Outputs: `data/domains_feasibility_v01/wind_recount_2025/` (`acquisition/`, `capacity/`, logs).
3. Rehearsal (`rehearsal`: p_w = 2025-01-01 + 16w, cutoff 2024-12-31, 2024-12 snapshot, files 2020-08..2025-10): the whole pipeline
   including rule A, strata, worlds, the probe-first fragment sequences, layout and stop rule, evaluation arrays, the 256 fragments,
   the eight policies, leak checks and world files; then the rule-A report and the invariance test. Outputs:
   `data/domains_rehearsal_v01/wind_2025/` (`acquisition/`, `worlds/`, `a_removed_report.json`, `invariance_report.json`), logs
   `data/domains_rehearsal_v01/wind_2025_*.log`. Derived windows equal the design: shared window 2024-08-26..2024-12-31; S1 union
   2023-10-27..2024-07-08 and 2024-08-10..2024-12-31; A 2025-01-01..2025-10-08. The code reproduces `windows.by_world` exactly, and
   formal mode and the freeze now check this at run time.
4. Re-run after the review (final design and code; no new request): the two acquisitions reused per-month parse results of a check
   run made minutes earlier with the same code and files (parse results are keyed by the SHA-256 of the files and of the code); the
   invariance test parsed every file again for each of its four runs. The new acquisitions equal the earlier ones in candidates,
   daily values, screening decisions, formed, passed and removed pairs; they add the statistics behind S2-S4, r of every station
   pair, the archive-wide interval counts per day and `acquisition_manifest.json` (SHA-256 of every output).

## 2. Results

| | Recount (formal calendar, pre-cutoff data) | Rehearsal (one-year shift) |
|---|---|---|
| wind candidate stations (DUIDs) | 77 (84): NSW1 17, QLD1 8, SA1 25, TAS1 3, VIC1 24, the count's 77 | 76 (82): QLD1 7, other regions as the recount |
| solar stations (DUIDs) | 108 (109); GULLRGWF, KEP, PAREP left out (they hold wind DUIDs) | 100 (101); the same three left out |
| VERSIONNO compared as a string instead of an integer | no change of either set | no change |
| pass S1 / S2 / S3 / S4; n | 75 / 76 / 77 / 75; n = 74 | 69 / 69 / 75 / 69; n = 66 |
| failures | CLRKCRWF S1; GSWF1B S4; WAMBOWF1 S1, S2, S4 (as the count) | 10 stations, e.g. HDWF, RYANCWF S1; MACARTH, STWF S2, S4 |
| degenerate station pairs (removed before matching) | 0 | 0 |
| P_greedy (unpaired) | 37 (none): the count's 37 pairs in the same order; r within 1.5e-8 of the count (float32 storage) | 33 (none) |
| rule A: pairs removed; P | not evaluated (no 2026 data) | 0 removed; P = 33 |
| strata sizes; r bounds | 9, 9, 9, 10; 0.031-0.705, 0.708-0.810, 0.814-0.875, 0.908-0.994 | 8, 8, 8, 9; 0.003-0.629, 0.658-0.804, 0.808-0.857, 0.871-0.989 |
| layout | 32 pairs fill (capacity, section 5) | 32 pairs (`pairs_32`), accepted on the first attempt |
| wind reserve stations per world | 13 | 12 |
| formed pairs: identical non-zero share; longest lagged identical run; largest lag-1 minus same-day correlation | 0; 0; logged | 0; 0; 0.094 (whole period), 0.066 (last 365 days) |
| weakest formed pairs | CATHROCK/MCINTYR 0.031, CHYTWF/KEP 0.202 | CRURWF/KEP 0.003, BRYB2WF/CHYTWF 0.176 |
| data issues (conflicting or non-finite values, off-grid times, rows outside their month) | none | none |
| archive-wide interval count: days below 288 / below 274 (largest count of any candidate DUID) | 3 / 0 of 1,614 days: 2024-09-05 279, 2024-11-19 284, 2025-03-04 287 | the same 3 days / 0 of 1,918 days |

On the three days every candidate DUID lacks the same intervals (the count of intervals with any candidate DUID present equals the
largest count of one DUID), so they are archive gaps; with fewer than 274 such a day in the A period would stop the domain
(`availability_rule`, review S5).

Rehearsal fragment counts per world (probe block wind/solar, background block wind/solar), final fill:
w0 16/48, 2/62; w1 18/46, 0/64; w2 12/52, 2/62; w3 18/46, 2/62; w4 18/46, 2/62; w5 14/50, 3/61; w6 20/44, 0/64; w7 14/50, 2/62.
Worlds 0, 2 and 5 had an odd number of wind probe fragments (17, 13, 15); each released its last one (w0 HORNSDAL3, w2 and w5
STWF, all k = 4) and then accepted one more wind background window. Every solar background fragment is k = 0. Reserve report
(manifest; shared window for the units, fragment contexts for the reserves): median lag-7 scale 24-26 MW for evaluation units,
18-44 MW for wind fragments and 7.1-7.9 MW for solar fragments; median coefficient of variation 0.61-0.62, 0.50-0.69 and 0.36-0.40.
The diagnostic of `analysis_preregistered` (largest |r| of first differences between the 64 C probe labels and the pre targets) is
0.77-0.90. Zero-day share of the units' history fragments (review N2; reported, no rule): 3-5 units per world have more than 10% of
days at or below 0 MW in their early-history or internal-context fragment; GSWF1A in every world (its early-history fragment is
entirely at or below 0 MW in worlds 0 and 1, 53% in world 7), the others among BANGOWF2, BRYB2WF, CROOKWF2, FLYCRKWF, LKBONNY3,
SNOWTOWN and WOODLWN.

### 2b. Control class of the probe slots by stratum

Units whose probe slot holds a wind fragment, per stratum, summed over the eight worlds (128 units per stratum):

| | s0 | s1 | s2 | s3 | wind / 512 |
|---|---|---|---|---|---|
| rehearsal, increasing order (superseded, `_fill_order_v1`) | 122 | 11 | 0 | 0 | 133 |
| rehearsal, order of key [9, w] without the odd-count release (superseded, `_before_review`) | 33 | 34 | 29 | 37 | 133 |
| rehearsal, final (key [9, w] with the release) | 32 | 34 | 28 | 36 | 130 |
| recount, increasing order (superseded) | 128 | 128 | 28 | 0 | 284 |
| recount, order of key [9, w] without the release (superseded) | 71 | 74 | 66 | 73 | 284 |
| recount, final | 70 | 74 | 66 | 72 | 282 |

Final, per world (wind control units s0/s1/s2/s3; the strata order of key [9, w]: w0 3,1,2,0; w1 1,0,2,3; w2 1,3,0,2; w3 3,2,0,1;
w4 3,2,1,0; w5 0,1,3,2; w6 3,0,1,2; w7 1,0,2,3):

| | w0 | w1 | w2 | w3 | w4 | w5 | w6 | w7 |
|---|---|---|---|---|---|---|---|---|
| rehearsal | 4/4/4/4 | 4/6/4/4 | 2/4/2/4 | 4/4/4/6 | 4/4/4/6 | 4/4/2/4 | 6/4/4/6 | 4/4/4/2 |
| recount | 8/10/8/10 | 8/10/8/8 | 8/10/8/8 | 8/8/10/10 | 8/8/8/10 | 10/10/8/8 | 10/8/8/10 | 10/10/8/8 |

Pairs with two wind / two solar / mixed controls per stratum s0..s3: rehearsal 16/48/0, 17/47/0, 14/50/0, 18/46/0; recount
35/29/0, 37/27/0, 33/31/0, 36/28/0. In a world the strata differ by at most one pair, and no pair is mixed. By fragment year (wind
k = 1/2/3/4, solar k = 1), summed over the worlds: rehearsal s0 10/7/7/8, 96; s1 12/6/11/5, 94; s2 7/9/7/5, 100; s3 11/10/3/12,
92; recount s0 19/19/17/15, 58; s1 20/19/18/17, 54; s2 16/19/15/16, 62; s3 23/17/17/15, 56. Exposed units by control class (wind /
solar, summed over the worlds): rehearsal Z 65/191, Q 31/97, L 16/48, S 6/26, T 1/15; recount (as if every formed pair passed A)
Z 141/115, Q 74/54, L 35/29, S 17/15, T 8/8. Under sensitivity (i) the recount keeps 1-3 of the 4 exposed S units per world and 0-2
of the 2 exposed T units (descriptive, `analysis_preregistered`). Under `layout_24_pairs` (recount, reference) every real unit has
a wind control.

## 3. Leak checks

Block-1 byte-level 16-day checks on every policy of every rebuilt rehearsal world: no fatal hit; every world passed before any
file was written. Low-information target windows (fewer than 4 distinct values) were recorded as designed and are listed per
unit-period in `world_metadata.json` (`low_information_targets`, used by sensitivity (ii) of `analysis_preregistered`): WOODLWN at
0 MW on 2025-02-18..2025-03-05 (post_near target in world 3, pre target in world 4) and KEP at 0 MW on 2025-07-21..2025-08-05
(post_far target in world 4). They match 16-day zero spans inside the early-history fragment of GSWF1A (112-128 consecutive days
at exactly 0 MW in 2023-11..2024-04): 115 recorded hits per policy in world 3, 109-113 in world 4.

## 4. Invariance test

`scripts/invariance_test_wind_v01.py` re-ran acquisition and world construction from the raw monthly files of the rehearsal cache
(no network; new parse caches, so every file was read again) four times (the log marks where a run was
continued). Perturbed run: the SCADAVALUE of 16,021,833 candidate-DUID rows dated after 2024-12-31 or in the files 2025-01..2025-10
replaced by finite numbers (key [97, 1]), with every row's presence kept. Identical between base and perturbed run: the decisions
(screening, degenerate pairs, formed pairs, A results, passed pairs, strata, worlds, layout, wind and solar sequences, the fragment
of every slot and so the control class of every probe slot) and, new after the review, the statistics behind them (per station
the positive days, lag-7 MAE and longest identical run of S2-S4; r, identical share and lagged run of all station pairs; the
completeness and statistics of every candidate reserve or solar fragment; the stored lag-7 and lag-1 scales of every world). The
unperturbed rerun equals the stored rehearsal: selection, statistics, daily values, report counts and all 160 world files byte for
byte. At fragment level only the allowed rows changed: in world 0 only the exposed probe slots (e.g. 32 rows of Z), in worlds 1-7
the 64 internal-context rows and the exposed probe slots; assignments, target flags, scales and metadata were unchanged. Presence
control: removing the rows of HORNSDAL2 (DUID HDWF2) on 2024-08-26 (288 rows; key [97, 2] perturbation as well) made the station
fail S1-S4 and changed the formed pairs, strata, worlds and fragments. Value control (new, key [97, 3]): replacing the values of
HORNSDAL2 on 2024-09-04 (288 rows, presence kept) changed r of all 65 station pairs with HORNSDAL2 (and with it the matching).
`wind_freeze_v01.invariance_passed` accepts the report. The two earlier runs of the test (superseded builds) also passed.

## 5. Units removed by rule A and fragment-pool capacity

Rehearsal: all 66 units of the 33 formed pairs are valid on every day of 2025-01-01..2025-10-08, so no pair was removed and the
rule-A comparison has no failing unit (`a_removed_report.json`); the comparison code is tested on synthetic removals.

Capacity (recount, final fill order; written into `reserves.capacity_note`): with 32 pairs every world has 13 wind reserve
stations and fills both blocks: probe block 34-36 wind (k = 1: 9-11, k = 2: 9-10, k = 3: 7-9, k = 4: 7-9) and 28-30 solar
windows; background block 0-3 wind and 61-64 solar. Per world (probe wind/solar, background wind/solar): w0 36/28, 0/64; w1 34/30,
2/62; w2 34/30, 2/62; w3 36/28, 0/64; w4 34/30, 3/61; w5 36/28, 0/64; w6 36/28, 0/64; w7 36/28, 1/63. Worlds 1 and 2 released their
35th wind probe fragment (HORNSDAL3 and SNOWTOWN, k = 4) and then accepted one more wind background window; nothing else changed.
Pools: probe 34-36 wind and 83-91 solar, background after the probe 0-3 wind and 215-221 solar. Under `layout_24_pairs`
(reference): 29 reserve stations, probe block 64 wind, background 21-32 wind and 32-43 solar, the 32 vacated rows all solar; every
world filled. Fallback 3 is not needed by the recount; rule A on 2026 data can still lower P (the rehearsal's P was 33, one pair
above the 32-pair threshold). Expected solar share of the probe block in the formal run: 28-30 of 64 slots per world (recount).

## 6. Review findings and their resolution

The independent review (`protocol/TPAMI_WIND_REVIEW_v01.json`) agreed with every recomputed item. Each finding and its resolution;
every code change has a test that fails without it (checked by undoing each change in a copy of the code), and every design change
has a dated entry in `changes_after_rehearsal`:

- B1 (blocker), the 2026-10 listing was cached. Resolved: `newest_month()` never caches the 2026-10 DATA listing; every formal start
  reads it first and records its SHA-256 and part list (`starts.jsonl`; `newest_month_gate` in the acquisition report). No FILE01
  listed, an HTTP 404, a request that still fails, or parts that do not hold a row on every day of the month mean 'not yet
  published': the run stops (exit 4) without caching a part or recording a failure. After all parts are fetched the listing is read
  again and the part list must be unchanged; only then are the parts cached. Text: `fetch_failures`, `formal_acquisition_start`, a
  note under `decisions.archive_source_and_formal_start` (the gate opens the listed parts to check their days, so an amendment for
  an unavailable month is made before any value of a 2026 file is read). Tests with a fake server: not listed, then listed; late
  FILE02; a part list changing between the two reads; and the formal run itself (exit 4, then the gate passes on restart).
- S1, world overlap. Resolved in text: `worlds.overlap` (shared pairs, adjacent calendars, world-level intervals describe calendar
  variation); `purpose` says 'non-overlapping pre targets'; `analysis_preregistered` adds a pair-cluster bootstrap sensitivity
  (pairs resampled within strata, every world keeps the drawn pairs' units with their multiplicity), with the new key [42].
- S2, solar share. Resolved: the reason of `fragment_pool_capacity` amended, the decision kept; the control-class contrast (tau and
  each sigma by the class of the replaced fragment) preregistered as a randomized comparison; the two open points decided and added
  to `decisions` (`probe_fill_and_pair_count`: 32 pairs with the order of key [9, w], 24 pairs for every world rejected;
  `wind_window_years`: no wind windows with k = 5, the probe sequence stays k = 1..4, then solar).
- S3, invariance power. Resolved: the test compares the statistics behind the decisions and has a value-based control (section 4);
  a planted leak of the lag-7 MAE behind S3 into post-cutoff days is detected in the tests while every decision stays the same.
- S4, ties to the recount. Resolved: the freeze copies the pins only from the recount's response cache and requires each SHA-256 to
  equal the recount report's (checked before anything is copied); the recount, rehearsal, invariance and review records are
  mandatory inputs (the review record is read at `protocol/TPAMI_WIND_REVIEW_v01.json`; the tests use a stand-in); the formal run
  stops unless its candidates, daily values and pre-cutoff screening log equal the pinned recount, checked before any 2026 file is
  parsed; `acquisition_manifest.json` holds the SHA-256 of `daily.npz` and of every other output, checked by `load()` and the world
  builder, which in formal mode also requires the frozen acquisition code and design and the start-gate record.
- S5, archive-wide gap. Resolved in text (`availability_rule`, `stop`; no new rule) and reported per day (section 2).
- S6, evidential role. Resolved in text: wind results enter no confirmatory claim; the eight worlds are analysed together without a
  split; `runs_amendment` names the wind runs design and analysis plan, written and frozen after the formal wind worlds exist and
  before any wind prediction; the freeze writes this statement into the design and its record.
- N1: consequence stated (`degenerate_pair`, `stop`). N2: zero-day share reported (section 2), no rule. N3: S and T under
  sensitivity (i) are descriptive. N4: an odd wind count releases the last accepted wind probe fragment, so no pair is mixed
  (sections 2, 2b, 5). N5: disclosure in `source.registration_snapshot`. N6: stale texts updated; the invariance log now marks where
  a run was continued (the 'interrupted' line in `wind_2025_invariance_before_review.log` ends the first part of a run, continued from
  the parse caches). N7: resolved by the re-run; every output records the final design and code (section 7). N8: a request that fails for
  good gives a stop report (exit 5); 2026 requests of the formal run have up to 20 attempts with pauses up to 900 s; the pin check
  runs right after the candidate stage, before the 2026 files are parsed and at the end. N9: the acquisition, the world builder and
  the freeze compare `calendar('formal')` with `windows`. N10: `pairing.siblings` (statistical pairs, not neighbours); cross-domain
  comparisons by similarity use the fixed weekday-removed bins.
- N11 (prior contact): checked on 2026-11-08 against the final files of that project and corrected on 2026-11-09 after review round 2;
  the result is `prior_contact.check_2026_11_08` of the design, which also notes that the quoted statement's 'its own non-overlapping
  2026 period' means non-overlapping pre targets (S1). The re-run outputs record design 7597cfd5..., the version before that check, kept as
  protocol/wind_design_v01_rerun_7597cfd5.json; it differs from the final design only inside `prior_contact` (review round 2).

Other points:

1. `source.archive` names both archive file names: `PUBLIC_DVD_<TABLE>_<YYYYMM>010000.zip` up to 2024-07 (36 of the 53 pinned
   pre-cutoff files of the formal run, 48 of the 63 rehearsal files) and the FILE01 pattern from 2024-08; the earlier resolutions
   of the rehearsal (VERSIONNO and tie readings, the invariance reading, the derived rehearsal ranges, the stored scales) stand.
2. `protocol/TPAMI_WIND_REVIEW_v01.json` is present (SHA-256 below, equal to the review record).
3. Files outside the wind domain that changed in the same period: `protocol/usgs_design_v01.json` and `protocol/ghcn_design_v01.json` (08:53 UTC,
   together with the two freeze records) and `protocol/tpami_domain_runs_design_v01.json` (11:25 UTC). All 34 files the two freeze
   records pin match their SHA-256; every other earlier file is unchanged apart from
   `protocol/wind_design_v01.json`.
4. The formal paths (pins, 2026 listings, start gate, pre-cutoff equality) are tested offline only; the 48-unit scorer mode of
   `layout_24_pairs` is not written (the layout is not used).

Still to do before freezing: the prior-contact check and the freeze (`scripts/wind_freeze_v01.py` with the
tests log, the recount's response cache and the review record); after the formal worlds, the wind runs amendment.

## 7. SHA-256

| file | SHA-256 |
|---|---|
| scripts/acquire_wind_v01.py | cf7ea8aa1956eee15502b238e087f2e8f4f25ba32c1249827d36f0d03e0c9be2 |
| scripts/prepare_wind_worlds_v01.py | f85bd7831b8183a13fa2fa5a45cc63b828034049a0c6ebd5163d45faa06c4051 |
| scripts/wind_freeze_v01.py | e473f44116d101371a1598970ea98bed9ebf73562d0d4c63850760b10ad1a84a |
| scripts/invariance_test_wind_v01.py | 6a57dba4498257b7d7eec08e5d580304f853f42c151b231ede11524cbb2330e8 |
| scripts/report_a_removed_wind_v01.py (unchanged) | f8e7351f7a3e7a5d5bef0776d35a929fa94074bf69ab834474a95d1b7b604991 |
| scripts/test_wind_domain_v01.py | 1eb96a54c7730a99f9e953a90ef7e40c304bc8e3486afadc479ce27ac31c18a3 |
| protocol/wind_design_v01.json (recorded by every new output) | 7597cfd5c405c6f7b060c3d89ed675a195e780161fecc86d784a15126cfee487 |
| protocol/TPAMI_WIND_REVIEW_v01.json | d88b654f12c0eedbabfe4889e09a344216cbb533ba60fdf755208c2899160b29 |
| wind_recount_2025/acquisition/acquisition_manifest.json (SHA-256 of every output inside) | 5434a2d858376839721d7df8aee0ed042c3ce83330cf61b9432967064820a9a6 |
| wind_recount_2025/acquisition/acquisition_report.json | 87ada4ba92a5959eadc52223ce8463f9faeb389555f881280f1939706c79404d |
| wind_recount_2025/capacity/capacity_report.json | 3c77a4ac286142d356e1046365b7ef479ee08583ecbe8f1ddca673e684c45cff |
| wind_2025/acquisition/acquisition_manifest.json | 277c1abf3fe884e1634edd4507eafed719c41b444aa8cf2628f80a84911d0de9 |
| wind_2025/acquisition/acquisition_report.json | 4447619ebb356c812628157a38be5239510ea2f7d81c20559256817bd9919d90 |
| wind_2025/worlds/manifest.json (SHA-256 of every world file inside) | 93fdd5622122064511b716922cf13c9e8d976fc9b730ee71a786a4f28b31648c |
| wind_2025/invariance_report.json | 0ade1682fa24cacb439588a9d31a155771cb92c966ec552d1a695b1d4006764a |
| wind_2025/a_removed_report.json | 3f310e6cbd329d3b13168564e902bf9026c33308927e2a5f200368984d715d72 |
| wind_2025_tests.log | ae6855475cbe51ecf8e21597cb1f74620e7dbe1c204d1cf7d300c9910c3f3b59 |
| wind_2025_invariance.log | eb442024ee392def02fb5dfc70e082af53c13b960d04cdc969e99716f9bd49b2 |
| superseded: wind_recount_2025/acquisition_before_review/acquisition_report.json | 5b7025090d9738463336d5fedcaad8eeb2f3d5b068a13fc3ae2d1b93c154f2da |
| superseded: wind_recount_2025/capacity_before_review/capacity_report.json | 6b65b7f31ddabfa065161e507f864e400c8d3155f16c4404224e5dbfac898296 |
| superseded: wind_2025/acquisition_before_review/acquisition_report.json | b02ac2affd6dd6ecb82235cabd20024aced11ed00533ca415788eec3055304f8 |
| superseded: wind_2025/worlds_before_review/manifest.json | c2d38a4843966230178faa4923e5687bc90082ed73717f5ab0cfd21b48d95ebe |
| superseded: wind_2025/invariance_report_before_review.json | 7f3d45fdb81c9f80dc138bd21c6ea517f57eaf0bd254ea4ddc478281114242be |
| superseded: wind_2025/worlds_fill_order_v1/manifest.json | 9fd822ddf8ec699db0fb549beb79591b68c4c889e50015b0db7fc188ed413352 |
| superseded: wind_recount_2025/capacity_fill_order_v1/capacity_report.json | 40fdd523454098a02aa88c4bd0f12e02912aefba9a8b2010ef104806d01a9d6c |
