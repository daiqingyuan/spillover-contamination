> Public redacted version (2026-12-23). The original `protocol/TPAMI_DOMAIN_REHEARSAL_2020_REPORT_v01.md` (SHA-256 ee8832191480552db371ea7a03c57c592295d43a3e902ecbf73465c570aec817) is pinned by `osf_registration_20261109/MANIFEST.json`, `protocol/ghcn_freeze_record_v01.json`, `protocol/usgs_freeze_record_v01.json` and is not part of this release. Internal remarks are removed or reworded. No rule, number or conclusion is changed.

# Station domains: 2020 rehearsal, invariance test and 2026 feasibility trial (v01)

Date: 2026-11-07 (Perth). Designs: `protocol/usgs_design_v01.json`, `protocol/ghcn_design_v01.json` (both still `draft_not_frozen`).
Code: `scripts/acquire_usgs_v01.py`, `scripts/acquire_ghcn_v01.py`, `scripts/tpami_domain_common_v01.py`,
`scripts/prepare_station_worlds_v01.py`, `scripts/invariance_test_station_v01.py` (tests: `scripts/test_station_domains_v01.py`,
`scripts/test_prepare_station_worlds_v01.py`, `scripts/test_acquire_ghcn_v01.py`; 28 tests pass in a Linux environment and on
the local computer with numpy 2.2.6, `evidence/TPAMI_DOMAIN_TESTS_20261107b.txt`), `scripts/report_a_removed_v01.py`,
`scripts/station_freeze_v01.py`.

## 1. What was run

As the designs require before freezing, the whole selection pipeline ran with every date shifted back by 2191 days
(2026-05-01 becomes 2020-05-01; data 2018-01-01..2020-10-31; candidate rule first year <= 2017 and last year >= 2020):
candidate stations, global mutual-nearest-neighbour pairs, fetching in the logical candidate order, screening (S1-S4,
degenerate pair, A), world count, quartile strata, worlds, main reserves, bridge reserves, evaluation arrays, the 256
control fragments per world, the eight policies plus the bridge policies, and the Block-1 leak checks.

- USGS: run on the local computer in restartable parts (the response cache is written atomically, so
  an interrupted run continues from it). After an anonymous rate limit (HTTP 429, Retry-After 2532 s) the requests used a
  free USGS API key supplied only at run time through the environment variable `USGS_API_KEY`; the key is not in any file
  (checked). Outputs: `data/domains_rehearsal_v01/usgs_2020*`.
- GHCN-Daily TMAX: run in a Linux environment (no key needed). Outputs and the response cache are in
  `data/domains_rehearsal_v01/ghcn_rehearsal_feasibility_v01.tar.xz` (runs 1-2 and the feasibility trial), `ghcn_run3_v01.tar.xz`
  and `ghcn_run4_v01.tar.xz` (new responses and outputs of runs 3 and 4; each archive has a per-file SHA-256 list, checked
  after extraction), extracted to `data/domains_rehearsal_v01/ghcn_2020*` (the feasibility part to
  `data/domains_feasibility_v01/ghcn_2026`). The current folders hold run 4; earlier runs are in `*_run1`, `*_run2`, `*_run3`.

## 2. Results

| | USGS discharge | GHCN TMAX |
|---|---|---|
| candidate stations | 8,634 (9,031 passing series) | 14,630 |
| candidate pairs (tier 1 / tier 2) | 2,684 (2,581 / 103) | 4,140 (3,727 / 413) |
| run 1: screened / passed | 696 / 512 (73.6%) | 2,762 / 512 (18.5%) |
| run 1: world build | not completed before the rule change | **stopped by the leak check** (section 3) |
| run 2 (with the copied-record rule): screened / passed | 699 / 512 | 2,926 / 512 |
| run 2: worlds W, strata upper bounds | 16; 0.410, 0.748, 0.910 | 16; 0.695, 0.897, 0.959 |
| **run 3** (after the independent review: time-alignment rule, same-station bridge, 100 km rule for main reserves): screened / passed | 776 / 512 | 4,029 of 4,140 / 512 |
| run 3: pairs dropped as time-shifted (all screened pairs) | 73 | 1,055 |
| run 3: worlds W | 16 (every world filled with 64 main reserves, no reuse) | 16 (same) |
| run 3: bridge worlds (w = 0..3) | all four; bridge reserves = main reserves | all four; bridge reserves = main reserves |
| run 3: strata upper bounds | 0.521, 0.795, 0.922 (log1p first differences) | 0.847, 0.932, 0.965 (raw first differences) |
| **run 4** (after the second review pass: alignment also checked over the last 365 days of the screening period): screened / passed | 809 / 512 | 4,051 of 4,140 / 512 |
| run 4: pairs dropped as time-shifted (all screened pairs) | 103 | 1,101 |
| run 4: worlds W; bridge worlds | 16 (all filled, no reserve used twice); 0..3 all kept | 16 (same); 0..3 all kept |
| run 4: strata upper bounds | 0.561, 0.810, 0.925 | 0.851, 0.932, 0.965 |
| leak-check hits in runs 2, 3 and 4 (low-information windows recorded) | 0 | 0 |
| requests (all runs) | 610 | 1,610 |

GHCN failures are dominated by incomplete records: in run 1, 3,215 of the 5,524 screened members fail S1 (and S2-S4 fail with them
whenever the pre context has a gap).

## 3. Finding that changed the designs: copied records

In GHCN run 1 the Block-1 leak check stopped the world build (Z_complement and Q in world 5; Z_complement in world 8;
Z_complement and R in world 14). In each case an exposed member's true pre window contained its sibling's 16-day pre-target
window one day earlier. The three pairs were cooperative stations (USC...) paired with an automated station (USW or USR)
0.8-3.5 km away whose daily maximum they repeat one day later (a morning observation records the previous afternoon's
maximum): identical values at lag 1 on 32%, 61% and 92% of days. The same-day degenerate rule (>= 50% identical values)
cannot see a lagged copy.

Among the 512 run-1 pairs, every pair with an identical run of 16 or more days after the screening cutoff (4 pairs) already
had one of 26-77 days before it, and no pair whose longest run before the cutoff was under 5 days had one after it. The
designs' `degenerate_pair` rule therefore gained a clause that uses only data through the cutoff: a pair is degenerate when,
at some lag of -3..+3 days, its members have identical values (USGS: non-zero values) on 8 or more consecutive days. It
removes 23 of the 512 GHCN run-1 pairs (4.5%) and 2 of the 512 USGS run-1 pairs. Both designs record the change under
`changes_after_rehearsal`. With the clause, run 2 of both domains built 16 worlds with no leak-check hit.

## 3b. Second finding: time-shifted pairs (independent review)

The independent review (`protocol/TPAMI_DOMAIN_REVIEW_v01.md`) found that 103 of the 512 GHCN run-2 pairs paired a cooperative
station's morning reading with a neighbour: their first differences correlate about 0 on the same day but about 0.9 one day
apart, so all of them fell in the lowest similarity stratum while an exposed sibling, shifted by one day, almost reveals the
target. Both designs now drop a pair when, over the screening period, the one-day-apart correlation of first differences
exceeds the same-day correlation by more than 0.1 (`time_alignment_rule`); after the second review pass the same test is
also applied to the last 365 days of the screening period, and a pair shifted in either window is dropped (a cooperative
station whose observation time changed shortly before the cutoff passed the whole-period test). In GHCN the two groups separate cleanly; in USGS
(travel time between gauges) the spread is continuous and the margin keeps pairs that are only slightly better aligned one day
apart. With the rule, the upper bound of the lowest GHCN stratum rose to a first-difference correlation of 0.85 (the stratum spans
about 0.08-0.85): most temperature neighbours that observe on the same day are highly similar. The review also led to the same-station bridge, the 100 km rule for main
reserves, final and per-station fetch failures, and body validation in the client (see the review record).

## 4. Invariance test

`scripts/invariance_test_station_v01.py` re-ran acquisition and world construction offline on the rehearsal cache, once on
the original responses and once with every value (GHCN: and every QFLAG) dated after the shifted cutoff, and every field
that plays no role in S or A anywhere (USGS qualifier and approval status; GHCN MFLAG and SFLAG), replaced at random with
the positions of missing records kept. Screening decisions, passed pairs, world count, strata boundaries, worlds, main
reserves and bridge reserves were identical in both domains (runs 2, 3 and 4), and the unperturbed rerun equals the
stored rehearsal. A
negative control that removes one pre-cutoff record of the first selected pair changed the selection in both domains.
Reports: `data/domains_rehearsal_v01/usgs_2020_invariance_v01.json`, `.../ghcn_2020_invariance_v01.json`.

## 5. Units removed by rule A (rehearsal)

`scripts/report_a_removed_v01.py` compares the units of pairs that passed S1-S4, the degenerate and the copied rules and
failed only A with the 1,024 selected units (pre context: level mean and SD, lag-7 scale, share of zeros; completeness over
the screening period; pair similarity). Reports: `data/domains_rehearsal_v01/usgs_2020_a_removed_v01.json`,
`.../ghcn_2020_a_removed_v01.json`. Standardized mean differences are failing-A minus selected.

| | USGS | GHCN |
|---|---|---|
| pairs removed only by A / units failing A (run 4) | 12 / 15 | 101 / 112 |
| possibly reporting delay (all missing dates on or after the shifted threshold) | 3 | 5 |
| SMD level mean, lag-7 scale | -0.16, -0.04 | +0.04, +0.42 |
| SMD completeness, pair similarity | +0.08, -0.10 | -0.28, -0.24 |

In GHCN the units that fail A had less complete records and more variable series before the cutoff than the selected
units; the formal report will be read with this in mind. Reporting delay cannot occur in the rehearsal (the 2020 data were
fetched in 2026), so its counts there only exercise the code.

## 6. Feasibility trial on 2026 data (values through 2026-04-30 only)

Drawn with keys [7, 1] (200 candidate pairs) and [7, 2] (200 tier-1 reserve stations); only pass counts are kept and the
responses will not be reused (the formal acquisition uses a new cache). Reports: `data/domains_feasibility_v01/usgs_2026/
feasibility_report.json`, `data/domains_feasibility_v01/ghcn_2026/feasibility_report.json`.

| | USGS | GHCN |
|---|---|---|
| candidate stations / pairs | 8,267 / 2,578 (tier 1: 2,483) | 10,202 / 2,922 (tier 1: 2,754) |
| members passing S | 298 / 400 | 154 / 400 |
| pairs passing S, degenerate and copied rules (A not checked) | 124 / 200 (62%) | 44 / 200 (22%) |
| ... and the time-alignment rule, both windows (recomputed from the same cached responses) | 112 / 200 (56%) | 35 / 200 (17.5%) |
| reserves passing the main-reserve rules | 165 / 200 | 54 / 200 |
| expected passed pairs before A (with the time-alignment rule) | about 1,440 | about 510 |

Decision allowed by the designs: neither domain is expected to fall below W = 8, so neither stops; tier 2 stays in the
candidate order of both. GHCN is the tighter domain: if A removes as many pairs as in the rehearsal (about one in six), about 420 pairs
pass and W would be about 13; W follows the frozen rule either way (rehearsal run 4 needed 4,051 of its 4,140
candidates).

## 7. Still to do before freezing

1. Done: the freeze script and formal-mode checks (`scripts/station_freeze_v01.py`: snapshot pinning, design, code and numpy
   2.2.6 checks, GHCN 72-hour window from the download day), the second review pass and rehearsal run 4.
2. The freeze of the two designs on the computer that runs the formal acquisition (numpy 2.2.6), and the
   formal acquisition from the download day, 2026-11-20 (Perth). The rule-A report runs on the formal acquisition.
3. Wind domain (AEMO): pre-freeze counts done (`data/domains_feasibility_v01/wind_count_2025/`); design not yet written.
