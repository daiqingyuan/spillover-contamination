# Addendum to OSF registration osf.io/f8up7: replication reading rules for three additional data domains

This addendum archives reading rules for the results of three data domains (USGS daily streamflow, GHCN-Daily maximum
temperature, AEMO wind generation) of a study on how exposure of evaluation data during continued pretraining changes the
forecasting error of time-series foundation models. The rules state when the findings of the earlier Wikipedia domain count
as replicated in a new domain. They change no estimand, pooling, metric or interval of the analysis plan.

## What was added, and when

- On 2026-11-09 (UTC), after registration osf.io/f8up7 was submitted, a block `replication_criteria` was added to the draft
  analysis plan of the two station domains, protocol/tpami_domain_analysis_plan_v01.json. The plan's SHA-256 changed from
  3674b996926a77aaf6171b7e4d0c7268f3da5770a9b5cf11bba71d293472e899 (the draft in the registered archive) to
  35ab9d55c36a74a5b764bfbeafccbb2defea799c50cbb408444c159815484246 (the draft included here).
- A key-level comparison of the two drafts finds one change, the added key /replication_criteria
  (files/PLAN_CHANGE_vs_registration_v01.json). The other 69 files of the registered archive
  TPAMI_domains_preregistration_20261109.zip (SHA-256 e1ac6e077a6977a16b1e225802887ce1530ca44674d74636884c116fb5aab931)
  were unchanged when this addendum was built (checked against that archive's MANIFEST.json).
- No formal data of the three domains had been acquired when the block was added or when this addendum was built. Formal
  acquisition of the station domains starts on 2026-11-20 (Australia/Perth). Formal acquisition of the wind domain waits for
  AEMO's 2026-10 monthly archive (start gate in the frozen wind design) and, in addition, for this addendum to take effect.

## The rules in brief

- Unit: one model family in one domain (overall scope, scaled MAE, all worlds), with the world-bootstrap 95% interval as the
  primary interval and the world x cluster interval reported beside it.
- Near spillover: the Wikipedia finding (spillover to the nearest neighbour beyond the far effect) is called replicated for a
  family when the pooled (sigma_sib - sigma_far)/tau at policy Q (saturation 1/4) is positive and its world-bootstrap
  interval lies above 0. The domain statement counts the families that meet the rule: "replicated in all four families",
  "replicated in k of four families" or "not replicated". When the world interval lies above 0 but the world x cluster
  interval includes 0, the statement adds "under world resampling only".
- Far spillover: lambda_far is called consistent with Wikipedia when its interval includes 0.
- Audit bias: called replicated for a family when the group-comparison recovery fraction Ghat/tau of the half-saturation pool
  has a world-bootstrap interval below 1; before/after and difference-in-differences recoveries are described only.
- No p-values and no multiplicity adjustment. A domain or family that fails a rule is reported with the same tables; the
  estimands, scope and metric are not changed after the data are seen.
- The wind analysis plan, written and frozen before any wind prediction, takes over these rules for its supplementary,
  non-blind report.

The authoritative text is files/replication_criteria_v01.json, a verbatim copy of the block; REPLICATION_READING_RULES_v01.md
prints each entry of it unchanged.

## Status of the plan

The analysis plan is still a draft. It is frozen together with the run design by scripts/freeze_tpami_domain_runs_v01.py (in
the registered archive) after the formal worlds exist and before any model prediction. The freeze record pins the SHA-256 of
the plan it freezes, so the frozen plan can be compared with the copy here.

## Contents

- REPLICATION_READING_RULES_v01.md: the rules, each entry printed verbatim from the JSON block.
- files/replication_criteria_v01.json: the block, with its source file, the source SHA-256 and its JSON pointer.
- files/protocol/tpami_domain_analysis_plan_v01.json: the current draft analysis plan (SHA-256 35ab9d55...).
- files/PLAN_CHANGE_vs_registration_v01.json: the key-level comparison with the registered draft and the check of the other
  registered files.
- MANIFEST.json: SHA-256 of every other file in this archive.
