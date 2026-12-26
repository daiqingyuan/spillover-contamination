# Preregistration of three additional data domains: USGS streamflow, GHCN-Daily maximum temperature, AEMO wind

This archive holds the designs, code and records of three data domains of a study on how exposure of evaluation data during
continued pretraining changes the forecasting error of time-series foundation models (the exposure effect tau, the spillover
sigma to similar unexposed series, and related quantities). The designs were frozen before the formal data of these domains
were acquired. A fourth domain (Wikipedia page views) was run earlier under its own frozen design and is not part of this
registration.

## Timeline (UTC)

- 2026-11-07T11:38:43.788901+00:00: GHCN-Daily design frozen: protocol/ghcn_design_v01.json, SHA-256 6930ea556b74789b8dc83c0b205c5047378edd2dbfb66cfecf250461814095a4; record protocol/ghcn_freeze_record_v01.json.
- 2026-11-07T11:42:16.559371+00:00: USGS design frozen: protocol/usgs_design_v01.json, SHA-256 2850c294af3a2b7521cf864cd8eab7f8365bed678ea2c248653517e46f280884; record protocol/usgs_freeze_record_v01.json.
- 2026-11-08T22:38:10.023371+00:00: AEMO wind design frozen: protocol/wind_design_v01.json, SHA-256 892f49e3b57a8bcb0f7c418e3a68808072ac4cc5e83f9af7e1a39b39c5fef1d2; record protocol/wind_freeze_record_v01.json.
- Formal acquisition: USGS and GHCN from 2026-11-20 (Australia/Perth); wind once AEMO publishes its 2026-10 monthly archive (start gate in the design).
- The station-domain run design and analysis plan are drafts at the time of this registration (protocol/tpami_domain_runs_design_v01.json,
  protocol/tpami_domain_analysis_plan_v01.json, analysis code scripts/analyze_tpami_domain_v01.py). They were reviewed independently in two
  rounds (evidence/tpami_domain_v01/independent_review_v01/) and are frozen by scripts/freeze_tpami_domain_runs_v01.py after the formal
  worlds exist and before any model prediction. The wind run design and analysis plan are written and frozen in the same way before any
  wind prediction (statement in protocol/wind_freeze_record_v01.json); the wind domain is a non-blind supplementary domain.

## Contents

- protocol/: designs, freeze records, the design rationale (TPAMI_DOMAIN_DESIGN_DRAFT_v03.md, in Chinese), rehearsal reports, independent
  reviews, the frozen base analysis plan (tpami_analysis_plan_v01.json) and the station-domain drafts.
- scripts/: acquisition, world construction, freeze, invariance tests, run, bundle, verification and analysis code, with their tests.
- evidence/: test logs pinned by the freeze records; the review records of the station-domain analysis code.
- data/: the wind feasibility count and the JSON records of the wind recount and rehearsal pinned by the wind freeze record.
- MANIFEST.json: SHA-256 of every file under files/.
- NOT_INCLUDED.json: files pinned by the freeze records but not included here (raw response snapshots and derived daily arrays), with their SHA-256.

## Verification

Each freeze record lists the SHA-256 of the design, code, records and snapshot it froze; the files here can be checked against
MANIFEST.json and against those records.
