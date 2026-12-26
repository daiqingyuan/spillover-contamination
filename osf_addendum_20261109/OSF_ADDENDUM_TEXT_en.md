# Text for the OSF form (copy and paste)

## Registration title
Addendum to osf.io/f8up7: replication reading rules for the three additional data domains (USGS streamflow, GHCN-Daily, AEMO wind)

## Registration description
Addendum to registration https://osf.io/f8up7. Reading rules that state when the Wikipedia findings of a study on pretraining exposure in time-series foundation models count as replicated in three additional data domains. The rules were added to the draft analysis plan on 2026-11-09, after that registration was submitted and before any formal data of these domains were acquired. See README.md in the folder addendum_20261109.

## Open-Ended Registration: Summary
This addendum to registration https://osf.io/f8up7 archives reading rules that were added on 2026-11-09 (UTC) to the draft analysis plan of the station domains (protocol/tpami_domain_analysis_plan_v01.json, key replication_criteria), after that registration was submitted and before any formal data of the three domains (USGS daily streamflow, GHCN-Daily maximum temperature, AEMO wind generation) were acquired. The rules state when the Wikipedia findings count as replicated in a new domain. For each model family, spillover to the nearest neighbour beyond the far effect is called replicated when the pooled (sigma_sib - sigma_far)/tau at policy Q (saturation 1/4) is positive and its world-bootstrap 95% interval lies above 0, and each domain is reported as replicated in k of four families, with the same tables where the rule fails; the audit bias is called replicated for a family when the half-saturation group-comparison recovery fraction has an interval below 1. The rules change no estimand, pooling, metric or interval of the plan, and the wind analysis plan takes them over for its supplementary, non-blind report. The archive addendum_20261109/TPAMI_domains_addendum_20261109.zip (SHA-256 8f608700cf96e13862fec2a961bbf7e4004474d05d30d38bc8f75bad1ebc5b4a) contains the rules, the current draft plan (SHA-256 35ab9d55c36a74a5b764bfbeafccbb2defea799c50cbb408444c159815484246) and a key-level comparison with the draft in the registered archive (SHA-256 3674b996926a77aaf6171b7e4d0c7268f3da5770a9b5cf11bba71d293472e899), which shows that the added block is the only change.

## Metadata
- Subjects: Physical Sciences and Mathematics > Computer Sciences > Artificial Intelligence and Robotics; Physical Sciences and Mathematics > Statistics and Probability
- License: CC-By Attribution 4.0 International
- Tags: time-series foundation models; pretraining exposure; data contamination; preregistration; replication
