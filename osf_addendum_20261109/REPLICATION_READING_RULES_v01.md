# Replication reading rules (verbatim)

Each entry below is printed unchanged from files/replication_criteria_v01.json, a verbatim copy of the block
`replication_criteria` of protocol/tpami_domain_analysis_plan_v01.json (SHA-256 35ab9d55c36a74a5b764bfbeafccbb2defea799c50cbb408444c159815484246). The JSON is authoritative.

## added

2026-11-09, before any formal domain data exist (formal acquisition from 2026-11-20): pre-specified reading rules; they change no estimand, pooling, metric or interval of this plan

## unit

one family in one domain: overall scope, scaled MAE, batch set all, world-bootstrap interval as the primary interval, with the world x cluster interval of spatial_bootstrap reported beside it

## near_spillover

the Wikipedia finding (near-neighbour spillover beyond the far effect) is called replicated for a family in a domain when the pooled (sigma_sib - sigma_far)/tau at Q is positive and its world-bootstrap 95% interval lies above 0; L, S and T are reported under the same rule as supporting items; the domain statement counts the families that meet the rule (k of 4) and reads 'replicated in all four families' (k = 4), 'replicated in k of four families' (k = 1..3) or 'not replicated' (k = 0)

## cluster_check

when the world interval lies above 0 but the world x cluster interval includes 0, the statement adds 'under world resampling only'

## far_spillover

lambda_far is called consistent with Wikipedia when its world-bootstrap interval includes 0; an interval that excludes 0 is reported with its sign

## audit_bias

the audit-bias finding is called replicated for a family when the recovery fraction Ghat/tau of the half-saturation pool (Z, Z_complement and R) has a world-bootstrap interval below 1; the before/after and difference-in-differences recovery fractions are reported descriptively (direction and range), because their background terms are specific to a domain

## no_new_tests

these readings use the descriptive intervals of this plan; no p-values and no multiplicity adjustment are introduced

## explaining_strength

differences in spillover strength between domains are described, not tested, through (i) lambda_sib by similarity stratum (similarity_bins), (ii) by pair distance (distance_covariate), (iii) the distribution of pair similarity in each domain beside that of the Wikipedia pairs, and (iv) the tau ratio of cross_domain; candidate explanations written before the data: a different kind of sibling (geographic neighbours instead of two language versions of one article), smoother series (temperature) or different flow regimes (streamflow), and family-specific sensitivity

## non_replication

a domain or family where the rule fails is reported as not replicated, with the same tables; the estimands, scope and metric are not changed after the data are seen

## wind

the wind analysis plan, written and frozen before any wind prediction, takes over these rules for its supplementary, non-blind report
