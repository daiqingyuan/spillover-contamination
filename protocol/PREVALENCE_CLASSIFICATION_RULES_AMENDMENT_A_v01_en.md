# Amendment A to the implementation rules of the prevalence study: the similarity of every evaluation series with siblings

Status: amendment of the implementation rules registered as the eleventh addendum (https://osf.io/9e4ng), protocol/PREVALENCE_CLASSIFICATION_RULES_v01.md, and of their frozen implementation (freeze record protocol/prevalence_rules_freeze_record_v01.json). Decided on 2026-11-24, before any identification or classification on real data; amendment record protocol/prevalence_rules_amendment_a_record_v01.json.

## 1. What is amended

The registered design (https://osf.io/suy6g) reports, for every evaluation series, the similarity to its most similar sibling: daily series by the frozen daily measure in the strata r < 0.3, 0.3 <= r < 0.6 and r >= 0.6, other series by the descriptive similarity, reported apart (question 2 and statistics.similarity_distribution of the design). The frozen run script computed the similarity only for daily series in category S. Amendment A computes the rest, so that the implementation matches the registered design.

## 2. Rule as amended

For each model, every evaluation series with at least one sibling (a corpus series of the same source confirmed as a different series in the main analysis), whatever its category, receives a similarity record:

1. Daily evaluation series on their period grid: the frozen sibling_similarity(), the frozen daily measure at the origin of the earliest test window, as in sections 6 and 7, item 4.
2. Evaluation series of other intervals: the frozen similarity_descriptive() at the frequency of the evaluation series (seasonal positions as in the frozen function), the largest value over the siblings for which it can be computed. Siblings on a placeholder axis are not computed (section 2.4).
3. Not computed, with the reason recorded: an evaluation series on a placeholder axis; a daily series compared as read (section 2.3; the frozen daily measure needs one reading per day); no variable class.

Each record gives its kind (daily, descriptive or not computable), the largest value r, the number of siblings with a computable value, the number of siblings, and whether only some siblings could be computed; daily records also give the origin and the stratum, descriptive records the frequency.

## 3. Computation

1. Daily similarity: method unchanged; the siblings are selected with array operations.
2. Descriptive similarity: the frozen value is approximated for all siblings; every sibling within 1e-9 of the largest approximation, and every sibling where cancellation can occur, is recomputed with the frozen similarity_descriptive(), and the recomputed values are used, so that the reported largest value is the value of the frozen function. The approximation is a C routine (gcc -O2 -ffp-contract=off, IEEE arithmetic, compensated sums for the class means), or numpy when no compiler is available; in both cases the frozen recomputation decides.
3. Cancellation is assumed when a centred sum of squares is at most 1e-8 of the uncentred one, when the squared differences sum to at most 2e-9 of the squared values, or when a variance is 0.
4. The evaluation series of one evaluation entry share one grid, so that the values of each group of siblings are read once; when another model's siblings have the same content (data, scope and valid readings), the result is reused.

## 4. Not changed

Categories, shares, the comparison with the labels, the projection and the sensitivity analyses are unchanged. The projection and the label comparison still use the daily similarity only (section 1.4, item 1, and the projection of the design).

## 5. Files and checks

- Amended scripts: scripts/prevalence_engine_v01.py, scripts/prevalence_run_v01.py and their tests; the frozen versions are kept unchanged in evidence/prevalence_v01/rules_v01/as_frozen/. The rule texts and the other scripts are unchanged.
- Tests on fictitious data only, among them: the largest descriptive similarity equals the largest value of the frozen function called pair by pair (with both approximations, C and numpy); missing values, different intervals, placeholder axes, too short and constant series; daily records; a similarity record for every category. Test log evidence/prevalence_v01/rules_v01/TESTS_AMENDMENT_A_v01.log.
- The run script runs only when the registration record of amendment A exists, the rule texts and the scripts not amended are the frozen files, and the amended scripts are those of the amendment record.

## 6. Order

Amendment A was decided on 2026-11-24; the round-2 consensus coding was completed afterwards. Until this registration, no identification, classification or similarity computation has been made on real data.
