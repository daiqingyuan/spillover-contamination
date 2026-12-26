# Text for the OSF form (copy and paste)

## Registration title
Addendum to registration osf.io/f8up7: amendment A to the implementation rules of the prevalence study (osf.io/9e4ng), the similarity of every evaluation series with siblings

## Registration description
Twelfth addendum to registration https://osf.io/f8up7 (earlier addenda: https://osf.io/dyg8e, https://osf.io/hkcs6, https://osf.io/gfn5z, https://osf.io/twqfg, https://osf.io/2pk5x, https://osf.io/fgmcu, https://osf.io/suy6g, https://osf.io/bm6k2, https://osf.io/btqaw, https://osf.io/2eqj4, https://osf.io/9e4ng). Registered before the series-level classification is run on real data, it amends the implementation rules of the prevalence study registered at https://osf.io/9e4ng so that every evaluation series with siblings, whatever its category and interval, receives a record of its similarity to the most similar sibling, as the design registered at https://osf.io/suy6g reports it; the frozen run script computed this similarity only for daily series in category S. Categories, shares, the comparison with the labels and the projection are unchanged. See README.md in the folder addendum_prevalence_rules_amendment_a_v01.

## Open-Ended Registration: Summary
Amendment A was decided on 2026-11-24 (Perth time), before any identification, classification or similarity computation on real data; the consensus coding of the second (series-level) coding round was completed afterwards. It amends the implementation rules registered as the eleventh addendum (https://osf.io/9e4ng) and their frozen implementation.

What is amended. The prevalence design (https://osf.io/suy6g) reports, for every evaluation series, the similarity to its most similar sibling: daily series by the frozen daily measure in three strata (r below 0.3; at least 0.3 and below 0.6; at least 0.6), other series by the descriptive similarity, reported apart (question 2 and statistics.similarity_distribution of the design). The frozen run script computed the similarity only for daily series in category S. Amendment A computes the rest, so that the implementation matches the registered design.

Rule as amended. For each model, every evaluation series with at least one sibling (a corpus series of the same source confirmed as a different series in the main analysis), whatever its category, receives a similarity record. Daily evaluation series on their period grid: the frozen sibling_similarity(), the frozen daily measure at the origin of the earliest test window. Evaluation series of other intervals: the frozen similarity_descriptive() at the frequency of the evaluation series, the largest value over the siblings for which it can be computed; siblings on a placeholder axis are not computed. Not computed, with the reason recorded: an evaluation series on a placeholder axis, a daily series compared as read, or no variable class. Each record gives its kind (daily, descriptive or not computable), the largest value, the number of siblings with a computable value, the number of siblings and whether only some siblings could be computed; daily records also give the origin and the stratum, descriptive records the frequency.

Computation. The descriptive similarity is approximated for all siblings (a C routine, or numpy when no compiler is available); every sibling within 1e-9 of the largest approximation, and every sibling where cancellation can occur, is recomputed with the frozen similarity_descriptive(), and the recomputed values are used, so that the reported largest value is the value of the frozen function. The evaluation series of one evaluation entry share one grid, and results are reused when the siblings of another model have the same content.

Not changed. Categories, shares, the comparison with the labels, the projection and the sensitivity analyses are unchanged; the projection and the label comparison still use the daily similarity only.

The archive addendum_prevalence_rules_amendment_a_v01/Prevalence_rules_amendment_a_v01.zip (SHA-256 50d28916a4f6a6548558d164171498cbf144e2d2d2a7fbe3adcb8dc498c61f36) contains the Chinese and English texts of the amendment (the Chinese text is the complete statement), the amendment record (SHA-256 1c77664a29bcd1b2042e541e4434fe7deab4bfdcf4f1909b0d2337068ead5525), the two amended scripts and their tests, the frozen versions of these four files, the amendment script, the registration-record script, their tests, the test log, and the registration record of the eleventh addendum with two files of its package that the tests read.

## Metadata
- Subjects: Physical Sciences and Mathematics > Computer Sciences > Artificial Intelligence and Robotics; Physical Sciences and Mathematics > Statistics and Probability
- License: CC-By Attribution 4.0 International
- Tags: time series foundation models; pretraining exposure; data contamination; benchmark overlap; preregistration
- Registration type: Open-Ended Registration; embargo until 2028-11-30, as the earlier addenda
