# Text for the OSF form (copy and paste)

## Registration title
Addendum to registration osf.io/f8up7: amendment B to the implementation rules of the prevalence study (osf.io/y42m7), the 50% flag of comparisons by position and two computations with array operations

## Registration description
Thirteenth addendum to registration https://osf.io/f8up7 (earlier addenda: https://osf.io/dyg8e, https://osf.io/hkcs6, https://osf.io/gfn5z, https://osf.io/twqfg, https://osf.io/2pk5x, https://osf.io/fgmcu, https://osf.io/suy6g, https://osf.io/bm6k2, https://osf.io/btqaw, https://osf.io/2eqj4, https://osf.io/9e4ng, https://osf.io/y42m7). Registered during the first run of the series-level classification and before any aggregation of its records, it amends the implementation scripts of amendment A (https://osf.io/y42m7): for pairs compared by position the 50% flag of the sensitivity analysis is set as section 2.4 of the rules gives it (the check of the run had found a difference from the frozen classification in one source), and two computations use array operations so that the run can be completed. The sources with comparisons by position are computed again. The rules and the frozen classification functions are unchanged. See README.md in the folder addendum_prevalence_rules_amendment_b_v01.

## Open-Ended Registration: Summary
Amendment B was decided on 2026-11-24 (Perth time), during the first run of the series-level classification and before any aggregation of its records. It amends the implementation scripts of amendment A, registered as the twelfth addendum (https://osf.io/y42m7).

What is amended. First, the 50% flag of pairs compared by position. The check of the run (section 7, item 5) found that for one evaluation series of the source BOM_WEATHER the sensitivity analysis differed from the frozen classification (sibling flag), and the run stopped, as designed. The implementation flagged copies compared by position as diverging when their values disagree, while under section 2.4 such a copy gives its own data only when aligned, and then agrees on at least 99% of the positions: the frozen identity rule never flags it. For an incomplete list the search for a diverging copy stops at the first one found, so a copy compared by position stopped it before a diverging copy compared by timestamp was found. Second, the speed of two computations: the source M4_COMP (about 147,000 evaluation series, 53,000 to 100,000 corpus copies without usable identifiers for each of three models) could not be completed, because members() checked every copy of undetermined identity for a training record in a Python loop and _find_diverging() computed every batch of copies when no pair could reach 128 common readings.

Computation as amended. For a pair compared by position the 50% flag is 0, as the frozen identity rule decides for the copy as given to it; identity states are computed as before. members() selects the same copies from a boolean array of the trained copies, computed once per model. _find_diverging() keeps the batches, their order and every flag; a batch in which every flag can only be 0 gets the flag 0 directly.

Not changed. The rule texts, the frozen classification functions, the rules of amendment A, the content and format of the records and the other scripts are unchanged.

Checks. Tests on fictitious data (260 passed): without comparisons by position, members(), _find_diverging() and classify_source() give the results of the versions of amendment A, kept unchanged in the archive; with comparisons by position, the case that stopped the run is reproduced (the check fails with amendment A and passes with amendment B) and the results equal the frozen classification given every copy. 2,392 records already computed in the first run, from 12 sources, were recomputed with amendment B and compared record by record with those of amendment A: all equal; the evaluation series that stopped the run passes the check with amendment B; the recomputed records were not written to the run.

Order. Amendment B is installed after this registration is effective and its registration record is written. The records computed with amendment A for the four sources with pairs compared by position (M4_COMP, BOM_WEATHER, CIF2016, M3_COMP) are moved out of the run and kept, and these sources are computed again with amendment B; the records of the other sources are kept.

The archive addendum_prevalence_rules_amendment_b_v01/Prevalence_rules_amendment_b_v01.zip (SHA-256 8f261e51a0e4764b94945a2878732a6e69f32fe6b5446092a202a81badf06225) contains the Chinese and English texts of the amendment (the Chinese text is the complete statement), the amendment record (SHA-256 0d69436b3f3a17e870f128854176a179fb29ebf00bc4db022e4c93a3d11f4817), the two amended scripts, their versions of amendment A, the amended engine test and its version of amendment A, the new test, the changed test of the registration record of amendment A, the amendment script and its test, the recomputation record, the test log, and the registration record of amendment A with the script that wrote it.

## Metadata
- Subjects: Physical Sciences and Mathematics > Computer Sciences > Artificial Intelligence and Robotics; Physical Sciences and Mathematics > Statistics and Probability
- License: CC-By Attribution 4.0 International
- Tags: time series foundation models; pretraining exposure; data contamination; benchmark overlap; preregistration
- Registration type: Open-Ended Registration; embargo until 2028-11-30, as the earlier addenda
