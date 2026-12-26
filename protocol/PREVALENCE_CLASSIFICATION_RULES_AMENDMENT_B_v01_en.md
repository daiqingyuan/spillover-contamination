# Amendment B to the implementation rules of the prevalence study: the 50% flag of comparisons by position as section 2.4 gives it, and two computations of the classification with array operations

Status: amendment of the implementation scripts of amendment A, registered as the twelfth addendum (https://osf.io/y42m7): scripts/prevalence_engine_v01.py and scripts/prevalence_run_v01.py (amendment record protocol/prevalence_rules_amendment_a_record_v01.json). Decided on 2026-11-24, during the first run of the classification; amendment record protocol/prevalence_rules_amendment_b_record_v01.json.

## 1. What is amended

1. The 50% flag of comparisons by position. The check of section 7, item 5, found in the first run that for one evaluation series of the source BOM_WEATHER (Moirai-2, A023 row 18536) the sensitivity analysis computed as in section 7 differed from the frozen classify() (sibling flag), and the run stopped, as designed. The implementation compared the values of pairs compared by position and flagged copies whose values disagree as diverging; under section 2.4 a copy compared by position gives its own data only when it passes the alignment check, and then agrees on at least 99% of the positions and cannot diverge, while a copy that fails the check establishes no timestamp and cannot diverge either: the frozen identity() never sets the flag for the copy as given to it. For an incomplete list the search of section 7, item 2, stops at the first diverging copy, so a copy compared by position stopped it and a diverging copy compared by timestamp was not found.
2. The speed of two computations. The source M4_COMP (the M4 data of GIFT-Eval and Chronos Benchmark II, about 147,000 evaluation series; 53,000 to 100,000 corpus copies for each of three models, without usable identifiers) could not be completed with the scripts of amendment A: members() (section 7, item 3), for an incomplete list, checks every copy of undetermined identity for a training record in a Python loop, and _find_diverging() (section 7, item 2) computes every batch of copies when the evaluation series or the copies hold fewer than 128 valid readings and no pair can diverge.

## 2. Computation as amended

1. E.pair_states(): for a pair compared by position the 50% flag is 0, without comparing values, as the frozen identity() decides for the copy as given to it under section 2.4; the identity states are computed as before.
2. members(): the copies with a training record are a boolean array per model (computed once per model in classify_source() and passed through classify_unit()); the selection is that of amendment A.
3. _find_diverging(): the batches, their order and every flag set are those of amendment A. When every flag of a batch can only be 0 (comparison mode none or by position, an evaluation series without valid readings, or fewer than 128 possible common readings, the bound cmax of E.scan()), the flags of the batch are set to 0 without calling E.pair_states().

## 3. Not changed

The rule texts, the frozen classification functions, the rules of amendment A, the content and format of the records and the other scripts are unchanged. Item 1 corrects the sensitivity analysis for pairs compared by position; items 2 and 3 change only how the records are computed.

## 4. Checks

1. Tests on fictitious data only (scripts/test_prevalence_amendment_b_v01.py). Without comparisons by position, members() on 40 random inputs, _find_diverging() on 6 sets of series and classify_source() on 8 give exactly the results of the versions of amendment A (kept unchanged in evidence/prevalence_v01/rules_v01/as_amended_a/ and called by the tests). With comparisons by position: the case that stopped the first run is reproduced, the check fails with amendment A and passes with amendment B; on 6 sets the main and sensitivity results equal the frozen classify() given every copy; pairs compared by position never get the 50% flag. Test log evidence/prevalence_v01/rules_v01/TESTS_AMENDMENT_B_v01.log.
2. A part of the records already computed in the first run was recomputed with the scripts of amendment B and compared record by record with those of amendment A: all equal, among them M4_COMP, M3_COMP and CIF2016, which have comparisons by position; the evaluation series that stopped the first run passes the check with amendment B (sources, numbers and results in evidence/prevalence_v01/rules_v01/RECOMPUTE_AMENDMENT_B_v01.json). The recomputed records serve the comparison only and are not written to the run.

## 5. Files and order

- Amended scripts: scripts/prevalence_engine_v01.py and scripts/prevalence_run_v01.py; amended test: scripts/test_prevalence_engine_v01.py (the test of comparisons by position compares with the copy as given to the frozen functions under section 2.4); new test scripts/test_prevalence_amendment_b_v01.py; scripts/test_record_prevalence_rules_amendment_a_registration_v01.py uses the versions of amendment A. The run script runs only when the registration records of the rules, of amendment A and of amendment B exist and the check of amendment B passes.
- Amendment B is installed in the project after its OSF registration is effective and its registration record is written. The records computed with amendment A for the sources with pairs compared by position (M4_COMP, BOM_WEATHER, CIF2016, M3_COMP) are moved out of the run and kept, and these sources are computed again from the start with amendment B; the records of the other sources computed with amendment A are kept, and sources not finished continue with amendment B. The number of records of each source at the change is written in the progress log.

## 6. Order

Amendment B was decided on 2026-11-24, after the first run had started; the records computed with amendment A have not been aggregated (no category count and no share), and the list of identity conflicts has not been produced.
