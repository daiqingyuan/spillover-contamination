# Addendum to registration osf.io/f8up7: amendment B to the implementation rules of the prevalence study (osf.io/y42m7), the 50% flag of comparisons by position and two computations with array operations

Amendment B was decided on 2026-11-24 (Perth time) and recorded on 2026-11-23T22:58:15.957434+00:00 UTC, during the first run of the series-level classification and before any aggregation of its records. It amends the implementation scripts of amendment A, registered as the twelfth addendum (https://osf.io/y42m7); the implementation rules are registered as the eleventh addendum (https://osf.io/9e4ng) and the design at https://osf.io/suy6g. Earlier addenda: https://osf.io/dyg8e, https://osf.io/hkcs6, https://osf.io/gfn5z, https://osf.io/twqfg, https://osf.io/2pk5x, https://osf.io/fgmcu, https://osf.io/suy6g, https://osf.io/bm6k2, https://osf.io/btqaw, https://osf.io/2eqj4, https://osf.io/9e4ng, https://osf.io/y42m7.

## What is amended

For a pair compared by position the 50% flag of the sensitivity analysis is 0, as section 2.4 of the rules and the frozen identity rule give it; the check of the first run (section 7, item 5) had found a difference from the frozen classification in the source BOM_WEATHER, and the run had stopped. members() and _find_diverging() of the run are computed with array operations; without comparisons by position the copies selected, the batches searched for the 50% flag, every flag set and every record are those of amendment A. The sources with pairs compared by position (M4_COMP, BOM_WEATHER, CIF2016, M3_COMP) are computed again with amendment B. The rule texts, the frozen classification functions and the rules of amendment A are unchanged.

- Texts: `protocol/PREVALENCE_CLASSIFICATION_RULES_AMENDMENT_B_v01.md` (Chinese, the complete statement of the amendment), SHA-256 `29459279e700de9d6e059de0deceee60b5824d9a9071dd56231ac4ccb71e2dc8`; `protocol/PREVALENCE_CLASSIFICATION_RULES_AMENDMENT_B_v01_en.md` (English), SHA-256 `9fa3903de6ad052d532f432e656870c847d2bdd4086ec8b6b742aca6b33e8155`.
- Amendment record: `protocol/prevalence_rules_amendment_b_record_v01.json`, SHA-256 `0d69436b3f3a17e870f128854176a179fb29ebf00bc4db022e4c93a3d11f4817`, written once by `scripts/amend_prevalence_rules_b_v01.py`. `verify_amended_b()` checks the frozen texts, the scripts not amended, the texts and tests of amendment A, the amended scripts, the texts of amendment B and the versions of amendment A; the run script runs only when it passes and the registration records of the rules, of amendment A and of amendment B exist.

## Amended files

| Path | SHA-256, amendment A | SHA-256, amendment B |
|---|---|---|
| `scripts/prevalence_engine_v01.py` | `dd1410d140e5b09036885943b14b2fa05a8ce0436088c02f81d1df4011330b72` | `2648b92a0763b7fcb50c080d50dea8310357438d8b1c7a194c8b0a908bbb444c` |
| `scripts/prevalence_run_v01.py` | `07f8d5d91f9d7d8da8abda4e58dd1d35d685a79359fd552ce548a3828a4037fa` | `7e4a67494df7c1eca12d202939511a907cdaec513a5fdbb2b9b5f13166dcf5c5` |
| `scripts/test_prevalence_engine_v01.py` | `6968f4104540e64446d041aa13425ba252a328031f492f2de32559e06d12b8d4` | `e0d7b49e18b8c75970bebac15aec4463260834998b2e0f34f0ebc5b0219b0f95` |

The versions of amendment A are kept unchanged in `evidence/prevalence_v01/rules_v01/as_amended_a/` and are part of this archive; they are byte-identical to the files of the same name in the archive of the twelfth addendum (`osf_addendum_prevalence_rules_amendment_a_v01/Prevalence_rules_amendment_a_v01.zip`, SHA-256 `50d28916a4f6a6548558d164171498cbf144e2d2d2a7fbe3adcb8dc498c61f36`).

## Checks

- Tests on fictitious data (`scripts/test_prevalence_amendment_b_v01.py`): without comparisons by position they call the versions of amendment A and compare members() on random inputs, _find_diverging() on sets of short and long series and classify_source() on fictitious worlds with incomplete and complete lists, trained copies and copies identical to evaluation series; with comparisons by position they reproduce the case that stopped the run (the check fails with amendment A and passes with amendment B) and compare the main and sensitivity results with the frozen classification given every copy. Test log `evidence/prevalence_v01/rules_v01/TESTS_AMENDMENT_B_v01.log`: 260 passed.
- Recomputation (`evidence/prevalence_v01/rules_v01/RECOMPUTE_AMENDMENT_B_v01.json`): records already computed in the first run, recomputed with amendment B and compared with those of amendment A; the recomputed records were not written to the run.

| Source | Records in the first run at the check | Recomputed | Equal |
|---|---|---|---|
| M3_COMP | 11,316 | 600 | 600 |
| CIF2016 | 288 | 288 | 288 |
| GEFCOM2012_LOAD | 44 | 44 | 44 |
| ROHLIK_SALES | 32,232 | 120 | 120 |
| CARPARTS_SALES | 21,392 | 120 | 120 |
| HERMES_FASHION | 40,000 | 120 | 120 |
| DATADOG_BOOM | 3,296 | 120 | 120 |
| HOSPITAL_PATIENTS | 9,204 | 120 | 120 |
| WALMART_SALES | 11,744 | 120 | 120 |
| NN5_ATM | 888 | 120 | 120 |
| TOURISM_COMP | 5,244 | 120 | 120 |
| M4_COMP | 55,176 | 500 | 500 |

## Order and conditions

1. Register amendment B on OSF (thirteenth addendum) and write its registration record protocol/prevalence_rules_amendment_b_registration_record_v01.json.
2. Install amendment B; move the records computed with amendment A for the sources with pairs compared by position (M4_COMP, BOM_WEATHER, CIF2016, M3_COMP) out of the run, compute these sources again from the start, and continue the first run with amendment B; the records of the other sources are kept.

## Decision

- 2026-11-24: for a pair compared by position the 50% flag is 0, as section 2.4 and the frozen identity() give it, and members() and _find_diverging() of the run are computed with array operations (amendment B); checked against amendment A and against the frozen classify() on fictitious data and on records of the first run; registered on OSF as the thirteenth addendum, submitted by the author, before amendment B is installed.

## Archive contents

`Prevalence_rules_amendment_b_v01.zip` (17 files):

| Path | SHA-256 |
|---|---|
| `evidence/prevalence_v01/rules_v01/RECOMPUTE_AMENDMENT_B_v01.json` | `eea790b0b8538f7f80810825616e984c99e6a229cda0eee9c46b0a99c3a98e3f` |
| `evidence/prevalence_v01/rules_v01/TESTS_AMENDMENT_B_v01.log` | `32f4b895f3a652408f56d253888a0a6c3a7450113fd342fd651872e02780f236` |
| `evidence/prevalence_v01/rules_v01/as_amended_a/prevalence_engine_v01.py` | `dd1410d140e5b09036885943b14b2fa05a8ce0436088c02f81d1df4011330b72` |
| `evidence/prevalence_v01/rules_v01/as_amended_a/prevalence_run_v01.py` | `07f8d5d91f9d7d8da8abda4e58dd1d35d685a79359fd552ce548a3828a4037fa` |
| `evidence/prevalence_v01/rules_v01/as_amended_a/test_prevalence_engine_v01.py` | `6968f4104540e64446d041aa13425ba252a328031f492f2de32559e06d12b8d4` |
| `protocol/PREVALENCE_CLASSIFICATION_RULES_AMENDMENT_B_v01.md` | `29459279e700de9d6e059de0deceee60b5824d9a9071dd56231ac4ccb71e2dc8` |
| `protocol/PREVALENCE_CLASSIFICATION_RULES_AMENDMENT_B_v01_en.md` | `9fa3903de6ad052d532f432e656870c847d2bdd4086ec8b6b742aca6b33e8155` |
| `protocol/prevalence_rules_amendment_a_registration_record_v01.json` | `2ae7efd897778031a5ed5ae0bffccb667c8e0f7151473bcac9df827fac18fdc1` |
| `protocol/prevalence_rules_amendment_b_record_v01.json` | `0d69436b3f3a17e870f128854176a179fb29ebf00bc4db022e4c93a3d11f4817` |
| `scripts/amend_prevalence_rules_b_v01.py` | `d536efaf03a2832178469e967027c9a5fa5ac04481059ea485f82464d1cb3582` |
| `scripts/prevalence_engine_v01.py` | `2648b92a0763b7fcb50c080d50dea8310357438d8b1c7a194c8b0a908bbb444c` |
| `scripts/prevalence_run_v01.py` | `7e4a67494df7c1eca12d202939511a907cdaec513a5fdbb2b9b5f13166dcf5c5` |
| `scripts/record_prevalence_rules_amendment_a_registration_v01.py` | `6b6c83cfbd912b71d0af1fd4db8abfe9b7bc9eef8520a418a6248e440a23cdcd` |
| `scripts/test_amend_prevalence_rules_b_v01.py` | `9f59808c142ee927b52cb215fd65c1bc500ebab6afc1be375a5954f5dc626b16` |
| `scripts/test_prevalence_amendment_b_v01.py` | `78054ba2332399ffabae8d2ce7ef2f1388aeafc1d843a379362b2b4ad9e04249` |
| `scripts/test_prevalence_engine_v01.py` | `e0d7b49e18b8c75970bebac15aec4463260834998b2e0f34f0ebc5b0219b0f95` |
| `scripts/test_record_prevalence_rules_amendment_a_registration_v01.py` | `770bb9136e11600c2966e95f53c9cb43ef00f7374d97e136eb4c79e36dcf86dc` |

## How to check

- Hashes: `sha256sum` of every file against the table; the amendment record lists the same values.
- Amendment: extract the archives of the eleventh, twelfth and thirteenth addenda, in this order, into one folder (later files replace earlier ones) and run, from that folder, `python3 -c "import sys; sys.path.insert(0, 'scripts'); import amend_prevalence_rules_b_v01 as B; print(B.verify_amended_b())"`.
