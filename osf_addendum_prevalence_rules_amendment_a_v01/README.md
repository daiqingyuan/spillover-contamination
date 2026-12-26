# Addendum to registration osf.io/f8up7: amendment A to the implementation rules of the prevalence study (osf.io/9e4ng), the similarity of every evaluation series with siblings

Amendment A was decided on 2026-11-24 (Perth time) and recorded on 2026-11-23T18:54:36.933098+00:00 UTC, before any identification, classification or similarity computation on real data; the consensus coding of the second (series-level) coding round was completed afterwards. It amends the implementation rules of the prevalence study registered as the eleventh addendum (https://osf.io/9e4ng) and their frozen implementation. The design is registered at https://osf.io/suy6g (seventh addendum). Earlier addenda: https://osf.io/dyg8e, https://osf.io/hkcs6, https://osf.io/gfn5z, https://osf.io/twqfg, https://osf.io/2pk5x, https://osf.io/fgmcu, https://osf.io/suy6g, https://osf.io/bm6k2, https://osf.io/btqaw, https://osf.io/2eqj4, https://osf.io/9e4ng.

## What is amended

The design reports, for every evaluation series, the similarity to its most similar sibling (question 2 and statistics.similarity_distribution of the design). The frozen run script computed it only for daily series in category S. Amendment A computes it for every evaluation series with at least one sibling, whatever its category: daily series with the frozen sibling_similarity(), series of other intervals with the largest value of the frozen similarity_descriptive() over the siblings for which it can be computed; where no value can be computed, the record gives the reason. Categories, shares, the comparison with the labels, the projection and the sensitivity analyses are unchanged.

- Texts: `protocol/PREVALENCE_CLASSIFICATION_RULES_AMENDMENT_A_v01.md` (Chinese, the complete statement of the amendment), SHA-256 `160eb7592e6a993bd8d1df1b86e3ff8528b3494c95ea287a831339ecff89d02b`; `protocol/PREVALENCE_CLASSIFICATION_RULES_AMENDMENT_A_v01_en.md` (English), SHA-256 `177c9a8cb7eba1fd627deb898d7e87d94bbe0a0aef5612e70cfa2aa023e3f90f`.
- Amendment record: `protocol/prevalence_rules_amendment_a_record_v01.json`, SHA-256 `1c77664a29bcd1b2042e541e4434fe7deab4bfdcf4f1909b0d2337068ead5525`, written once by `scripts/amend_prevalence_rules_v01.py`. It gives the frozen and the amended SHA-256 of the amended scripts and tests, the SHA-256 of the frozen copies, of the rule texts and the scripts not amended, of the freeze record and of the registration record of the eleventh addendum, and records the amendment script, the registration-record script, their tests and the test log. `verify_amended()` in `scripts/amend_prevalence_rules_v01.py` checks these files; the run script runs only when it passes and the registration records of the rules and of this amendment exist.

## Amended files

| Path | Frozen SHA-256 | Amended SHA-256 |
|---|---|---|
| `scripts/prevalence_engine_v01.py` | `7a45c8bd3d2661d41667a0777709d46994d180b15fb5911b130c27817f82b0e8` | `dd1410d140e5b09036885943b14b2fa05a8ce0436088c02f81d1df4011330b72` |
| `scripts/prevalence_run_v01.py` | `80133d38ef69f88c784bb154e33178f9d928dda0232da4404e2440cba5c7d928` | `07f8d5d91f9d7d8da8abda4e58dd1d35d685a79359fd552ce548a3828a4037fa` |
| `scripts/test_prevalence_engine_v01.py` | `bfeab3d7b554f9bf0b376b02fc785136ad16be8d0dbc1d06c7999b65584f5ce8` | `6968f4104540e64446d041aa13425ba252a328031f492f2de32559e06d12b8d4` |
| `scripts/test_prevalence_run_v01.py` | `acf0e18c182204e03541162a92bbb44cd314d9ee3f56745420b004c8a78b222d` | `068fe2014796d4294f403aaf6250709f8bbae606ded96409cd054a8e96f4498d` |

The frozen versions are kept unchanged in `evidence/prevalence_v01/rules_v01/as_frozen/` and are part of this archive. They are byte-identical to the files of the same paths in the archive of the eleventh addendum (`osf_addendum_prevalence_rules_v01/Prevalence_rules_v01.zip`, SHA-256 `87b1917f3f036d354651427dcd8ca850d726301f049fe2b0a1b4bf9ee2c8ba29`).

## Files not changed

| Path | SHA-256 |
|---|---|
| `protocol/PREVALENCE_CLASSIFICATION_RULES_v01.md` | `192c155092a8dcb141241d81e0ce131abcde5b284d2c6a45238ea1b25e45c55d` |
| `protocol/PREVALENCE_CLASSIFICATION_RULES_v01_en.md` | `e6a35213e7f4dccfe315dd262b92b5d1556cb8bfd75e042342876898e912f4b0` |
| `scripts/prevalence_rules_v01.py` | `59097f45ea40c8c213436f1113a2026346836f75d727d89425be5cf41ff5cd53` |
| `scripts/prevalence_inputs_v01.py` | `230122c0cc30a63d4a68ccb3f7eeb953ac42120d0ab3bf0ceeeaaa9ebd36bb86` |

These files and the freeze record (`protocol/prevalence_rules_freeze_record_v01.json`, SHA-256 `3c74961ed699cfdb31d34c74e929707be366f0df20c45cca0f15c65c5ea30f54`) are in the archive of the eleventh addendum.

## Order and conditions

1. Register amendment A on OSF (twelfth addendum) and write its registration record protocol/prevalence_rules_amendment_a_registration_record_v01.json.
2. Run scripts/prevalence_run_v01.py on the round-2 consensus coding.

When the amendment was recorded, no output of the run existed.

## Decision

- 2026-11-24: the similarity of every evaluation series with siblings (design question 2 and statistics.similarity_distribution) is computed before any run on real data (amendment A), and amendment A is registered on OSF as the twelfth addendum, submitted by the author.

## Archive contents

`Prevalence_rules_amendment_a_v01.zip` (19 files):

| Path | SHA-256 |
|---|---|
| `evidence/prevalence_v01/rules_v01/TESTS_AMENDMENT_A_v01.log` | `75a80df23ef738225dd82ded3ab774d8cc2892bbe97beafe9c1e7dc4e57d5316` |
| `evidence/prevalence_v01/rules_v01/as_frozen/prevalence_engine_v01.py` | `7a45c8bd3d2661d41667a0777709d46994d180b15fb5911b130c27817f82b0e8` |
| `evidence/prevalence_v01/rules_v01/as_frozen/prevalence_run_v01.py` | `80133d38ef69f88c784bb154e33178f9d928dda0232da4404e2440cba5c7d928` |
| `evidence/prevalence_v01/rules_v01/as_frozen/test_prevalence_engine_v01.py` | `bfeab3d7b554f9bf0b376b02fc785136ad16be8d0dbc1d06c7999b65584f5ce8` |
| `evidence/prevalence_v01/rules_v01/as_frozen/test_prevalence_run_v01.py` | `acf0e18c182204e03541162a92bbb44cd314d9ee3f56745420b004c8a78b222d` |
| `osf_addendum_prevalence_rules_v01/MANIFEST.json` | `67d4c17bf406aafcba1274fb2a5ce7fed01a750f8f89da0e643dd686ab80d2c9` |
| `osf_addendum_prevalence_rules_v01/OSF_ADDENDUM_TEXT_en.md` | `654fc025f65433c02c71cca5c56ef78845da9f62818593c2a117d463e95718d6` |
| `protocol/PREVALENCE_CLASSIFICATION_RULES_AMENDMENT_A_v01.md` | `160eb7592e6a993bd8d1df1b86e3ff8528b3494c95ea287a831339ecff89d02b` |
| `protocol/PREVALENCE_CLASSIFICATION_RULES_AMENDMENT_A_v01_en.md` | `177c9a8cb7eba1fd627deb898d7e87d94bbe0a0aef5612e70cfa2aa023e3f90f` |
| `protocol/prevalence_rules_amendment_a_record_v01.json` | `1c77664a29bcd1b2042e541e4434fe7deab4bfdcf4f1909b0d2337068ead5525` |
| `protocol/prevalence_rules_registration_record_v01.json` | `381c8ae3b383fa01a5ac13facd310beb6e0dcfd24487b7f28bf1e90f5654b620` |
| `scripts/amend_prevalence_rules_v01.py` | `866de6fbad3d3f30948b7e6790bf69f68bc847232a6859a5fb84a144f8979644` |
| `scripts/prevalence_engine_v01.py` | `dd1410d140e5b09036885943b14b2fa05a8ce0436088c02f81d1df4011330b72` |
| `scripts/prevalence_run_v01.py` | `07f8d5d91f9d7d8da8abda4e58dd1d35d685a79359fd552ce548a3828a4037fa` |
| `scripts/record_prevalence_rules_registration_v01.py` | `b5c1cc96428d469fcc95c95c6be34d45cf91246b2666403ed911bbb567d39268` |
| `scripts/test_amend_prevalence_rules_v01.py` | `e5bb321a8c67c23cae5edc02dd250746ab03869a9943f721e50f0cebc32dd5fd` |
| `scripts/test_prevalence_engine_v01.py` | `6968f4104540e64446d041aa13425ba252a328031f492f2de32559e06d12b8d4` |
| `scripts/test_prevalence_run_v01.py` | `068fe2014796d4294f403aaf6250709f8bbae606ded96409cd054a8e96f4498d` |
| `scripts/test_record_prevalence_rules_registration_v01.py` | `7ca1ad1e583fd23c5340d5bb9d9ac82dcde983e142a1b6fa295b35a1253e98da` |

`protocol/prevalence_rules_registration_record_v01.json` is the registration record of the eleventh addendum; `osf_addendum_prevalence_rules_v01/MANIFEST.json` and `osf_addendum_prevalence_rules_v01/OSF_ADDENDUM_TEXT_en.md` are files of its package that the registration record pins and the tests read.

## How to check

- Hashes: `sha256sum` of every file against the table; the amendment record lists the same values.
- Amendment: extract the archive of the eleventh addendum and then this archive into one folder (the amended files replace the frozen ones) and run, from that folder, `python3 -c "import sys; sys.path.insert(0, 'scripts'); import amend_prevalence_rules_v01 as A; print(A.verify_amended())"`.
- Tests (fictitious data only; 177 passed in the test log): `python3 -m pytest -q scripts/test_prevalence_rules_v01.py scripts/test_prevalence_engine_v01.py scripts/test_prevalence_inputs_v01.py scripts/test_prevalence_run_v01.py scripts/test_freeze_prevalence_rules_v01.py scripts/test_record_prevalence_rules_registration_v01.py scripts/test_amend_prevalence_rules_v01.py scripts/test_prevalence_classify_v01.py`. Besides the files of the two archives they read `scripts/prevalence_classify_v01.py` (SHA-256 `e9e15df5a086fb1bd46dfc118494b6262020d3fad3a7d7b54969cd65b793df56`), `scripts/test_prevalence_classify_v01.py` (SHA-256 `f20762c8234b041b4483252d62e28ae0469e4a4ef07a6b6ff4817ef2ea787abf`), `scripts/make_prevalence_coding_material_round2_v01.py` (SHA-256 `615ce233c5581f418115900bcf82555013b2462ae3330c1291ba32e4d6590a96`), `scripts/check_prevalence_coding_round2_v01.py` (SHA-256 `2640b912e4a7aca86a9a4b58d1fc9ba3a8802f0c2c64070a8f2f568caad0debd`), which are in the archive of https://osf.io/suy6g (the first two) or pinned in section 8 of the rules (the other two), and the archive and README.md of the eleventh addendum at `osf_addendum_prevalence_rules_v01/`.
