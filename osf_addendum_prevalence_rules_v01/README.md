# Addendum to registration osf.io/f8up7: implementation rules for the series-level classification of the prevalence study (osf.io/suy6g) and a comparison with documented leakage labels

Frozen on 2026-11-23T17:15:54.343113+00:00 UTC, before the OSF registration of this addendum, before the returned round-2 table of the second coder was opened and before any identification or classification on real data. Earlier addenda: https://osf.io/dyg8e, https://osf.io/hkcs6, https://osf.io/gfn5z, https://osf.io/twqfg, https://osf.io/2pk5x, https://osf.io/fgmcu, https://osf.io/suy6g, https://osf.io/bm6k2, https://osf.io/btqaw, https://osf.io/2eqj4. The design this addendum implements is registered at https://osf.io/suy6g (seventh addendum); its frozen classification script is used unchanged.

## What is fixed here

- Rules, Chinese text: `protocol/PREVALENCE_CLASSIFICATION_RULES_v01.md`, SHA-256 `192c155092a8dcb141241d81e0ce131abcde5b284d2c6a45238ea1b25e45c55d`: sections 1 (comparison with documented leakage labels) to 11. OSF text in English: `protocol/PREVALENCE_CLASSIFICATION_RULES_v01_en.md`, SHA-256 `e6a35213e7f4dccfe315dd262b92b5d1556cb8bfd75e042342876898e912f4b0`; the Chinese text is the complete statement of the rules.
- Implementation: `scripts/prevalence_rules_v01.py` (SHA-256 `59097f45ea40c8c213436f1113a2026346836f75d727d89425be5cf41ff5cd53`), `scripts/prevalence_engine_v01.py` (SHA-256 `7a45c8bd3d2661d41667a0777709d46994d180b15fb5911b130c27817f82b0e8`), `scripts/prevalence_inputs_v01.py` (SHA-256 `230122c0cc30a63d4a68ccb3f7eeb953ac42120d0ab3bf0ceeeaaa9ebd36bb86`), `scripts/prevalence_run_v01.py` (SHA-256 `80133d38ef69f88c784bb154e33178f9d928dda0232da4404e2440cba5c7d928`). They read the coding and the data, compute the frozen identity rule through the exact reduction of section 7 and pass each evaluation series to the frozen classify().
- Freeze record: `protocol/prevalence_rules_freeze_record_v01.json`, SHA-256 `3c74961ed699cfdb31d34c74e929707be366f0df20c45cca0f15c65c5ea30f54`. It pins the two texts and the four scripts (checked by `verify_frozen()` in `scripts/freeze_prevalence_rules_v01.py`), records the SHA-256 of the tests, the freeze script and the test log, the reviewed drafts v03 and the fixed inputs of section 8. The frozen texts differ from the reviewed drafts in the title, the status paragraph, section 11 and the version notes (Chinese) and in the first line (English); the freeze script writes them from the drafts and its tests check that nothing else changes.

## Fixed inputs (section 8 of the text)

| Path | SHA-256 |
|---|---|
| `protocol/prevalence_design_v01.json` | `e15e051539c3c766d2f0b7c0f4ef06812bb9906d97a22bfdfb65e5931af30d39` |
| `evidence/prevalence_v01/coding_v01/consensus_round1_v01/编码表_共识_round1_v01.xlsx` | `92d08fe21761b16cc2f0236b5a6ff5b032306737f751502fc0b7e89c11822067` |
| `evidence/prevalence_v01/coding_v01/material_v2.1/第二轮补充说明_v2.1.md` | `2cfe2fef7625e2c02129c4e24e79de6d70dbfc80cc754bfb6343cb5ee927e172` |
| `evidence/prevalence_v01/coding_v01/MANIFEST_v2.1.json` | `1e1e02701957cb18f9deaa78ef8582d839a18eceb759dbe3c55bb000abe15d7a` |
| `evidence/prevalence_v01/coding_v01/material_v2.0/BUILD_v2.0.json` | `801ef6bad79b0e0261d51dd96cea5c73834f3b841e9d708df95bd8c4987c8a31` |
| `data/prevalence_v01/MANIFEST.jsonl` | `7a4f1185efd19d97b86f937a6a147fce9e20de588d25f2824f6b35c779f29d39` |
| `scripts/make_prevalence_coding_material_round2_v01.py` | `615ce233c5581f418115900bcf82555013b2462ae3330c1291ba32e4d6590a96` |
| `scripts/check_prevalence_coding_round2_v01.py` | `2640b912e4a7aca86a9a4b58d1fc9ba3a8802f0c2c64070a8f2f568caad0debd` |
| `evidence/prevalence_v01/coding_v01/material_v1.0/文档/D01/2510.15821v1.pdf` | `73a0da2cbfafa5eda8e28041249ff889273a386acaffd35be13a688af1364edd` |
| `evidence/prevalence_v01/coding_v01/material_v1.0/文档/D06/2511.11698v3.pdf` | `7e89950e330943da0e424df4aff318ad748efa397f9420ccc284f9ba60896a37` |
| `evidence/prevalence_v01/coding_v01/material_v1.0/文档/D08/2505.23719v2.pdf` | `0497772375f595d72f2405862cbdbb3295e7d91c6baa29f3b5ba93e48d1fb121` |
| `evidence/prevalence_v01/coding_v01/material_v1.0/文档/D10/README.md` | `701b67901a76c90b7c5abac0fa0ae98e9e25477ffe51fb19585926919b4fcc40` |
| `evidence/prevalence_v01/coding_v01/material_v1.0/文档/D18/2509.26468v5.pdf` | `9f40157fdf00b9fe5b6e661355bece435c1df4eb8e77a2a8faaa8dba4c24edc1` |
| `evidence/prevalence_v01/coding_v01/material_v1.0/文档/D20/data.py` | `5a3ddfd9701418a43a8a8a15090b6e654645888cdd36912e65fd4a48608da35c` |
| `evidence/prevalence_v01/coding_v01/material_v1.0/文档/D20/dataset_configurations.csv` | `f76c589a64440e7c9f4ea2a9083aaa409dc61a38a3e2eef37795d26a2f011f70` |
| `evidence/prevalence_v01/coding_v01/material_v1.0/文档/D21/tasks.yaml` | `c7160f61a5e1ded66a3954ef1c514d55d13be18534b34fca817356312a6520a9` |
| `evidence/prevalence_v01/coding_v01/material_v1.0/文档/D22/tasks.yaml` | `05f9cbfd53bf45391a552d90d9669e36cdb5be5987eb0a5638ebebf087c77c1e` |
| `evidence/prevalence_v01/coding_v01/material_v1.0/文档/D25/gift-eval__results_Chronos-2_config.json` | `bf90ac2f30991d57820cff85fb6c15bb950423267cb1b3dc13163c7aa32909ae` |
| `evidence/prevalence_v01/coding_v01/material_v1.0/文档/D25/gift-eval__results_Moirai2_config.json` | `522f6a5056b08647553c00cf164a90e3543c8e8b469cb20e0edef65971f019d3` |
| `evidence/prevalence_v01/coding_v01/material_v1.0/文档/D25/gift-eval__results_TimesFM-2.5_config.json` | `ae7b58fe917bf934093fee836fb2487eb6a5f16dede092daeb2b46e24b28c13e` |
| `evidence/prevalence_v01/coding_v01/material_v1.0/文档/D25/gift-eval__results_TiRex_config.json` | `df94fb48dbb20070e4cc8420422840217a8450f3282313a6a79796c3f4dcfacd` |
| `data/prevalence_v01/raw/github/autogluon__fev/844509e5211292620fbd9d5f24695f1d27da767a/src/fev/task.py` | `557dade9d358731ebda4dfa4c4af058703d3a664b8a3c6bb0b7c54d1b041dc05` |
| `data/prevalence_v01/raw/github/autogluon__fev/_api/tree_844509e5211292620fbd9d5f24695f1d27da767a.json` | `01cb3501641e14a747bb0f5dfb1dc9169fd8bc5dec4819514df69695939f0840` |

The four fev-bench result files are pinned by their git blob SHA in section 8 and had not been retrieved at the freeze.

## Order and conditions

1. Register the frozen texts with this record on OSF (submitted by the author) and write the registration record protocol/prevalence_rules_registration_record_v01.json.
2. Open the returned table of the second coder, compare the two round-2 codings, resolve every disagreement and write the round-2 consensus.
3. Retrieve the fev result files and use them only when their git blob SHA equals section 8.
4. Run scripts/prevalence_run_v01.py on the consensus (it refuses without the registration record or with changed frozen files); list the identity conflicts for both coders; recompute the results independently.

At the freeze none of `protocol/prevalence_rules_registration_record_v01.json`, `evidence/prevalence_v01/coding_v01/second_coder_v2.1_returned`, `evidence/prevalence_v01/coding_v01/comparison_round2_v01`, `evidence/prevalence_v01/coding_v01/consensus_round2_v01`, `evidence/prevalence_v01/classification_v01`, `data/prevalence_v01/raw/github/autogluon__fev/844509e5211292620fbd9d5f24695f1d27da767a/benchmarks/fev_bench/results` existed. An input check on the first coder's round-2 coding had read the data and counted series only (section 10 of the text).

## Decisions

- 2026-11-23: draft v01 approved; item 4 of section 1.4 (the projection restricted to the daily series each label applies to) is kept.
- 2026-11-24: draft v03 approved; the rules (Chinese and English texts) are frozen with the implementation and its tests.

## Archive contents

`Prevalence_rules_v01.zip` (17 files):

| Path | SHA-256 |
|---|---|
| `evidence/prevalence_v01/rules_v01/AFTER_FREEZE_TESTS_v01.log` | `c080331976f1abafe29bc5cceffa7c69d27756a9bbfaa69900020806a18dc86e` |
| `evidence/prevalence_v01/rules_v01/TESTS_FREEZE_v01.log` | `84cd6337e51f6ffe6c0ee635c718a7486be13eca458e276180e85dd53bebc626` |
| `protocol/PREVALENCE_CLASSIFICATION_RULES_DRAFT_v03.md` | `0f09f60c1ae02256b53273e413dd5631f48da0aefd833b538c1ce70d209728d0` |
| `protocol/PREVALENCE_CLASSIFICATION_RULES_DRAFT_v03_en.md` | `526fed1b9962e4f87be4ebb8c6609283fa25c8ab23333f35193b31c94cdb420b` |
| `protocol/PREVALENCE_CLASSIFICATION_RULES_v01.md` | `192c155092a8dcb141241d81e0ce131abcde5b284d2c6a45238ea1b25e45c55d` |
| `protocol/PREVALENCE_CLASSIFICATION_RULES_v01_en.md` | `e6a35213e7f4dccfe315dd262b92b5d1556cb8bfd75e042342876898e912f4b0` |
| `protocol/prevalence_rules_freeze_record_v01.json` | `3c74961ed699cfdb31d34c74e929707be366f0df20c45cca0f15c65c5ea30f54` |
| `scripts/freeze_prevalence_rules_v01.py` | `885aaccba08e5ae479aabe813a0b0dab2b38ef91c5aa33981e20ced8c123e1bc` |
| `scripts/prevalence_engine_v01.py` | `7a45c8bd3d2661d41667a0777709d46994d180b15fb5911b130c27817f82b0e8` |
| `scripts/prevalence_inputs_v01.py` | `230122c0cc30a63d4a68ccb3f7eeb953ac42120d0ab3bf0ceeeaaa9ebd36bb86` |
| `scripts/prevalence_rules_v01.py` | `59097f45ea40c8c213436f1113a2026346836f75d727d89425be5cf41ff5cd53` |
| `scripts/prevalence_run_v01.py` | `80133d38ef69f88c784bb154e33178f9d928dda0232da4404e2440cba5c7d928` |
| `scripts/test_freeze_prevalence_rules_v01.py` | `e867ee8cc24f1f4cf81cb77e957fb09575c4e1ba05c0f4a6892815f2c52b9378` |
| `scripts/test_prevalence_engine_v01.py` | `bfeab3d7b554f9bf0b376b02fc785136ad16be8d0dbc1d06c7999b65584f5ce8` |
| `scripts/test_prevalence_inputs_v01.py` | `ab0181c56b1346324cc9ce4b37292b17f31c0cea032802d32b3bd81bcc05d4ce` |
| `scripts/test_prevalence_rules_v01.py` | `75a64384b39f3b81bf855f284e4918c451cf75f3cbb0c4727d236fe6e8155099` |
| `scripts/test_prevalence_run_v01.py` | `acf0e18c182204e03541162a92bbb44cd314d9ee3f56745420b004c8a78b222d` |

## How to check

- Hashes: `sha256sum` of every file against the table; the freeze record lists the same values for the files it pins and records.
- Freeze: `python3 -c "import sys; sys.path.insert(0, 'scripts'); import freeze_prevalence_rules_v01 as F; print(F.verify_frozen())"` from the project root.
- Tests (fictitious data only): `python3 -m pytest -q scripts/test_prevalence_rules_v01.py scripts/test_prevalence_engine_v01.py scripts/test_prevalence_inputs_v01.py scripts/test_prevalence_run_v01.py scripts/test_freeze_prevalence_rules_v01.py`. They import `scripts/prevalence_classify_v01.py` (SHA-256 `e9e15df5a086fb1bd46dfc118494b6262020d3fad3a7d7b54969cd65b793df56`), `scripts/make_prevalence_coding_material_round2_v01.py` (SHA-256 `615ce233c5581f418115900bcf82555013b2462ae3330c1291ba32e4d6590a96`), `scripts/check_prevalence_coding_round2_v01.py` (SHA-256 `2640b912e4a7aca86a9a4b58d1fc9ba3a8802f0c2c64070a8f2f568caad0debd`), which are part of the registered design and of the round-2 coding material (section 8) and not of this archive.
