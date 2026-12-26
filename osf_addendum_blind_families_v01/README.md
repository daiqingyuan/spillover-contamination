# Addendum to registration osf.io/f8up7: station blind test of range margins on new model families

Package of the twenty-fifth addendum. Frozen on 2026-12-21T11:20:19.839391+00:00 UTC, before the learning-rate pilot and before any new family was trained or evaluated on a formal world.

## What is registered

- `protocol/blind_families_design_v01.json` (SHA-256 `a8e6f0ad3b8125d64a751d8670f51ee02ba9c5765d42c7d8f8655c1d0c384b68`): the design. `protocol/BLIND_FAMILIES_DESIGN_v01_zh.md` is a reading copy in Chinese; where the two differ, the JSON file holds.
- `protocol/blind_families_freeze_record_v01.json`: the freeze record, which lists every file of this package with its SHA-256, the files of earlier work that are used unchanged, the state at the freeze, and the replay.
- `evidence/blind_families_v01/BLIND_MARGINS_v01.json`: the twelve frozen margins, with the script that computed them from the stored table of the post hoc comparison analysis.
- `evidence/blind_families_v01/ENGINEERING_GATES_CPU_v01.json`: the engineering gates of the four candidates on CPU, on synthetic series.
- `evidence/blind_families_v01/replay_calibration_v01/`: the two-stage analysis run on the stored records of the four calibration families, compared with the stored tables of the post hoc comparison analysis, and its independent recomputation. In-sample; no evidence for the margins.
- `dist/blind_families_pilot_bundle_manifest_v01.json`: the manifest of the pilot bundle (file hashes, the notebook hash, the design hash).
- `scripts/`: adapters, CPU gate collection, runner, bundle and notebook builder, session verifier, pilot analysis, two-stage analysis, independent recomputation, tests, freeze script and the script that built this package.

## Order of the study

1. This registration.
2. The learning-rate pilot (one session), its verification and its analysis, which writes the selection record.
3. The formal sessions of the selected families on both station domains, each verified after export.
4. Stage 1 of the analysis (no forecast of a control model is opened; the declarations of set S1 are sealed).
5. Stage 2 of the analysis (controls opened, declarations scored) and the independent recomputation.

## Files

| File | SHA-256 |
|---|---|
| `dist/blind_families_pilot_bundle_manifest_v01.json` | `5b72c605d584a83a4b78696337057bc7ab644f4305a180f9e786a288e6eeb247` |
| `evidence/blind_families_v01/BLIND_MARGINS_v01.json` | `5f4a12fc4efe6dfb77b21c9a9f6a3da40f945e28c676a6c6b10d58a20369809f` |
| `evidence/blind_families_v01/ENGINEERING_GATES_CPU_v01.json` | `5b2ef080f064574b783197a4db61c79369032251d2c7b9e75951b7370241af81` |
| `evidence/blind_families_v01/replay_calibration_v01/FAMILY_SPILLOVERS.csv` | `46e9192ed73a3736c95e71893c4a6af4e28739074b0c1518d16b8e74873bb2f9` |
| `evidence/blind_families_v01/replay_calibration_v01/RECOMPUTATION.json` | `10439086e971bd803aa0dc47f90d2c65026cd138f03c3ef4a7b1f3dbe1563cbc` |
| `evidence/blind_families_v01/replay_calibration_v01/REPLAY_RESULT.json` | `4161cbb30b745192ba1d5165b41ec84fa172518ec6ed2a293a05d1af61fb4f04` |
| `evidence/blind_families_v01/replay_calibration_v01/S1_COMPARISONS.csv` | `3c407bf63d0e52e1ee09c59458b91bae5a4f407f26a378cceffcb24a741f4f10` |
| `evidence/blind_families_v01/replay_calibration_v01/S2_COMPARISONS.csv` | `a9c28bd23ca17568971f45b5023ad8c4a6c02870dc2a7371f759ae6facbe8cb5` |
| `evidence/blind_families_v01/replay_calibration_v01/S3_COMPARISONS.csv` | `7eb70257593da06f682a3ddda54a9d260d4fc514f645237f5ca74b08f8da61a6` |
| `evidence/blind_families_v01/replay_calibration_v01/STAGE1_DECLARATIONS.json` | `1e107c912c9e476d01a0707b0e4529cb9acd73121ea24c081cdbc893bcb23534` |
| `evidence/blind_families_v01/replay_calibration_v01/STAGE1_SEAL.json` | `d38f322cb59d211b20d33139fc4470dc292ef51cceb7491f76e5a1989ecd41a9` |
| `evidence/blind_families_v01/replay_calibration_v01/STAGE2_RESULT.json` | `b82da779457adcb061bd27a98fdf5a713d41208dc19782c7821dd61f2c9986b4` |
| `protocol/BLIND_FAMILIES_DESIGN_v01_zh.md` | `271ba9a5c0b73c1e07413a9a1ab0aae4c9b14103fc9995ea54e5060078a9e7bf` |
| `protocol/blind_families_design_v01.json` | `a8e6f0ad3b8125d64a751d8670f51ee02ba9c5765d42c7d8f8655c1d0c384b68` |
| `protocol/blind_families_freeze_record_v01.json` | `6b7fc18be8ead3a2402dd3cb03c44a265f97f24aa45f3a9d1e7fdf29f95efd0d` |
| `scripts/analyze_blind_families_pilot_v01.py` | `55120530236e1b8cf64a48e8f751613c61ea7e3f740416feaea4c37c291ae388` |
| `scripts/blind_families_adapters_v01.py` | `097fc48bf162d3aaf35520cf76082c02c1324e335fe130467c322b43c6ccf740` |
| `scripts/blind_families_analysis_v01.py` | `ee5f1e3638202c1e3398d525c985ae2af4c7d775681051c1289354e91e070d42` |
| `scripts/blind_families_margins_v01.py` | `e4aaf50fcff28776f79ff7e7b33dcd0122a4ec4062575c4e17efd91fcb9372c2` |
| `scripts/blind_families_recompute_v01.py` | `59f98aeb7c02a5187462dbad39caf027df5c8ef925c600c846e9323bba13e01e` |
| `scripts/build_blind_families_colab_v01.py` | `156a3a321323a04a1524ef8ff35ef1eb357a33650c7c19da340377412d77a32c` |
| `scripts/build_osf_addendum_blind_families_v01.py` | `8187b5013ea93eca918f9050c95e20b6567bf633403dad0575a381b63d04ec8f` |
| `scripts/collect_blind_families_cpu_gates_v01.py` | `9ee483766f65cd4b700d7cd72dd157c7dd6d2703d5cde2026ece954576e24d63` |
| `scripts/freeze_blind_families_v01.py` | `eb6fb793ef84496c2c06c45ebbd273baa7d491d3dd633e588f4b0ee047723d5a` |
| `scripts/run_blind_families_v01.py` | `91e19e7a5a546c6857486ec72fc182ad6bda9daf7990a6daad6088e52a59e423` |
| `scripts/test_blind_families_analysis_v01.py` | `1c47000c0d91b23a31cb1fda9cf4b5b2907a605f62b96c5194ad0f1f21fb3d6a` |
| `scripts/verify_blind_families_session_v01.py` | `ab36a852bd56e182b1355b68a3ab29ad54e09fb23637dc0ff50598b6f65e3973` |

The files of earlier work that the study uses unchanged are listed, with their SHA-256, in the freeze record and in the design (`frozen_files_used_unchanged`).
