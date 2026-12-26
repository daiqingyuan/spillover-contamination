# Addendum to registration osf.io/f8up7: station blind test of range margins on new model families

Package of the twenty-fifth addendum. Frozen on 2026-12-21T13:58:31.294979+00:00 UTC, before the learning-rate pilot and before any new family was trained or evaluated on a formal world.
Design v02. A first version (v01) was frozen and withdrawn on 2026-12-21, before registration and before any pilot or formal job; the design names its files and lists the changes.

## What is registered

- `protocol/blind_families_design_v02.json` (SHA-256 `49b7a0c0880228621744cd4c13df54484a61aa45838f36d76498a75c1fb0917d`): the design. `protocol/BLIND_FAMILIES_DESIGN_v02_zh.md` is a reading copy in Chinese; where the two differ, the JSON file holds.
- `protocol/blind_families_freeze_record_v02.json`: the freeze record, which lists every file of this package with its SHA-256, the files of earlier work that are used unchanged, the state at the freeze, and the replay.
- `evidence/blind_families_v01/BLIND_MARGINS_v01.json`: the twelve frozen margins, with the script that computed them from the stored table of the post hoc comparison analysis.
- `evidence/blind_families_v02/ENGINEERING_GATES_CPU_v02.json`: the engineering gates of the four candidates on CPU, on synthetic series.
- `evidence/blind_families_v02/replay_calibration_v02/`: the two-stage analysis run on the stored records of the four calibration families, compared with the stored tables of the post hoc comparison analysis, and its independent recomputation. In-sample; no evidence for the margins.
- `dist/blind_families_pilot_bundle_manifest_v02.json`: the manifest of the pilot bundle (file hashes, the notebook hash, the design hash).
- `scripts/`: adapters, CPU gate collection, runner, bundle and notebook builder, session verifier, pilot analysis, two-stage analysis, independent recomputation, tests, the builder of the package that registers the sealed stage-1 file, freeze script and the script that built this package.

## Order of the study

1. This registration.
2. The learning-rate pilot (one session), its verification and its analysis, which writes the selection record.
3. The formal sessions of the selected families on both station domains, each verified after export.
4. Stage 1 of the analysis (no forecast of a control model is opened; the declarations and the equal-number lists of set S1 are sealed).
5. Registration of the sealed stage-1 file as a further addendum.
6. Stage 2 of the analysis (controls opened, declarations scored) and the independent recomputation.

## Files

| File | SHA-256 |
|---|---|
| `dist/blind_families_pilot_bundle_manifest_v02.json` | `5522e4bede34cb38ba2cba1585402ac312c508c7b641cebe904392d04af347de` |
| `evidence/blind_families_v01/BLIND_MARGINS_v01.json` | `5f4a12fc4efe6dfb77b21c9a9f6a3da40f945e28c676a6c6b10d58a20369809f` |
| `evidence/blind_families_v02/ENGINEERING_GATES_CPU_v02.json` | `f285de42a1391685ce628db68fe007a972ec4c5f3dbb127057434cfb737b45af` |
| `evidence/blind_families_v02/replay_calibration_v02/FAMILY_SPILLOVERS.csv` | `46e9192ed73a3736c95e71893c4a6af4e28739074b0c1518d16b8e74873bb2f9` |
| `evidence/blind_families_v02/replay_calibration_v02/RECOMPUTATION.json` | `de2c8b9758db1e7d470b74b2a078edf9d0117ff0ebaaad97216fbc1939f173b4` |
| `evidence/blind_families_v02/replay_calibration_v02/REPLAY_RESULT.json` | `434adc971840687026555b7d99974b7be409f34be2fbadfd2661ec88d991af84` |
| `evidence/blind_families_v02/replay_calibration_v02/S1_COMPARISONS.csv` | `c0f3d888f06d3b02d3f2b6b25376d3eb04f4a87641f0e8f95836e1de0c850d5f` |
| `evidence/blind_families_v02/replay_calibration_v02/S2_COMPARISONS.csv` | `734f4b546e77caa0297880d2747c6de4e7fdffd5080f33f1582a05730f538432` |
| `evidence/blind_families_v02/replay_calibration_v02/S3_COMPARISONS.csv` | `7eb70257593da06f682a3ddda54a9d260d4fc514f645237f5ca74b08f8da61a6` |
| `evidence/blind_families_v02/replay_calibration_v02/STAGE1_DECLARATIONS.json` | `10a9d76aab86f6f3c603b20d0f91303f1c6719508c3b289e9a5b98acab712a08` |
| `evidence/blind_families_v02/replay_calibration_v02/STAGE1_SEAL.json` | `a0d32205e46c6f23c64cdd583e394eaf171413b5d92ffdf0defd098a5069a867` |
| `evidence/blind_families_v02/replay_calibration_v02/STAGE2_RESULT.json` | `2058069f1777ac399fc61ac7ec9424bb24f1e5a7b2a72c1d189a5f5e1098f704` |
| `protocol/BLIND_FAMILIES_DESIGN_v02_zh.md` | `021dc23de8b5dc6c55a5aee876f3717dde99075896ccbd7f563c6c3fce43f66c` |
| `protocol/blind_families_design_v02.json` | `49b7a0c0880228621744cd4c13df54484a61aa45838f36d76498a75c1fb0917d` |
| `protocol/blind_families_freeze_record_v02.json` | `395c525bb423290eb7672d06c1eb479a104da5a78e60680e9056015355522ffb` |
| `scripts/analyze_blind_families_pilot_v02.py` | `59daf8ca041dafe6984bbc631d82758b13fab682267598b11e6c7dacbb9707fe` |
| `scripts/blind_families_adapters_v02.py` | `1e1a291acdcc0311f41cc67ab9c8c1eb206afb028fea4d4b914ff6fd40e78ed4` |
| `scripts/blind_families_analysis_v02.py` | `00ddcf13f38c6ce0bab227a0747aecb31d035962494fee1268b5a6383750386e` |
| `scripts/blind_families_margins_v01.py` | `e4aaf50fcff28776f79ff7e7b33dcd0122a4ec4062575c4e17efd91fcb9372c2` |
| `scripts/blind_families_recompute_v02.py` | `245ca578dc92da19c1b91381181bf9ec37af8a3baec5d3afd658c3c155c9ab4e` |
| `scripts/build_blind_families_colab_v02.py` | `3a1a20af5edc34df6acc11ab137a07ceaf92ab1c9b528a09126297c75ce4afae` |
| `scripts/build_osf_addendum_blind_families_stage1_v02.py` | `d1a08d8941d482f32b25acdc32c2313e084a82194b0cac15db62dc8f32de3963` |
| `scripts/build_osf_addendum_blind_families_v02.py` | `6225dc01511d1f8ebcd3a58b71cd36bbb8b31aeb9a5b105f84a315272f3d9ca7` |
| `scripts/collect_blind_families_cpu_gates_v02.py` | `0ab781dab92f49adcc08f83ef34ad6d19307471514b9c46e2ae49cd2e637b462` |
| `scripts/freeze_blind_families_v02.py` | `9f6bb2778193da51163d039f9efcb2f0828bdf0c1e23b9d9f618d9394b4e546e` |
| `scripts/run_blind_families_v02.py` | `aa92f36b1fc4ff7ad76b0bf35ff5d1911c94d0a64d19ad29623c5f54674dcac0` |
| `scripts/test_blind_families_analysis_v02.py` | `29b11ec947f4cd48b0925e91d448810d6f11e368857904e9dd6ff2120be204cd` |
| `scripts/verify_blind_families_session_v02.py` | `5b78323e14b52db1d124aa397ad16163ecd8611e9a3c7eb0ac8de8b1f801e2dd` |

The files of earlier work that the study uses unchanged are listed, with their SHA-256, in the freeze record and in the design (`frozen_files_used_unchanged`).
