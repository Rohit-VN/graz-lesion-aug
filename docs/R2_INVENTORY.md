# R2_INVENTORY.md — round-2 WP0 inventory of `mirror/`

Generated 2026-12-13T10:04Z by `gla r2inventory` (machine-readable hashes: `configs/r2_inventory.json`).

**Summary:** 60 artefact groups · MISSING (blocking): **0** · regenerate: 3 · checks failed: **0** of 71 · files hashed: 102

## Library versions (round 1, pinned for round 2)

Source: `env/requirements.lock.txt` (created in round 2 from the round-1 VM logs / checkpoints, see the file header).

| package | version |
|---|---|
| diffusers | unpinned (round-1 version not logged) |
| peft | unpinned (round-1 version not logged) |
| python | 3.13.16 (recorded, not pip-pinned) |
| torch | 2.14.1+cu130 (recorded, not pip-pinned) |
| ultralytics | 8.4.231 (pinned) |

## Artefacts needed by PLAN_ROUND2 §4

| artefact | status | detail | needed by |
|---|---|---|---|
| `cache/meta/images.parquet` | present |  | all lists, truth, arms |
| `cache/meta/lesions.parquet` | present |  | all lists, truth, arms |
| `cache/splits/folds.parquet` | present | VM asserts byte equality after `gla splits` | all lists (R replication) |
| `cache/splits/fold0.json` | present | VM asserts byte equality after `gla splits` | all lists (R replication) |
| `cache/splits/fold1.json` | present | VM asserts byte equality after `gla splits` | all lists (R replication) |
| `cache/splits/fold2.json` | present | VM asserts byte equality after `gla splits` | all lists (R replication) |
| `artifacts/synth/fold0/diff_order.json` | present |  | A2/A3/S5CP/S5DF/S5MX/S5HC site order |
| `artifacts/synth/fold0/cp/` | present | 300 PNG, index 300 rows | A2, S5CP, S5MX, S5HC (polygon boxes) |
| `artifacts/synth/fold0/hardpaste/` | present | 300 PNG, index 300 rows | CP-fallback count (WP1) |
| `artifacts/synth/fold0/diff/` | present | 225 PNG, index 225 rows | A3, S5DF, S5MX |
| `artifacts/synth/fold0/empty/` | present | 300 PNG, index 300 rows | polygon boxes (cross-check) |
| `artifacts/synth/fold0/empty_fp/` | present | 100 PNG, index 100 rows | fp_empty / fp_clean / fp_cpnull site list |
| `artifacts/synth/fold1/diff_order.json` | present |  | A2/A3/S5CP/S5DF/S5MX/S5HC site order |
| `artifacts/synth/fold1/cp/` | present | 300 PNG, index 300 rows | A2, S5CP, S5MX, S5HC (polygon boxes) |
| `artifacts/synth/fold1/hardpaste/` | present | 300 PNG, index 300 rows | CP-fallback count (WP1) |
| `artifacts/synth/fold1/diff/` | present | 181 PNG, index 181 rows | A3, S5DF, S5MX |
| `artifacts/synth/fold1/empty/` | present | 300 PNG, index 300 rows | polygon boxes (cross-check) |
| `artifacts/synth/fold1/empty_fp/` | present | 98 PNG, index 98 rows | fp_empty / fp_clean / fp_cpnull site list |
| `artifacts/synth/fold2/diff_order.json` | present |  | A2/A3/S5CP/S5DF/S5MX/S5HC site order |
| `artifacts/synth/fold2/cp/` | present | 300 PNG, index 300 rows | A2, S5CP, S5MX, S5HC (polygon boxes) |
| `artifacts/synth/fold2/hardpaste/` | present | 300 PNG, index 300 rows | CP-fallback count (WP1) |
| `artifacts/synth/fold2/diff/` | present | 170 PNG, index 170 rows | A3, S5DF, S5MX |
| `artifacts/synth/fold2/empty/` | present | 300 PNG, index 300 rows | polygon boxes (cross-check) |
| `artifacts/synth/fold2/empty_fp/` | present | 99 PNG, index 99 rows | fp_empty / fp_clean / fp_cpnull site list |
| `runs/A0_f0_s0/weights/last.pt` | present |  | fp_cpnull of round-1 models |
| `preds/A0_f0_s0/` | present | hashes checked against results/ANALYSIS_LOCK | WP1 re-analysis; v2 lock re-verification |
| `runs/A0_f1_s0/weights/last.pt` | present |  | fp_cpnull of round-1 models |
| `preds/A0_f1_s0/` | present | hashes checked against results/ANALYSIS_LOCK | WP1 re-analysis; v2 lock re-verification |
| `runs/A0_f2_s0/weights/last.pt` | present |  | fp_cpnull of round-1 models |
| `preds/A0_f2_s0/` | present | hashes checked against results/ANALYSIS_LOCK | WP1 re-analysis; v2 lock re-verification |
| `runs/A1_f0_s0/weights/last.pt` | present |  | hard-negative mining (A1); fp_cpnull of round-1 models |
| `preds/A1_f0_s0/` | present | hashes checked against results/ANALYSIS_LOCK | WP1 re-analysis; v2 lock re-verification |
| `runs/A1_f1_s0/weights/last.pt` | present |  | hard-negative mining (A1); fp_cpnull of round-1 models |
| `preds/A1_f1_s0/` | present | hashes checked against results/ANALYSIS_LOCK | WP1 re-analysis; v2 lock re-verification |
| `runs/A1_f2_s0/weights/last.pt` | present |  | hard-negative mining (A1); fp_cpnull of round-1 models |
| `preds/A1_f2_s0/` | present | hashes checked against results/ANALYSIS_LOCK | WP1 re-analysis; v2 lock re-verification |
| `runs/A2_f0_s0/weights/last.pt` | present |  | fp_cpnull of round-1 models |
| `preds/A2_f0_s0/` | present | hashes checked against results/ANALYSIS_LOCK | WP1 re-analysis; v2 lock re-verification |
| `runs/A2_f1_s0/weights/last.pt` | present |  | fp_cpnull of round-1 models |
| `preds/A2_f1_s0/` | present | hashes checked against results/ANALYSIS_LOCK | WP1 re-analysis; v2 lock re-verification |
| `runs/A2_f2_s0/weights/last.pt` | present |  | fp_cpnull of round-1 models |
| `preds/A2_f2_s0/` | present | hashes checked against results/ANALYSIS_LOCK | WP1 re-analysis; v2 lock re-verification |
| `runs/A3_f0_s0/weights/last.pt` | present |  | fp_cpnull of round-1 models |
| `preds/A3_f0_s0/` | present | hashes checked against results/ANALYSIS_LOCK | WP1 re-analysis; v2 lock re-verification |
| `runs/A3_f1_s0/weights/last.pt` | present |  | fp_cpnull of round-1 models |
| `preds/A3_f1_s0/` | present | hashes checked against results/ANALYSIS_LOCK | WP1 re-analysis; v2 lock re-verification |
| `runs/A3_f2_s0/weights/last.pt` | present |  | fp_cpnull of round-1 models |
| `preds/A3_f2_s0/` | present | hashes checked against results/ANALYSIS_LOCK | WP1 re-analysis; v2 lock re-verification |
| `runs/A7_f0_s0/weights/last.pt` | present |  | fp_cpnull of round-1 models |
| `preds/A7_f0_s0/` | present | hashes checked against results/ANALYSIS_LOCK | WP1 re-analysis; v2 lock re-verification |
| `runs/A7_f1_s0/weights/last.pt` | present |  | fp_cpnull of round-1 models |
| `preds/A7_f1_s0/` | present | hashes checked against results/ANALYSIS_LOCK | WP1 re-analysis; v2 lock re-verification |
| `runs/A7_f2_s0/weights/last.pt` | present |  | fp_cpnull of round-1 models |
| `preds/A7_f2_s0/` | present | hashes checked against results/ANALYSIS_LOCK | WP1 re-analysis; v2 lock re-verification |
| `artifacts/sites/fold0/{sites,fp_sites,placement,calib}` | regenerate | never synced in round 1. Polygon BOXES (S box rule) come from synth/*/{cp,empty,empty_fp}/index.parquet (= site polygon bbox x scale, gen/cp.py). Polygons (cpnull, harm, proc) and calib.json are rebuilt on the VM by `gla sites` (deterministic seeds) and verified against those index boxes by `gla sites-verify`; on mismatch the polygon-dependent extras use an ellipse inscribed in the index box (logged) | fp_cpnull (secondary), S5HC (pri 6), S5PR (pri 7) |
| `artifacts/sites/fold1/{sites,fp_sites,placement,calib}` | regenerate | never synced in round 1. Polygon BOXES (S box rule) come from synth/*/{cp,empty,empty_fp}/index.parquet (= site polygon bbox x scale, gen/cp.py). Polygons (cpnull, harm, proc) and calib.json are rebuilt on the VM by `gla sites` (deterministic seeds) and verified against those index boxes by `gla sites-verify`; on mismatch the polygon-dependent extras use an ellipse inscribed in the index box (logged) | fp_cpnull (secondary), S5HC (pri 6), S5PR (pri 7) |
| `artifacts/sites/fold2/{sites,fp_sites,placement,calib}` | regenerate | never synced in round 1. Polygon BOXES (S box rule) come from synth/*/{cp,empty,empty_fp}/index.parquet (= site polygon bbox x scale, gen/cp.py). Polygons (cpnull, harm, proc) and calib.json are rebuilt on the VM by `gla sites` (deterministic seeds) and verified against those index boxes by `gla sites-verify`; on mismatch the polygon-dependent extras use an ellipse inscribed in the index box (logged) | fp_cpnull (secondary), S5HC (pri 6), S5PR (pri 7) |
| `artifacts/banks` | not needed | memorisation banks; round 2 generates no new diffusion lesions (harmonised CP is exempt from the memo filter, plan WP7); the M4 recheck embeds crops on the fly | - |
| `artifacts/lora` | not needed | present: ['fold0']; no new LoRA generation in round 2 (§9) | - |
| `artifacts/supp/real` | present | 45 real lesion crops | WP1 dossier contact sheet (H3) |

## Checks against manifests and results/ANALYSIS_LOCK

| check | ok | detail |
|---|---|---|
| meta counts vs manifest | ✅ | images 20327 / lesions 45 vs manifest 20327 / 45 |
| splits test sizes vs manifest (seed 198) | ✅ | f0 test 6714/6714, f1 test 6855/6855, f2 test 6758/6758 |
| artifacts/synth/fold0/cp PNG count vs manifest_cp_sites | ✅ | 300 vs 300 |
| artifacts/synth/fold0/hardpaste PNG count vs manifest_cp_sites | ✅ | 300 vs 300 |
| artifacts/synth/fold0/diff PNG count vs manifest | ✅ | 225 vs 225 |
| artifacts/synth/fold0/empty PNG count vs manifest | ✅ | 300 vs 300 |
| artifacts/synth/fold0/empty_fp PNG count vs manifest | ✅ | 100 vs 100 |
| fold0 diff_order == diff index sites | ✅ | 225 sites |
| fold0 diff_order ⊂ cp sites | ✅ |  |
| artifacts/synth/fold1/cp PNG count vs manifest_cp_sites | ✅ | 300 vs 300 |
| artifacts/synth/fold1/hardpaste PNG count vs manifest_cp_sites | ✅ | 300 vs 300 |
| artifacts/synth/fold1/diff PNG count vs manifest | ✅ | 181 vs 181 |
| artifacts/synth/fold1/empty PNG count vs manifest | ✅ | 300 vs 300 |
| artifacts/synth/fold1/empty_fp PNG count vs manifest | ✅ | 98 vs 98 |
| fold1 diff_order == diff index sites | ✅ | 181 sites |
| fold1 diff_order ⊂ cp sites | ✅ |  |
| artifacts/synth/fold2/cp PNG count vs manifest_cp_sites | ✅ | 300 vs 300 |
| artifacts/synth/fold2/hardpaste PNG count vs manifest_cp_sites | ✅ | 300 vs 300 |
| artifacts/synth/fold2/diff PNG count vs manifest | ✅ | 170 vs 170 |
| artifacts/synth/fold2/empty PNG count vs manifest | ✅ | 300 vs 300 |
| artifacts/synth/fold2/empty_fp PNG count vs manifest | ✅ | 99 vs 99 |
| fold2 diff_order == diff index sites | ✅ | 170 sites |
| fold2 diff_order ⊂ cp sites | ✅ |  |
| preds/A0_f0_s0/fp_clean.parquet vs ANALYSIS_LOCK | ✅ | a131161f9f45 |
| preds/A0_f0_s0/fp_empty.parquet vs ANALYSIS_LOCK | ✅ | ffffba57327e |
| preds/A0_f0_s0/synth_diff.parquet vs ANALYSIS_LOCK | ✅ | 0954b3a29856 |
| preds/A0_f0_s0/test.parquet vs ANALYSIS_LOCK | ✅ | 70d1d8fc00cc |
| preds/A0_f1_s0/fp_clean.parquet vs ANALYSIS_LOCK | ✅ | c3b45e8503ea |
| preds/A0_f1_s0/fp_empty.parquet vs ANALYSIS_LOCK | ✅ | d0b7a7dc2dc0 |
| preds/A0_f1_s0/synth_diff.parquet vs ANALYSIS_LOCK | ✅ | cf868df6c32c |
| preds/A0_f1_s0/test.parquet vs ANALYSIS_LOCK | ✅ | 035a1c446bc7 |
| preds/A0_f2_s0/fp_clean.parquet vs ANALYSIS_LOCK | ✅ | 1278072173a2 |
| preds/A0_f2_s0/fp_empty.parquet vs ANALYSIS_LOCK | ✅ | 4ff120f44602 |
| preds/A0_f2_s0/synth_diff.parquet vs ANALYSIS_LOCK | ✅ | 26b6a784e92b |
| preds/A0_f2_s0/test.parquet vs ANALYSIS_LOCK | ✅ | 3c9e54dd9f08 |
| preds/A1_f0_s0/fp_clean.parquet vs ANALYSIS_LOCK | ✅ | c3fc87b4877f |
| preds/A1_f0_s0/fp_empty.parquet vs ANALYSIS_LOCK | ✅ | 85c2d6c4db49 |
| preds/A1_f0_s0/test.parquet vs ANALYSIS_LOCK | ✅ | cfc05586d451 |
| preds/A1_f1_s0/fp_clean.parquet vs ANALYSIS_LOCK | ✅ | 2bb157c68108 |
| preds/A1_f1_s0/fp_empty.parquet vs ANALYSIS_LOCK | ✅ | 491213a618bf |
| preds/A1_f1_s0/test.parquet vs ANALYSIS_LOCK | ✅ | 400e3355173f |
| preds/A1_f2_s0/fp_clean.parquet vs ANALYSIS_LOCK | ✅ | 1df6b7990b83 |
| preds/A1_f2_s0/fp_empty.parquet vs ANALYSIS_LOCK | ✅ | d2dc9543a11f |
| preds/A1_f2_s0/test.parquet vs ANALYSIS_LOCK | ✅ | b262022351bd |
| preds/A2_f0_s0/fp_clean.parquet vs ANALYSIS_LOCK | ✅ | d70e0c078ee4 |
| preds/A2_f0_s0/fp_empty.parquet vs ANALYSIS_LOCK | ✅ | 02b7cf99b287 |
| preds/A2_f0_s0/test.parquet vs ANALYSIS_LOCK | ✅ | b3c310994aac |
| preds/A2_f1_s0/fp_clean.parquet vs ANALYSIS_LOCK | ✅ | 24accd1435fa |
| preds/A2_f1_s0/fp_empty.parquet vs ANALYSIS_LOCK | ✅ | e54b342b9e3f |
| preds/A2_f1_s0/test.parquet vs ANALYSIS_LOCK | ✅ | c032c0d0e683 |
| preds/A2_f2_s0/fp_clean.parquet vs ANALYSIS_LOCK | ✅ | 417947574803 |
| preds/A2_f2_s0/fp_empty.parquet vs ANALYSIS_LOCK | ✅ | 6b861275eb2b |
| preds/A2_f2_s0/test.parquet vs ANALYSIS_LOCK | ✅ | e80752d1675e |
| preds/A3_f0_s0/fp_clean.parquet vs ANALYSIS_LOCK | ✅ | 77a4fd2b6e40 |
| preds/A3_f0_s0/fp_empty.parquet vs ANALYSIS_LOCK | ✅ | c3e41804bece |
| preds/A3_f0_s0/test.parquet vs ANALYSIS_LOCK | ✅ | 65451d40bf47 |
| preds/A3_f1_s0/fp_clean.parquet vs ANALYSIS_LOCK | ✅ | ba0bdcc1d6cb |
| preds/A3_f1_s0/fp_empty.parquet vs ANALYSIS_LOCK | ✅ | 14a48fad62f8 |
| preds/A3_f1_s0/test.parquet vs ANALYSIS_LOCK | ✅ | 07cccdca623b |
| preds/A3_f2_s0/fp_clean.parquet vs ANALYSIS_LOCK | ✅ | 3dde546f7846 |
| preds/A3_f2_s0/fp_empty.parquet vs ANALYSIS_LOCK | ✅ | d3cd6e998c49 |
| preds/A3_f2_s0/test.parquet vs ANALYSIS_LOCK | ✅ | e77b45c003d3 |
| preds/A7_f0_s0/fp_clean.parquet vs ANALYSIS_LOCK | ✅ | 924debe0fc23 |
| preds/A7_f0_s0/fp_empty.parquet vs ANALYSIS_LOCK | ✅ | 62900a788d78 |
| preds/A7_f0_s0/test.parquet vs ANALYSIS_LOCK | ✅ | e9f4edd7771a |
| preds/A7_f1_s0/fp_clean.parquet vs ANALYSIS_LOCK | ✅ | 03c84d559849 |
| preds/A7_f1_s0/fp_empty.parquet vs ANALYSIS_LOCK | ✅ | 21c801011045 |
| preds/A7_f1_s0/test.parquet vs ANALYSIS_LOCK | ✅ | 695775f9a4f1 |
| preds/A7_f2_s0/fp_clean.parquet vs ANALYSIS_LOCK | ✅ | 5639392dd6b7 |
| preds/A7_f2_s0/fp_empty.parquet vs ANALYSIS_LOCK | ✅ | f5f27a91a8b4 |
| preds/A7_f2_s0/test.parquet vs ANALYSIS_LOCK | ✅ | cf9f4fc53d85 |

## PNG directories (count, digest = sha256 over sorted `name sha256` lines)

| dir | PNG | digest |
|---|---|---|
| `artifacts/synth/fold0/cp` | 300 | `dd12a765358ef97e` |
| `artifacts/synth/fold0/diff` | 225 | `6c3cc78ad736db55` |
| `artifacts/synth/fold0/empty` | 300 | `a93690c54780d2d0` |
| `artifacts/synth/fold0/empty_fp` | 100 | `cdc3ca7cc9da1e4b` |
| `artifacts/synth/fold0/hardpaste` | 300 | `5caa0b00668b04ba` |
| `artifacts/synth/fold1/cp` | 300 | `7b8e179a59eb1557` |
| `artifacts/synth/fold1/diff` | 181 | `b4ab3ef8c45ad993` |
| `artifacts/synth/fold1/empty` | 300 | `756ee9c19e5f6195` |
| `artifacts/synth/fold1/empty_fp` | 98 | `eec4bc59dae3dd4f` |
| `artifacts/synth/fold1/hardpaste` | 300 | `de61f446847d2f86` |
| `artifacts/synth/fold2/cp` | 300 | `c0275e2970c712b0` |
| `artifacts/synth/fold2/diff` | 170 | `8edf6215658da8d4` |
| `artifacts/synth/fold2/empty` | 300 | `9c18477b3bb18469` |
| `artifacts/synth/fold2/empty_fp` | 99 | `60ec66a2b3182a08` |
| `artifacts/synth/fold2/hardpaste` | 300 | `d2718dc18c4838e6` |

## File SHA-256

| file | sha256 |
|---|---|
| `artifacts/synth/fold0/cp/index.parquet` | `ac60aab625d3335992d8aeb113416a4c5a11c849fe803aed595dbed805b681fd` |
| `artifacts/synth/fold0/diff/index.parquet` | `5f5da223321439a246400524c8876cd059dbcab8e9459c0a2a40de68215ca40d` |
| `artifacts/synth/fold0/diff_order.json` | `c2522d2fb7d5bb91d2ed00af4351d3f5b9fee000f5a223dcf8f6cded77d1140f` |
| `artifacts/synth/fold0/empty/index.parquet` | `383c69ffec311db7d58b835349cfaa463c32601337d254b35fb19ec560c20026` |
| `artifacts/synth/fold0/empty_fp/index.parquet` | `d91cc635add0712cdf857c14f94a8adbb376ce54c7f8665d8be56b8fed4e80aa` |
| `artifacts/synth/fold0/hardpaste/index.parquet` | `ac60aab625d3335992d8aeb113416a4c5a11c849fe803aed595dbed805b681fd` |
| `artifacts/synth/fold1/cp/index.parquet` | `58018c64c1aaeec805ee1c0692d0e8c2110856f2f93a173068ce8b89de98f950` |
| `artifacts/synth/fold1/diff/index.parquet` | `28d0f85cd5a4aeb92f5a327541f8292a495655824022e62fbc2a91cf91887f73` |
| `artifacts/synth/fold1/diff_order.json` | `0fa9077a217f4ea88f7c64d9c10407719ccdea82e4950954d89e0c7b4cc9f96e` |
| `artifacts/synth/fold1/empty/index.parquet` | `3d58ca19c6344d3c58bc73b4401b92729a08484fd410a1328c6931206d1e1b92` |
| `artifacts/synth/fold1/empty_fp/index.parquet` | `0a4bed81ca6cd74cd6005273e3b1130ec1a9aabddc25525ce1752edea7f1b3f9` |
| `artifacts/synth/fold1/hardpaste/index.parquet` | `58018c64c1aaeec805ee1c0692d0e8c2110856f2f93a173068ce8b89de98f950` |
| `artifacts/synth/fold2/cp/index.parquet` | `bbb106d0cdc065229fc98b2e8ce4a5f118610b8e1c145d9ea8f9674d40758f5f` |
| `artifacts/synth/fold2/diff/index.parquet` | `24f94fbc63761cd144d9fcfc90409bd95e94d4c6d76acf7f1de2e8d076322b12` |
| `artifacts/synth/fold2/diff_order.json` | `ded18eecddd04cb1cf3e69beb753128e23ffb9a460f725818d292520b5d56a91` |
| `artifacts/synth/fold2/empty/index.parquet` | `7b2992e6850ed6419a0b84fa2a3af3bca2e1b0c1c24ca6a545c9a241e3952a06` |
| `artifacts/synth/fold2/empty_fp/index.parquet` | `5ce8de34c2c0d0c9cf280fb20e5569eef4886bafb411c1c73328710ee4fe58e8` |
| `artifacts/synth/fold2/hardpaste/index.parquet` | `bbb106d0cdc065229fc98b2e8ce4a5f118610b8e1c145d9ea8f9674d40758f5f` |
| `cache/meta/images.parquet` | `90c4dcd337895aa8ab19e3833700beac979a9908e40934685f47d469c7099fbd` |
| `cache/meta/lesions.parquet` | `655e37766164ad4bcd2c865459360ad92b71e7bd647faa383685304da2534fe4` |
| `cache/splits/fold0.json` | `7675a2a1cfe90be236413510a498fa9a665e265e84be14e0e0fdff9b1b2a6f80` |
| `cache/splits/fold1.json` | `09883e8c282e9f0b863812bbc5e136448645ae1f25162af23e5969b6d16147c6` |
| `cache/splits/fold2.json` | `8795585ab1114c17af83eb697fd64ae3f7b2436c74b22c444a4a3b5cfe9466d0` |
| `cache/splits/folds.parquet` | `9e9b14c9ee840cdcf344934c3469c7935aae3e9cd4f33796094657dcb872907b` |
| `preds/A0_f0_s0/fp_clean.parquet` | `a131161f9f4584fa8082312308aa4351263558c8b145d5a31c8643acb4213121` |
| `preds/A0_f0_s0/fp_empty.parquet` | `ffffba57327e9b52a4f73dab66baee07dc5db302cca1ea5c3b9fa2b8f8da80aa` |
| `preds/A0_f0_s0/synth_diff.parquet` | `0954b3a298560132d7a536ae58fc0de12945da91a3201976c897f90417f5db24` |
| `preds/A0_f0_s0/test.parquet` | `70d1d8fc00ccf407e8993c101efdd247c744fdd23f22f56e8d4cb93cef98c254` |
| `preds/A0_f1_s0/fp_clean.parquet` | `c3b45e8503ea8bf8072139d311b2af32d6b18cae67f509fe64bee9154c0b3cf2` |
| `preds/A0_f1_s0/fp_empty.parquet` | `d0b7a7dc2dc002b40fd89c4b32de13845d96cee7e01366049934d2ec5802d2a6` |
| `preds/A0_f1_s0/synth_diff.parquet` | `cf868df6c32c93fdd6475da783413191b933da2433bbc0c2604aaa036e66c68d` |
| `preds/A0_f1_s0/test.parquet` | `035a1c446bc77bb070e891d0d1e18bd396c1cafda29e9de7d7b3ce91543f2acd` |
| `preds/A0_f2_s0/fp_clean.parquet` | `1278072173a29e19ad512312b1dbb666a88c55c56232decffa5b790b4a78b0ae` |
| `preds/A0_f2_s0/fp_empty.parquet` | `4ff120f4460276c7b192e888ae73ef4b09586ba93a99202c3739ae5d06206cf2` |
| `preds/A0_f2_s0/synth_diff.parquet` | `26b6a784e92ba2842d5b9f6527dcdcd678ab014b121ae8d7eac77979e14e7ce0` |
| `preds/A0_f2_s0/test.parquet` | `3c9e54dd9f08653dafc936b517c220434484a2f54303defea423b6da68649213` |
| `preds/A1_f0_s0/fp_clean.parquet` | `c3fc87b4877fa7974c31f5f83ed6f8c07e5684ea1c7a6d2080bd250729577dae` |
| `preds/A1_f0_s0/fp_empty.parquet` | `85c2d6c4db494059555c8e7d7e266fa8fea0801877e4cc1a45b1cc5dcd91686d` |
| `preds/A1_f0_s0/test.parquet` | `cfc05586d451b80b45661c3a8ad11575a757db9c5ecf4a4032523bd4509ebcbb` |
| `preds/A1_f1_s0/fp_clean.parquet` | `2bb157c68108930f1a1198727f1ea2125d2e291b1fa8e68ae1224cb0ba68d18c` |
| `preds/A1_f1_s0/fp_empty.parquet` | `491213a618bfb44c5db6c272b054d3ddc0e592039946d0f473689a2f1b9e16b6` |
| `preds/A1_f1_s0/test.parquet` | `400e3355173ff5efcd4d233665bcb3ecb4549ca89b34ef715cd3b68307b1dc05` |
| `preds/A1_f2_s0/fp_clean.parquet` | `1df6b7990b83584b30475e3aff47a4b3b76cdd8b883ea3e0d8a474af57e2ad53` |
| `preds/A1_f2_s0/fp_empty.parquet` | `d2dc9543a11f53bdd8d5415aacd588eb2fa44e5c7483f886adfc5407d70df338` |
| `preds/A1_f2_s0/test.parquet` | `b262022351bde4adfe8f0ad11527aedb3998f9ba9bdbb8a16c24ec815e7e0609` |
| `preds/A2_f0_s0/fp_clean.parquet` | `d70e0c078ee415e78bedbf18f78cdd90f191a4270d5c636593bcd524a6282a0f` |
| `preds/A2_f0_s0/fp_empty.parquet` | `02b7cf99b287e9d4c9fea445898d2353d1b348d2b8ddfe433755865ecca5eb3f` |
| `preds/A2_f0_s0/test.parquet` | `b3c310994aac5ff0032141387c168a91fedd4a6167168046a8546699d79a0d42` |
| `preds/A2_f1_s0/fp_clean.parquet` | `24accd1435fa2742e7d22784a115b1bd1000781cb4c4646f01466336055a46a5` |
| `preds/A2_f1_s0/fp_empty.parquet` | `e54b342b9e3fff0d15182d4c6b249e38535755dec119f3f04a87483e81600cac` |
| `preds/A2_f1_s0/test.parquet` | `c032c0d0e683317ae7b37fc15b8f38d7b5ea021a5f408d238dcb8e34a53dbc8d` |
| `preds/A2_f2_s0/fp_clean.parquet` | `417947574803155ea2d915f8a1df5ecb1e7319434e944efb41dd47e5e56f176d` |
| `preds/A2_f2_s0/fp_empty.parquet` | `6b861275eb2bc3ac4c166ea32ae69a2480589c133f6329c612916556ac5e2235` |
| `preds/A2_f2_s0/test.parquet` | `e80752d1675e23f020e90619247e50925c869120db062abecf6df071c210d8e4` |
| `preds/A3_f0_s0/fp_clean.parquet` | `77a4fd2b6e4041fe5551d3526c956b01b60b18edf20c9eac9e1838b054281490` |
| `preds/A3_f0_s0/fp_empty.parquet` | `c3e41804beceff818681d426d2a98a6e41ddab7e5df905ddc350815d3fc14d7d` |
| `preds/A3_f0_s0/test.parquet` | `65451d40bf47b9078a6ef2f2af5f00b096108cc4fb6c8abd0f1b65bf4db15763` |
| `preds/A3_f1_s0/fp_clean.parquet` | `ba0bdcc1d6cb578a2355ecccf29f9725454b1049a15ac9715eeb1970c6198b8a` |
| `preds/A3_f1_s0/fp_empty.parquet` | `14a48fad62f81597447d3c00f29d97290182cac5b23489fea9381962f8851dd8` |
| `preds/A3_f1_s0/test.parquet` | `07cccdca623b3c789ebb98e31e8f3d3b55738b15a7c8eff89d203805c3c792b8` |
| `preds/A3_f2_s0/fp_clean.parquet` | `3dde546f7846b541b65ac8d5243e5b6895f1638274c22649a8412ded9041250c` |
| `preds/A3_f2_s0/fp_empty.parquet` | `d3cd6e998c49b57706f8358b76a72a50b62a1350bd707c9f599be8fede9c5d45` |
| `preds/A3_f2_s0/test.parquet` | `e77b45c003d3832b796b5f39d258b7bb0c8b9fb6ca543270e08b8bdfc3db41a3` |
| `preds/A7_f0_s0/fp_clean.parquet` | `924debe0fc2386980ac3dd1a91f5f17d441c1d7c9c7d7708e3355959fd92218a` |
| `preds/A7_f0_s0/fp_empty.parquet` | `62900a788d78df40f7c403442db4de5429f894118a123bd5ff83a857f4a69d78` |
| `preds/A7_f0_s0/test.parquet` | `e9f4edd7771ae67fd0f599b5cb9f75feff6c58eed3add2c59a85c0e4fab68edb` |
| `preds/A7_f1_s0/fp_clean.parquet` | `03c84d5598495445494fafdaf7915431021e50da4b0b1eab109242cf38c26e08` |
| `preds/A7_f1_s0/fp_empty.parquet` | `21c80101104509f99d70d777778c6d521935c1cd4696fba8602dce6e9af1628f` |
| `preds/A7_f1_s0/test.parquet` | `695775f9a4f1abbbefef00c86ae42e1b3f907338db7b5bff9e42e86450d03ef7` |
| `preds/A7_f2_s0/fp_clean.parquet` | `5639392dd6b748c5bd5669fc8ef75331966bfa4d4fd547822ab084952c1a2c63` |
| `preds/A7_f2_s0/fp_empty.parquet` | `f5f27a91a8b469c02c2b5d06b32635fee4b7774992e349cf96f3349ea1283501` |
| `preds/A7_f2_s0/test.parquet` | `cf9f4fc53d85d4b94d0d5d15d4b1356bcdc3165fb1475c832ef95492ed37b390` |
| `runs/A0_f0_s0/manifest.json` | `79ad3a8bbf0c8ab062932414fe68c74ef7f1ec6408c04116601b130bb1c247e8` |
| `runs/A0_f0_s0/weights/last.pt` | `92c003479e362d67e6be2ce4318f6c9251d9e1714127499bad0ee888210210c6` |
| `runs/A0_f1_s0/manifest.json` | `b747bc5126f029b1ee2e8add853fc328cb326a4ec92140c880cf31d2fdd2da23` |
| `runs/A0_f1_s0/weights/last.pt` | `9fb447e5c00db5de1b3692d7ab57a9439e9374a5778a3d3f8e32e2aee02d79bf` |
| `runs/A0_f2_s0/manifest.json` | `e6a0ade7cec87a6a52ccf47567e06882e6e104d99fd05baa7daf7a31db911001` |
| `runs/A0_f2_s0/weights/last.pt` | `43831a9ee2912d54fdd20778f8dd2c7626cdeb9f10196a5baf6a385c2636a2a3` |
| `runs/A1_f0_s0/manifest.json` | `1d7824647351812d1f7dc6d85f0e09a7aa73167b80d1e3600a2d74ebb296e3c4` |
| `runs/A1_f0_s0/weights/last.pt` | `51b0f4277f1d09443d6cc1ecdf825f596b960670f1898e91d08d65a9b0d82a78` |
| `runs/A1_f1_s0/manifest.json` | `4e18d75311f87654243804c0fd3802d79d82a490bcbc6d889327ab51606f9889` |
| `runs/A1_f1_s0/weights/last.pt` | `1745bb81234c6b478006cc96eda91555102b32feab1be4de884e724dbe81f46c` |
| `runs/A1_f2_s0/manifest.json` | `bd6bd77b8738bb587f3e0e25f3c6a119756ebc05b8a338d9bea91cf7a9eae983` |
| `runs/A1_f2_s0/weights/last.pt` | `893067bc2fd812cebe2475d7b6ccfb48781edba13934101f506d3bd3e4047ff8` |
| `runs/A2_f0_s0/manifest.json` | `b9789528b69bc7a264b2b43746b3d38f4ddcba49187977dc8faf97d9f8b2b762` |
| `runs/A2_f0_s0/weights/last.pt` | `d26257788454bbd093be28d231e6ca066e026ee64eb54db028aa96a89607355a` |
| `runs/A2_f1_s0/manifest.json` | `ef42e8742f2d64e79b7e2b411c61c56b3a5c6f441b3f02ae973d7114896a1050` |
| `runs/A2_f1_s0/weights/last.pt` | `0c9ce0ed30dea6dcfaec188b058b5c7a40ee7c55204fd8590a7cc2a1dcc3d262` |
| `runs/A2_f2_s0/manifest.json` | `531e3b1e42e614ad272adf2b07ec8ee4c84f7936c5009ebadc3611a3336572e8` |
| `runs/A2_f2_s0/weights/last.pt` | `97f8ef9366839949542ad73d72891408343c564a79255e7885b9429ea19adb5e` |
| `runs/A3_f0_s0/manifest.json` | `76249e06bd1295a6fc4ab50e0f5f19f75b953d444d133e3e9606ac778a8ae364` |
| `runs/A3_f0_s0/weights/last.pt` | `80191d50757b5501f52776077e9ce8b42893249219aa765b66e922ddeade259a` |
| `runs/A3_f1_s0/manifest.json` | `92cd108f92d02b9ba15b2724e4f9ae53d8055f27eb0b73c912229e2ee9700460` |
| `runs/A3_f1_s0/weights/last.pt` | `542ec06ad5a088bdd9edc271e57df6dfe456307518c9fbfc24e32ea3e330fa3f` |
| `runs/A3_f2_s0/manifest.json` | `db5dd08ce03db927b3587dafdab09bf0afc223e4ac932a9a7bdc233b8b0f3046` |
| `runs/A3_f2_s0/weights/last.pt` | `96368a5709110b80e27e88e920ead5864a9e493f860c2b2269566700f94c98bd` |
| `runs/A7_f0_s0/manifest.json` | `0389b6b5848c706f83f002e81fb39e75ea919503a384874ec511962d7d08d17b` |
| `runs/A7_f0_s0/weights/last.pt` | `caba7f8522724fc32ee5883b2464b7b5238d3d4b194b14cfb26e9e663ec584be` |
| `runs/A7_f1_s0/manifest.json` | `8beb5eedcae2e2c999e021118fb429c47920e368b72b170a63b5a1a870791fe5` |
| `runs/A7_f1_s0/weights/last.pt` | `be2539e9233bc77dd8e90404fbb3b414075c65c56412a90415dee80329c709a0` |
| `runs/A7_f2_s0/manifest.json` | `d7450a036c4d401e9fd530927192cbb0cc6da8197f92025253907aee5364a0ca` |
| `runs/A7_f2_s0/weights/last.pt` | `38b65451c7f5e7574bac2e9fa25714bd7e86b430eea3c2e253d8d0be6adfbbfd` |
