# GRAZ_BONE_LESION_FEWSHOT_AUG_PLAN.md — Master execution plan for Claude Code

**Project:** Few-shot generative augmentation for the rare "bone lesion" class in GRAZPEDWRI-DX
**Version:** v3 (after three design-review passes; see `docs/DESIGN_RATIONALE.md` §Iteration log)
**Budget:** ~40 human working hours over ~7 days; Colab Pro (100 compute units/month) + optional Kaggle (T4×2, ~30 GPU-h/week)
**Executor:** Claude Code (this file is written for you). Read `CLAUDE.md` first.

---

## 0. How to use this plan

- Work phase by phase (P0 → P12). Each phase lists **Goal, Inputs, Tasks, Outputs, Acceptance tests, Time/compute, Failure handling**.
- Every task has an ID (e.g., `P3.2`). Mention the ID in commit messages (`P3.2: registration-based placement`).
- Decision gates **G0–G5** (§7) require the human's go/no-go. Do not proceed past a gate without it.
- Things marked **[VERIFY]** are facts that may have changed since this plan was written (CLI flags, file layouts, licences). Check them with `--help`, the model card, or by inspecting files before relying on them.
- Things marked **[HUMAN]** must be done by Rohit. Put them in `docs/HUMAN_TASKS.md` as early as possible.
- Keep `docs/STATE.md` updated after every task.

---

## 1. Goal, research questions, success criteria

### 1.1 Primary question
Does few-shot diffusion inpainting of synthetic bone lesions (SD 1.5 inpainting + LoRA, trained only on ~30 real GRAZ lesions per fold) improve lesion-level detection compared with (a) real-only training, (b) oversampling real positives to the same number of lesion presentations, and (c) Poisson copy-paste of real lesions at the same sites — under leakage-free, patient-grouped evaluation?

### 1.2 Pre-registered hypotheses (full text in `PREREG.md`)
- **H1 (primary):** A3 (diffusion 4×) > A1 (oversampling, matched presentations).
- **H2 (primary):** A3 (diffusion 4×) > A2 (Poisson copy-paste 4×, same sites).
- **H3 (primary):** A3 (diffusion 4×) > A0 (real only).
- **H4 (secondary, dose):** sensitivity follows an inverted-U over synthetic:real ratio {1×, 4×, 10×} (A5, A3, A6).
- **H5 (secondary, fingerprint):** detectors trained with diffusion lesions fire more on empty-inpaint regions than on the same clean regions; adding paired empty-inpaint negatives (A7) removes this without reducing sensitivity.
- **H6 (secondary, mixing):** mixed CP+diffusion (A4) ≥ max(A2, A3).
- **H7 (secondary, B12 judge):** if the embedding judge passes its validation gate, judge-filtered diffusion (A8) > A3 (random subset of gate-passing samples at the same count).
- **Prediction (stated in advance):** |A3 − A2| < 5 pp sensitivity; with 45 pooled lesions the minimum detectable effect is ≈ 15–20 pp, so H2 is expected to be non-significant. That outcome is publishable.

### 1.3 Primary endpoint
Pooled out-of-fold (OOF), lesion-level sensitivity at fixed FP/image ∈ {0.01, 0.02, 0.05, 0.1}, averaged → **FROC-4 score**. Hit = prediction IoU ≥ 0.3 with the GT box **or** prediction centre inside the GT box. Thresholds chosen per fold. 95% CIs by fold-stratified paired patient-cluster bootstrap (B = 10,000, BCa). p-values by paired patient-level permutation (≥ 20,000 swaps; 100,000 if time). Holm correction over H1–H3.

### 1.4 Success criteria for the project (not for the hypotheses)
- **Minimum viable result (MVR):** arms A0, A1, A2, A3 × 3 folds × 1 seed; FROC-4 with CIs and permutation p; fingerprint control; memorisation report; 40+40 self-rated Turing test; image grid of all 45 real and 45 synthetic lesions. This alone answers the primary question.
- **Full result:** + A4–A8, plausibility suite (FRD, C2ST, TSTR), judge validation, ratio dose curve, write-up.

---

## 2. Locked design decisions (summary)

Rationale, evidence, and alternatives considered are in `docs/DESIGN_RATIONALE.md`. Do not change these without a gate decision.

| # | Decision | Value |
|---|---|---|
| D1 | Generator backbone | `stable-diffusion-v1-5/stable-diffusion-inpainting` (CreativeML OpenRAIL-M; community mirror of runwayml; ungated) **[VERIFY]** loads with diffusers |
| D2 | Adaptation | LoRA r=8 (alpha 16, dropout 0.1) on UNet attention + text-encoder q/k/v; rare token `sks`; lesion-weighted noise loss; no prior preservation (optional ablation only); trainer adapted from diffusers RealFill (`examples/research_projects/realfill/train_realfill.py`) |
| D3 | Local editing | Native-resolution crop (≈3× lesion box) → 512 → inpaint → back to crop size → feathered composite inside the mask only |
| D4 | Placement | Registration-based relocation of a real training-fold lesion's site into a same-projection host (ORB + RANSAC similarity), bone-overlap check calibrated on real lesions; polygon shape augmentation |
| D5 | Candidates & selection | N=4 candidates per site; mandatory gates G-change, G-contrast, G-box, G-bone, G-memorisation; choose one passing candidate **uniformly at random** (not best-scoring) |
| D6 | Baselines | A0 real only; A1 oversampling ×5 (matched presentations to 4× arms); A2 Poisson copy-paste 4× at the same sites as A3 |
| D7 | Primary synthetic arm | A3 = diffusion 4× (fixed in advance; no "best arm" selection) |
| D8 | Detector | Ultralytics YOLO11s (COCO-pretrained), single class, imgsz S ∈ {1024, 1280} decided at G0, 2,000 fixed negatives/fold, fixed epochs, `val=False`, use `last.pt` |
| D9 | CV | Patient-grouped, lesion-stratified 3-fold (StratifiedGroupKFold, seed searched for balance), frozen before training |
| D10 | Evaluation | Blind until analysis lock; FROC-4 primary; pooled AP50, image AUROC, per-fold AP secondary/descriptive |
| D11 | Plausibility | FRD v1 on masked crops with floors, patient-grouped C2ST, equal-count forced-choice Turing test, TSTR proxy; no FID realism claims |
| D12 | B12 judge | Image-embedding kNN contrast (lesion bank − normal bank) + copy ceiling; used only if it passes AUC gate; text only as the learned token |
| D13 | Compute | Colab L4 by default (best units per run); A100 not used; Kaggle T4×2 as overflow for YOLO runs |

---

## 3. Execution environment

### 3.1 Mode A (recommended): local Claude Code + Colab CLI + Drive

**[HUMAN] one-time setup (≈ 45 min):**
1. Local machine: macOS, Linux, or Windows with WSL2 (Ubuntu). Install Claude Code: `curl -fsSL https://claude.ai/install.sh | bash`, then `claude` and log in.
2. Install uv and the Colab CLI: `curl -LsSf https://astral.sh/uv/install.sh | sh` then `uv tool install google-colab-cli` (or `pip install google-colab-cli`). **[VERIFY]** `colab version`.
3. Authenticate the Colab CLI. The README describes OAuth2 by default and an ADC alternative (`gcloud auth application-default login` with the scopes listed in the README/SKILL, then `--auth adc`). Follow the current README exactly. Test with `colab whoami` (or `colab sessions`).
4. Confirm Colab Pro is active and check units: `colab usage`.
5. Google Drive: ensure ≥ 15 GB free in My Drive (cache ≈ 6–10 GB + artifacts ≈ 3–5 GB).
6. (Optional) Kaggle: create API token (`~/.kaggle/kaggle.json`, chmod 600), phone-verify account (needed for GPU).
7. Create a private GitHub repo `graz-lesion-aug` (optional but recommended for history) and clone locally.

**Per GPU session [HUMAN] (≈ 1 min):** after Claude Code runs `colab new -s graz --gpu L4`, run `colab drivemount -s graz` in your own terminal and complete the prompt. Tell Claude Code "mounted".

### 3.2 Mode B (fallback): Claude Code inside the Colab browser terminal
Use if the Colab CLI auth fails, you are on native Windows without WSL, or detached jobs do not survive the liveness test.
1. Open a new Colab notebook → Runtime → Change runtime type → L4 GPU.
2. Cell 1: `from google.colab import drive; drive.mount('/content/drive')`.
3. Open the Terminal (left toolbar). Run:
   ```bash
   curl -fsSL https://claude.ai/install.sh | bash && export PATH="$HOME/.local/bin:$PATH"
   cd /content/drive/MyDrive && git clone <your repo> graz-lesion-aug || true
   cd graz-lesion-aug && claude
   ```
   Log in via the URL it prints.
4. Use `configs/paths_modeB.yaml`. Long jobs: `nohup python -m gla.cli ... > logs/JOB.log 2>&1 &`. Keep the tab open; Colab Pro has no background execution (Pro+ only). Re-install Claude Code each new VM (it lives in `$HOME`, which is wiped).

### 3.3 Kaggle overflow lane (optional, for YOLO runs only)
- **Data:** upload the converted cache once as a private dataset: `scripts/kaggle/make_dataset.sh` → `kaggle datasets create -p kaggle_ds/` (tar shards + meta + lists; ≈ 6–10 GB). Later updates: `kaggle datasets version -p kaggle_ds/ -m "..."`.
- **Job:** `scripts/kaggle/push_job.sh ARM FOLD SEED` builds a folder with `run.py` (clones/installs repo from a code tarball inside the dataset or via pip from GitHub), `kernel-metadata.json` (`"kernel_type": "script"`, `"enable_gpu": true`, `"enable_internet": true`, `"is_private": true`, `"dataset_sources": ["<user>/graz-cache-<S>"]`, GPU type field **[VERIFY]** — community tooling uses a machine shape like `NvidiaTeslaT4` for T4×2) → `kaggle kernels push -p job_dir`.
- **Collect:** `kaggle kernels status`, then `kaggle kernels output <user>/<slug> -p out/` (weights + predictions parquet + manifest) → upload preds to Drive (or keep locally and sync).
- On T4×2: run one job with DDP (`device=[0,1]`) or two jobs (one per GPU); decide by the G1 timing test (Kaggle has only ~4 vCPUs, so data loading may bottleneck two concurrent jobs).

### 3.4 Compute budget (estimates; refined at G1)
Colab Pro: 100 units/month (rollover 90 days). Measured rates (March 2026, third-party, fluctuate): T4 ≈ 1.19 u/h, L4 ≈ 1.71 u/h, A100-40 ≈ 5.40 u/h. **[VERIFY]** with `colab usage`.

| Job | Count | Est. L4 time each | L4-hours | Units |
|---|---|---|---|---|
| Data download + conversion (CPU or L4 session) | 1 | 1.5 h | 1.5 | ~2.5 (or less on CPU) |
| Empty-inpaint + CP generation (base SD; CP is CPU) | 3 folds | 0.3 h | 1.0 | 1.7 |
| LoRA fold-0 pilot (1,600 steps) + two-stage config sweep (P6.5) | 1 | 2.0 h | 2.0 | 3.4 |
| LoRA folds 1–2 at the chosen step count | 2 | 0.5 h | 1.0 | 1.7 |
| Diffusion generation (600 sites × 4 candidates ≈ 2 s/candidate) + gates | 3 | 1.4 h | 4.2 | 7.2 |
| YOLO runs (9 arms × 3 folds × 1 seed) | 27 | ~1.0 h | 27 | 46 |
| Test-fold inference (27 runs × ~6.7k images) + fingerprint sets | 27 | 0.08 h | 2.2 | 3.8 |
| Embeddings, judge, FRD, C2ST | — | — | 1.5 | 2.6 |
| **Total** | | | **~41** | **~70** |

Headroom: ~30 units + Kaggle. If units run low, move YOLO runs A4–A8 to Kaggle first. Generation speed-ups if needed (measure first): PyTorch SDPA attention (default in recent diffusers), `torch.compile` on the UNet, fewer candidates per site (3) if the site pass rate ≥ 0.6. Do **not** switch to a distilled/LCM sampler for the final pools (it would change the output distribution after G2).

### 3.5 Remote job protocol
See `CLAUDE.md` §4. Implement `scripts/remote/*.sh` in P0. Every long command must be resumable:
- LoRA trainer: `accelerator.save_state` every 200 steps to Drive; on start, resume from latest.
- Generation: per-site output files + `index.jsonl`; skip sites with existing outputs.
- YOLO: `save_period=10`; on start, if `runs/.../weights/last.pt` exists and `DONE` missing → `YOLO(last).train(resume=True)`.
- Prediction: skip if parquet exists with matching manifest hash.

---

## 4. Repository and configuration

Create the layout in `CLAUDE.md` §5. Key configs (create exactly; values may be adjusted only at gates):

### 4.1 `configs/default.yaml`
```yaml
project: graz-lesion-aug
global_seed: 20261209
paths: ${oc.env:GLA_PATHS,configs/paths_modeA.yaml}   # loaded and merged by gla.utils.io

data:
  figshare_article: 14825193
  files:                       # [VERIFY] via https://api.figshare.com/v2/articles/14825193
    dataset_csv: {url: https://ndownloader.figshare.com/files/35026432, bytes: 1850724}
    folder_structure: {url: https://ndownloader.figshare.com/files/34268819, bytes: 26304897}
    images_part1: {url: https://ndownloader.figshare.com/files/34268828, bytes: 4046496654}
    images_part2: {url: https://ndownloader.figshare.com/files/34268849, bytes: 4122307169}
    images_part3: {url: https://ndownloader.figshare.com/files/34268864, bytes: 3851047067}
    images_part4: {url: https://ndownloader.figshare.com/files/34268891, bytes: 4207646096}
  target_class: bonelesion
  window_percentiles: [0.5, 99.5]   # 16-bit -> 8-bit linear window per image
  cache_long_side: 1024             # S; G0 may change to 1280
  native8_scope: lesion_and_hosts   # native-res 8-bit copies only for lesion images + host pools

splits:
  n_folds: 3
  seed_search: 1000
  negatives_per_fold: 2000
  host_pool_per_fold: 1500
  val_dummy_size: 50

masks:
  clahe_clip: 2.0
  clahe_tile: 8
  multiotsu_classes: 3
  close_radius_frac: 0.005          # of long side
  bone_overlap_quantile: 0.10       # tau_bone = max(0.5, P10 of real-lesion overlaps)

placement:
  reg_long_side: 512
  orb_features: 3000
  lowe_ratio: 0.75
  ransac_reproj: 5.0
  min_inliers: 25
  scale_range: [0.75, 1.33]
  max_rot_deg: 20
  jitter_frac: 0.03
  max_jitter_tries: 5
  shape_aug: {scale: [0.85, 1.15], rot_deg: 15, elastic_alpha_frac: 0.15, elastic_sigma_frac: 0.25, flip_p: 0.5}
  area_bounds_quantiles: [0.05, 0.95]
  sites_per_fold: 600

generator:
  model_id: stable-diffusion-v1-5/stable-diffusion-inpainting
  token: sks
  prompt: "a radiograph of sks bone lesion"
  resolution: 512
  crop_factor: 3.0
  crop_min_native: 128
  crop_max_native: 1024
  lora: {rank: 8, alpha: 16, dropout: 0.1,
         unet_targets: [to_q, to_k, to_v, to_out.0],
         te_targets: [q_proj, k_proj, v_proj]}
  lr_unet: 2.0e-4
  lr_te: 4.0e-5
  warmup_steps: 100
  batch_size: 8                   # L4 with gradient checkpointing; T4 -> 4 with grad_accum 2
  mixed_precision: bf16           # L4/A100; fp16 on T4
  max_steps_pilot: 1600
  checkpoint_steps: [400, 800, 1200, 1600]
  chosen_steps: null              # set at gate G2 from the fold-0 pilot; then fixed for all folds
  mask_mix: {lesion_polygon: 0.6, random_rects: 0.3, full: 0.1}
  lesion_loss_weight: 2.0         # w = 1 + lambda * M_lesion
  augment: {hflip: true, rot_deg: 10, scale: [0.9, 1.1], translate_frac: 0.1, gamma: [0.9, 1.1]}
  inference:
    scheduler: dpmsolver++
    steps: 30
    guidance_pilot: [3.0, 5.0, 7.5]
    strength_pilot: [0.85, 1.0]
    prompt_sigma_pilot: [0.0, 0.5]
    pilot: {stage1_sites: 30, stage2_extra_sites: 10, stage2_top_k: 2, candidates: 4}
    guidance: null                # set at G2
    strength: null                # set at G2
    prompt_sigma: null            # set at G2
    candidates_per_site: 4
    mask_dilate_px_native: 3
    feather_sigma_px_native: 2.0

gates:
  change_delta: 5                 # 8-bit levels
  change_ratio_min: 0.15
  contrast_quantiles: [0.05, 0.95]
  box_iou_min: 0.5
  memo_encoder_primary: sscd_disc_mixup
  memo_encoder_secondary: dinov2_base
  memo_aug_copies: 20
  memo_tauA_quantile: 0.05        # of sim(real, aug(real)) -> catches near-copies
  memo_tauB_quantile: 0.99        # of cross-patient real-real NN similarity
  memo_max_reject_rate: 0.5       # above this -> reduce LoRA steps (G3), do NOT relax thresholds

detector:
  model: yolo11s.pt
  epochs: 60                      # G1 may lower to 50 (decided from timing only)
  batch: 16                       # L4; T4 -> 8
  workers: 8
  cache: ram
  val: false
  amp: true
  hyp: {hsv_h: 0.0, hsv_s: 0.0, hsv_v: 0.3, degrees: 0.0, translate: 0.1, scale: 0.5,
        fliplr: 0.5, mosaic: 1.0, close_mosaic: 10, mixup: 0.0, copy_paste: 0.0}
  save_period: 10
  predict: {conf: 0.001, iou: 0.6, max_det: 30, half: true}

eval:
  hit_iou: 0.3
  centre_hit: true
  fp_targets_primary: [0.01, 0.02, 0.05, 0.1]
  fp_targets_curve: [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
  bootstrap_B: 10000
  jackknife_groups: 50
  permutations: 20000
  primary_contrasts: [[A3, A1], [A3, A2], [A3, A0]]
```

### 4.2 `configs/arms.yaml`
```yaml
# lesion presentations per fold assume ~30 real training lesions (P = positive images listed once)
A0: {name: real_only,       real_repeat: 1, synth: []}
A1: {name: oversample_x5,   real_repeat: 5, synth: []}
A2: {name: poisson_cp_4x,   real_repeat: 1, synth: [{source: cp,   ratio: 4, sites: first}]}
A3: {name: diffusion_4x,    real_repeat: 1, synth: [{source: diff, ratio: 4, sites: first}]}   # PRIMARY
A4: {name: mixed_4x,        real_repeat: 1, synth: [{source: cp, ratio: 2, sites: first_half}, {source: diff, ratio: 2, sites: second_half}]}
A5: {name: diffusion_1x,    real_repeat: 1, synth: [{source: diff, ratio: 1, sites: first}]}
A6: {name: diffusion_10x,   real_repeat: 1, synth: [{source: diff, ratio: 10, sites: first}]}
A7: {name: diffusion_4x_hn, real_repeat: 1, synth: [{source: diff, ratio: 4, sites: first}, {source: empty, ratio: 4, sites: first, as_negative: true}]}
A8: {name: diffusion_4x_judge, real_repeat: 1, synth: [{source: diff_judge, ratio: 4, sites: judge_accepted}], requires_gate: G4}
A9: {name: oversample_x5_cp_4x, real_repeat: 5, synth: [{source: cp, ratio: 4, sites: first}], optional: true}   # Ghiasi-style RFS+CP, exploratory
priority: [A0, A1, A2, A3, A7, A5, A6, A4, A8, A9]
mvr: [A0, A1, A2, A3]
```
**Site semantics (paired + nested design).** "ratio" is relative to n_real = number of real training-fold lesion annotations. The master ordering is `diff_order` = diffusion-accepted sites in the fold's fixed random `site_order`. "sites: first" = the first `ratio × n_real` sites of `diff_order`, so diffusion arms are **nested** (1× ⊂ 4× ⊂ 10×). CP and empty-inpaint candidates are generated for all 600 sites up front (P4); an arm with `source: cp` or `source: empty` takes the **same** sites as its diffusion counterpart (paired design). If a CP/empty candidate failed its gates at a site, substitute the next site in `diff_order` whose CP/empty candidate passed and log the number of substitutions (expected ≈ 0, because CP copies real pixels). "first_half"/"second_half" = sites 1…2n and 2n+1…4n of `diff_order`.

---

## 5. Phases

### P0 — Bootstrap repository, environment, remote protocol (Day 1; human 2 h; GPU ~0.2 h)

**Goal:** working repo, tested remote protocol, pinned environment, budget ledger.

Tasks:
- **P0.1** Create the repo layout (`CLAUDE.md` §5), `pyproject.toml` (package `gla`, `src` layout), `Makefile` targets: `test`, `smoke`, `lint`, `lock` (analysis lock), `state`.
- **P0.2** `env/requirements.in`:
  ```
  diffusers>=0.30  transformers  accelerate  peft  safetensors  huggingface_hub
  ultralytics  opencv-python-headless  scikit-image  scikit-learn  scipy
  pandas  pyarrow  omegaconf  typer  rich  tqdm  pyyaml  matplotlib
  bitsandbytes            # optional (8-bit Adam); skip if install fails
  ```
  pyradiomics must be installed from GitHub **before** frd-score (PyPI pyradiomics is broken on Python ≥ 3.10): `pip install git+https://github.com/AIM-Harvard/pyradiomics.git@master && pip install frd-score` — do this only in the P10 environment step to keep the main env lean.
  Do **not** reinstall torch (use Colab's). After the first successful install on the VM: `pip freeze > env/requirements.lock.txt` (exclude torch/torchvision/nvidia-*), commit it, and use it for all later sessions.
- **P0.3** `scripts/remote/setup_vm.sh`: checks GPU (`nvidia-smi`), Python version, Drive mount present (`test -d /content/drive/MyDrive`) — if absent, print "ASK HUMAN: colab drivemount -s <name>" and exit 2; installs lock file; creates Drive dirs; downloads `yolo11s.pt` and SSCD torchscript into `$DRIVE/artifacts/weights/` if missing; pre-downloads the SD model into the HF cache on Drive (`HF_HOME=$DRIVE/hf_cache`) to avoid re-downloading each session.
- **P0.4** `scripts/remote/{push_code,launch,poll,fetch}.sh` as described in `CLAUDE.md` §4. `launch.sh` must refuse to launch if `make test` fails locally or the tree is dirty (unless `--smoke`).
- **P0.5** `gla.utils.manifest`, `gla.utils.budget` (append rows to `results/budget.csv` via `colab usage` output parsing; if parsing fails, record raw text).
- **P0.6** **Liveness test:** `colab new -s graz --gpu L4` → [HUMAN] drivemount → `push_code.sh` → `launch.sh graz liveness "python -m gla.cli sleep-test --minutes 100 --heartbeat 60"` (writes a heartbeat line every 60 s to Drive). Poll every 15 min. Pass = heartbeat continuous for ≥ 90 min. Then `colab stop`. Record result in `docs/STATE.md`. If it fails → use Mode B for jobs > 1 h, or Kaggle for YOLO.
- **P0.7** Vendor Google's colab-operator skill into `.claude/skills/colab-operator/` (fetch from the CLI repo). Vendor `train_realfill.py` from diffusers `examples/research_projects/realfill/` into `src/gla/gen/train_lesion_lora.py` (keep Apache-2.0 header) — modifications happen in P6.
- **P0.8** Write `docs/HUMAN_TASKS.md` with all [HUMAN] items in this plan and their latest-by times.

Acceptance: `make test` passes (initially trivial tests); liveness result recorded; lock file committed; `docs/STATE.md` exists.

---

### P1 — Data acquisition, conversion, audit (Day 1; human 2 h; CPU/GPU session ~1.5 h) → **Gate G0**

**Goal:** a clean, documented dataset with lesion polygons, metadata, and an 8-bit cache at S.

Tasks:
- **P1.1 Download** (`gla data download`): on the VM, download the six figshare files with `aria2c -x 8 -s 8` (install via apt if missing) or `wget -c`, into `/content/raw/`. Verify byte sizes against `configs/default.yaml`. Unzip image parts in parallel to `/content/raw/images/`. Do **not** store raw zips on Drive (16 GB).
- **P1.2 Inspect structure** before writing parsers: list `folder_structure.zip` contents; print `yolov5/meta.yaml`; print one `supervisely/**/ann/*.json`; print `dataset.csv` header and 5 rows. Save to `reports/00_structure.txt`. **[VERIFY]** Expected (from Nagy et al., Sci Data 2022): `dataset.csv`, `images/` (16-bit PNG), `supervisely/` (meta.json + JSON annotations, polygons for bonelesion), `pascalvoc/`, `yolov5/` (TXT labels + `meta.yaml` with class mapping). Filename convention: `PPPP_HHHHHHHHHH_SS_WRI-<L|R><projection>_<F|M><age>.png`, e.g. `4229_0020600143_02_WRI-L1_F010.png` (patient id first 4 digits).
- **P1.3 Parse annotations** (`gla.data.annotations`):
  - `images.parquet`: `filestem, patient_id` (from csv; cross-check with filename), `study, laterality, projection, sex, age`, csv tags (e.g., cast, metal, osteopenia, diagnosis_uncertain — use actual column names), `H, W` (native), `dtype/bitdepth`, counts per class.
  - `lesions.parquet`: one row per bonelesion object: `lesion_id, filestem, patient_id, polygon_native (list of [x,y])`, `bbox_poly_native`, matched `bbox_yolo_native` (from yolov5 labels for the bonelesion class index read from meta.yaml — do **not** assume the index), `iou_poly_yolo`, `area_native`, `projection, laterality`.
  - Assert: 45 bonelesion objects in 42 images (Nagy Table 1). If not, report the discrepancy at G0.
  - Ground truth for evaluation = YOLO boxes of class bonelesion (comparable with the literature). Polygons = masks for generation/CP/plausibility. If `iou_poly_yolo < 0.9` for any lesion, list it at G0.
- **P1.4 Audit report** (`gla data audit` → `reports/01_audit.md` + figures):
  - Lesion annotations per patient, per study; number of **lesion-bearing patients** (= effective clusters); AP/lateral pairs of the same lesion (same patient+study).
  - Lesion box sizes (native px and at S=1024/1280), aspect ratios; projections; laterality; age distribution; tags on lesion images (cast/metal).
  - Montage `reports/figs/all_lesions.png`: every lesion crop (3× box, native, percentile-windowed) with polygon outline + id + patient + projection. **[HUMAN]** look at all 45; note obviously mislabelled/odd ones in `docs/HUMAN_NOTES.md` (do not delete any; label noise is a reported limitation).
  - Native image size distribution; check intensity orientation (bone bright) on 100 random thumbnails (flag outliers by comparing mean of the central forearm region vs. border).
- **P1.5 Conversion** (`gla data convert`):
  - `to8bit(img16)`: `lo,hi = percentile(img, [0.5, 99.5])`; `out = clip((img-lo)/(hi-lo),0,1)*255` → uint8. Applied identically to every image (real, hosts, and later composites are made from 8-bit native images, so they pass through the same function).
  - **Cache at S**: resize long side to S with `cv2.INTER_AREA`, save 8-bit grayscale PNG to `cache/img_S/{filestem}.png`; scale labels (YOLO txt for class bonelesion only → class 0) to `cache/labels_S/`. Store `scale = S / max(H,W)` per image.
  - **Native 8-bit** copies (`cache/native8/`): only for lesion images and the host pools (P2.3) — generation and CP work at native resolution.
  - Pack `cache/img_S` into ~10 tar shards on Drive (`$DRIVE/cache/img_S_shard_XX.tar`) + `meta/*.parquet`. Session start = untar shards to `/content/cache` (local SSD; much faster than reading thousands of files over the Drive mount).
- **P1.6 Unit tests:** filename parser; polygon → mask rasterisation vs. bbox; label scaling round-trip; 8-bit conversion monotone; YOLO label format.

**Gate G0 (human):** decide (a) **S**: if the median lesion short side at 1024 < 20 px → S = 1280, else 1024; (b) whether any lesion is excluded (default: none); (c) confirm lesion-bearing patient count and that 3-fold CV is sensible (if < 12 lesion-bearing patients, still 3-fold; flag low power); (d) confirm host-pool filters (P2.3).

---

### P2 — Splits, lists, pre-registration freeze (Day 1; human 1 h; CPU)

- **P2.1 Fold search** (`gla data splits`): `StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=s)` on all images with `groups=patient_id`, `y = has_bonelesion`. For `s in range(1000)`, score = max−min of lesion annotations per fold + max−min of lesion-bearing patients per fold + 0.001·(max−min images per fold). Choose the minimum score (ties → smallest s). Save `cache/splits/folds.json` (patient lists per fold, chosen seed, per-fold counts, SHA256 of each list).
- **P2.2 Integrity tests:** no patient in two folds; every image of a patient in one fold; every lesion's images in one fold; counts sum to totals.
- **P2.3 Per-fold lists** (fold f = test; other folds = train):
  - `pos_train_f.txt`: training images with ≥ 1 bonelesion.
  - `neg_train_f.txt`: 2,000 random training images with 0 bonelesion (seeded by `(global_seed, f, "neg")`). Keep realistic negatives (other findings allowed), but exclude images tagged diagnosis_uncertain to avoid hidden positives.
  - `host_pool_f.txt`: 1,500 random training images, **disjoint from `neg_train_f`**, with 0 bonelesion and 0 boneanomaly, not tagged cast/metal/diagnosis_uncertain (use actual csv columns; also exclude images with any `metal` or `foreignbody` box). Host projection mix should cover the lesions' projections.
  - `test_f.txt`: all images of fold-f patients.
  - `val_dummy_f.txt`: 50 images from `neg_train_f` (Ultralytics requires a val path even with `val=False`).
  - `inner_f0`: for the fold-0 adequacy pilot only — split fold-0 training patients 80/20 (patient-grouped, lesion-stratified) into `inner_train`/`inner_val`.
- **P2.4 Freeze PREREG:** fill the counts into `PREREG.md` §3, commit, `git tag prereg-v1`, push. **[HUMAN]** read and approve PREREG before the tag.

---

### P3 — Bone masks, placement, shapes (Day 1–2; human 1 h; CPU)

- **P3.1 Bone mask** (`gla.masks.bone.bone_mask(img8_native) -> bool[H,W]`):
  1. Downscale to long side 1024 for speed; CLAHE(clip 2.0, tile 8×8); Gaussian blur σ=1.5.
  2. `skimage.filters.threshold_multiotsu(classes=3)`; bone = top class.
  3. Morphological closing (disk radius = 0.005 × long side), `binary_fill_holes`, remove components < 1% of the image; upsample mask to native (nearest).
  4. **Calibrate on real lesions (training folds only, per fold):** overlap_i = |filled polygon_i ∩ bone| / |polygon_i|. τ_bone,f = max(0.5, P10 of overlaps). If the median overlap < 0.7, try `classes=4` with the top two classes and keep the variant with the higher median; log the choice. Lucent lesions may fall outside the top class; hole filling usually recovers them.
  5. Save per-fold `tau_bone` and a 4×4 QA grid of masks (6 lesion images + 10 hosts) → `reports/figs/bone_masks_f{f}.png`.
- **P3.2 Registration-based placement** (`gla.masks.placement.place(source_lesion, host_img, host_meta, rng) -> Placement | None`). Inspired by MAGIC's context-aware mask alignment (keypoint correspondence), adapted to radiographs:
  1. Laterality: if host laterality ≠ source laterality, mirror the **source** image and polygon horizontally.
  2. Projection must match (source projection code == host projection code); otherwise return None.
  3. Downscale both to long side 512; CLAHE; ORB(3000) keypoints; BFMatcher(Hamming) kNN k=2; Lowe ratio 0.75; `cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=5)`.
  4. Accept if inliers ≥ 25, scale ∈ [0.75, 1.33], |rotation| ≤ 20°. Else None.
  5. Map the source polygon (native coords → 512 → transform → host 512 → host native). Apply shape augmentation (P3.3). Translate by jitter ~ N(0, 0.03 × host bone-mask bbox width) and retry up to 5 times until: polygon fully inside the image with ≥ 8 px margin (crop windows that extend beyond the border are reflect-padded at inference; the padding lies outside the mask and is discarded by the composite); bone overlap ≥ τ_bone,f; polygon area within [P5, P95] of training-fold lesion areas (after accounting for scale).
  6. Return `Placement(site_id, fold, host, source_lesion_id, polygon_native, centroid, transform (scale, rot, tx, ty, mirrored), inliers, overlap)`.
  - **Fallback** if the acceptance rate over hosts < 20%: place by normalised coordinates — compute each real lesion centroid's (u, v) relative to the bone-mask bounding box of its image (per projection), fit a Gaussian KDE (scipy) over training-fold (u, v), sample (u, v) for the host, then apply the same checks. Log which method produced each site.
- **P3.3 Shape augmentation** (`gla.masks.shapes.augment_polygon(poly, rng)`): random scale U(0.85, 1.15), rotation U(−15°, 15°) about the centroid, mirror with p=0.5, elastic jitter (rasterise → `elastic_transform` with alpha = 0.15 × equivalent diameter, sigma = 0.25 × equivalent diameter → largest contour → simplify). Reject shapes with solidity < 0.7 (keeps lesions compact) — compute the solidity distribution on real lesions first and use its P5 if lower.
- **P3.4 Site generation** (`gla masks sites --fold f`): iterate over a fixed random order of host-pool images; cycle source lesions in round-robin (so each real lesion contributes ~equally); produce 600 accepted sites per fold → `artifacts/sites/f{f}/sites.parquet` with a fixed random `site_order`. Sites are shared by CP, diffusion, and empty-inpaint (paired design).
- **P3.5 QA:** `reports/figs/placements_f{f}.png` — 24 random sites drawn on hosts with the source lesion thumbnail alongside. Placement acceptance rate, method mix, overlap histogram → `reports/03_placement.md`.

Acceptance: all three folds have 600 sites; ≥ 80% of sites by registration (else note); human glance at the QA figure (part of G2 review if not earlier).

---

### P4 — Copy-paste and empty-inpaint pools (Day 2; human 0.5 h; CPU + L4 ~0.3 h/fold)

- **P4.1 Poisson copy-paste** (`gla.gen.poisson_cp.make_cp(site) -> Candidate`):
  1. Source patch: native crop around the source lesion with side = 2× box; source mask = polygon dilated by 4 px (native), with only the **similarity** transform of the site applied (rotation/scale/mirror via `cv2.warpAffine`; no elastic — real pixels cannot follow an elastic shape; document this).
  2. `cv2.seamlessClone(src_rgb, host_rgb, mask255, center, cv2.NORMAL_CLONE)` on 3-channel replicas; convert back to gray (take channel 0). Ensure the mask's bounding rect is fully inside the host with ≥ 2 px margin (else shift inward or skip).
  3. Also produce a **hard-paste** variant (alpha composite, no blending) — used only as an artefact class for judge validation (P9), never as a training arm.
  4. Run the gates (P7.3) except memorisation (CP is a copy by design). Label box = recomputed from the difference map.
- **P4.2 Empty inpaint** (`gla.gen.empty_inpaint`): base SD 1.5 inpainting pipeline (**no LoRA**), prompt `""`, `guidance_scale=1.0`, same crop/mask/feather procedure as diffusion (P7), same sites → normal-bone fill with the inpainting/VAE texture but no lesion. Compute the contrast statistic (P7.3 G2); keep fills whose contrast is ≤ the median real-lesion contrast (i.e., not lesion-like); log the rest. Used for: (a) A7 paired hard negatives (training-fold sites), (b) the fingerprint evaluation set — additionally generate 150 empty inpaints on **test-fold** hosts per fold (base model only, so no training-fold information is involved; hosts sampled from test-fold negatives with the same filters; placements by the same registration procedure from **training-fold** source lesions into test-fold hosts, so no test-fold lesion information is used).
- **P4.3** Downscale composites with the same `INTER_AREA` resize to S; write images + YOLO labels (CP/diffusion: one class-0 box; empty: empty label file) to `artifacts/synth/f{f}/{cp,empty}/`.

Acceptance: CP pool ≥ 330 gate-passing sites/fold (enough for A2, A4, A9); empty pool ≥ 330/fold + 150 test-fold fingerprint pairs/fold.

---

### P5 — Detector harness, timing, adequacy pilot, baselines (Day 2; human 1.5 h; L4/Kaggle) → **Gate G1**

- **P5.1 Arm builder** (`gla det build-arm --arm A1 --fold f`): materialise a run folder on local SSD:
  ```
  /content/work/arms/{arm}/f{f}/images/  (symlinks)   labels/  (txt)
  /content/work/arms/{arm}/f{f}/train.txt  val.txt  data.yaml
  ```
  - Repetition (oversampling) is done by **distinct symlink names** (`<stem>__r2.png` + matching label file), not by repeating paths in `train.txt` (avoids any de-duplication inside the loader).
  - Synthetic images use names `syn_{source}_{site_id}.png`; empty negatives `emp_{site_id}.png` with empty label files.
  - `data.yaml`: `path`, `train: train.txt`, `val: val.txt`, `nc: 1`, `names: ['bonelesion']`.
  - Manifest with SHA256 of `train.txt` and of each source list. `assert_no_leak(f, patients_in_train)`.
- **P5.2 Trainer** (`gla det train --arm A --fold f --seed s`): Ultralytics `YOLO('yolo11s.pt').train(data=..., imgsz=S, epochs=E, batch=16, workers=8, cache='ram', val=False, plots=False, seed=s, deterministic=False, amp=True, project=$DRIVE/runs, name=f'{A}_f{f}_s{s}', exist_ok=True, save_period=10, **hyp)`. Resume logic per §3.5. After training: write `DONE`, manifest (incl. epochs completed, final train losses, wall time).
  - **[VERIFY]** `val=False` still trains and saves `last.pt`; if the version still runs a final validation, it uses the tiny dummy val (harmless).
  - Grayscale PNGs are loaded as 3-channel by OpenCV in Ultralytics (replicated) — confirm on one batch (`check: images.shape[1]==3`).
- **P5.3 Predictor** (`gla det predict --arm A --fold f --seed s --set test|fp_empty|fp_clean`): `model.predict(source=list, imgsz=S, conf=0.001, iou=0.6, max_det=30, half=True, stream=True)` → parquet `preds/{A}_f{f}_s{s}_{set}.parquet` with `filestem, patient_id, x1,y1,x2,y2 (S coords), conf`. Writing test predictions is allowed; **computing test metrics is not, until the lock**.
- **P5.4 Timing + adequacy pilot (fold 0 inner split only):** build inner lists exactly like P2.3 but restricted to `inner_train` patients (positives ×5, 2,000 negatives or all available), then train A1 on them (fold-0 training patients only) for E epochs at S on L4; record seconds/epoch, GPU memory, dataloader stalls (GPU util < 70% means CPU-bound). Predict on `inner_val`; compute lesion sensitivity at 0.1 and 0.5 FP/image (inner_val only — not the test fold). Adequacy = at least one inner_val lesion detected at 0.5 FP/image **or** a clear explanation (e.g., inner_val has 3 lesions). This catches bugs (wrong labels, wrong class index, inverted images) without touching test data.
- **P5.5 Kaggle timing (optional):** the same A1 inner job on Kaggle T4×2 (DDP) to calibrate the overflow lane.

**Gate G1 (human):** given measured time t per run (L4):
- t ≤ 75 min → keep E=60, 2,000 negatives.
- 75 < t ≤ 120 → E=50 and 1,500 negatives (all arms, fixed now).
- t > 120 → additionally S=896 or tile training (unlikely; discuss).
- If CPU-bound: `cache='ram'`, `workers` = number of vCPUs; consider `rect=False` (default) and verify image decode is not the bottleneck.
- Adequacy failed → debug (labels, class index, scaling) before any further GPU spend.
Then launch A0 and A1 for folds 0–2 (seed 0) — on Kaggle if available, else Colab queue. These do not depend on the generator.

---

### P6 — Few-shot LoRA generator (Day 2–3; human 2 h; L4 ~2 h) → **Gate G2**

**Base code:** `src/gla/gen/train_lesion_lora.py`, adapted from diffusers `examples/research_projects/realfill/train_realfill.py` (Apache-2.0; uses `StableDiffusionInpaintPipeline`, `UNet2DConditionModel`, peft `LoraConfig/get_peft_model`, `accelerate`; asserts epsilon prediction — SD 1.5 inpainting is epsilon; minimum diffusers 0.20.1). RealFill already implements: 9-channel inpainting input (noisy latents 4 + mask 1 + masked-image latents 4), masked-image conditioning `image * (mask < 0.5)`, per-pixel loss weighting, LoRA on UNet and text encoder, `accelerator.save_state` checkpoints.

**Modifications (record in the file header):**
- **P6.1 Dataset `LesionCropDataset(fold)`:** items = training-fold lesion annotations (~30). For each item at each step:
  - Native crop centred on the lesion centroid + random translation (±10% of crop side), side = clip(3 × max(box w, h), 128, 1024) native px; pad with reflect if at an image border.
  - Augment (identically to image and masks): hflip p=0.5, rotation U(−10°, 10°), scale U(0.9, 1.1), gamma U(0.9, 1.1). Resize to 512 (bicubic for image, nearest for masks). Gray → RGB (replicate).
  - `M_lesion` = rasterised polygon (dilated by U(2, 8) px at 512, mild elastic jitter).
  - Training mask (choose by `mask_mix`): 0.6 → `M_lesion`; 0.3 → RealFill `make_mask` random rectangles; 0.1 → full mask.
  - Loss weight map `w = 1 + λ·M_lesion` (λ = 2.0), downsampled to 64×64 (area). Loss = mean(w · (ε̂ − ε)²) / mean(w).
  - Prompt: `"a radiograph of sks bone lesion"` (single prompt; 10% caption dropout to `""` so CFG has a learned unconditional branch).
- **P6.2 LoRA config:** UNet targets `to_q, to_k, to_v, to_out.0` (rank 8, alpha 16, dropout 0.1); text encoder `q_proj, k_proj, v_proj` (rank 8). LR 2e-4 (UNet) / 4e-5 (TE), constant with 100 warm-up steps, AdamW (8-bit if bitsandbytes works), grad clip 1.0, batch 8 (L4, bf16, gradient checkpointing, SDPA attention). T4 fallback: fp16, batch 4, grad accumulation 2.
- **P6.3 Saving:** save **only the peft adapters** (`unet_lora/`, `te_lora/`) at each `checkpoint_steps` to `$DRIVE/artifacts/lora/f{f}/step{n}/` + `accelerator.save_state` for resume; do **not** merge-and-save full pipelines (saves ~2 GB per fold). At each checkpoint render a fixed preview grid: 8 held-out *masks* (training-fold lesion masks placed on 8 fixed training-fold host sites) × 2 seeds.
- **P6.4 Inference module** (`gla.gen.infer_inpaint`): `StableDiffusionInpaintPipeline.from_pretrained(model_id, torch_dtype=float16, safety_checker=None, requires_safety_checker=False)` (**disable the safety checker** — it can return black images on radiographs); load adapters with `PeftModel.from_pretrained` on `pipe.unet` and `pipe.text_encoder`, then `merge_and_unload()`; `DPMSolverMultistepScheduler` (dpmsolver++), 30 steps; `num_images_per_prompt=4`; seeds recorded per candidate.
  - **Prompt perturbation** (MAGIC-style, optional via σ): `prompt_embeds = pipe.encode_prompt(...)`; at the token positions of `sks` add `σ · std(prompt_embeds) · N(0, I)` independently per candidate; pass `prompt_embeds`/`negative_prompt_embeds` explicitly.
  - Mask = site polygon at native res, dilated 3 px; crop window = clip(3 × polygon bbox, 128, 1024) centred on the centroid; resize crop and mask to 512; run; output RGB → gray (mean of channels); resize back to crop size (`INTER_AREA` when downsizing, `INTER_CUBIC` when upsizing).
  - **Composite** (`gla.gen.composite`): `alpha = GaussianBlur(dilate(mask, 2 px), σ=2 px)`, clipped to `dilate(mask, 6 px)`; `out = alpha·gen + (1−alpha)·host` on the native host; pixels outside `dilate(mask, 6 px)` are exactly the host (assert).
- **P6.5 Fold-0 pilot (G2 input), two stages to save GPU time:** train fold 0 to 1,600 steps (checkpoints 400/800/1200/1600; ≈ 50 min on L4).
  - **Stage 1** (12 configs, ≈ 30 min): checkpoint {400, 800, 1200, 1600} × guidance {3, 5, 7.5}, with strength 1.0 and σ = 0; **30 training-fold sites** × 4 candidates each.
  - **Stage 2** (8 configs, ≈ 20 min): the best 2 Stage-1 configs × strength {0.85, 1.0} × σ {0, 0.5}; the same 30 sites + 10 new ones.
  - For every config run the gates (P7.3) including memorisation against fold-0 training lesions; compute site pass rate, per-gate pass rates, memorisation reject rate, mean contrast, and diversity (mean pairwise SSCD distance among accepted crops). Render a 6×8 grid for each of the top 3 configs.
  - **All pilot signals are training-fold only** (no test-fold data). This is allowed by PREREG.
- **Selection rule (pre-registered):** among configs with memorisation reject rate ≤ 0.3 and site pass rate ≥ 0.3, choose the one with the highest site pass rate × diversity; ties → fewer steps, then lower guidance. If none qualifies → G2 failure handling.

**Gate G2 (human, critical):** review grids (do lesions look like plausible lucent/sclerotic bone lesions? anything obviously wrong: colour tint, seams, lesions outside bone, empty fills, copies of training lesions?) and the selection table. Decide GO with the selected config (written into `generator.chosen_steps/guidance/strength/prompt_sigma`), or apply failure handling:
- Faint/empty fills (low change ratio) → higher guidance, strength 1.0, raise λ to 4, or try the **noise-filled conditioning** variant (replace masked-image pixels inside the mask by Gaussian noise during training and inference; PCaPaint's remedy for "healthy reconstruction") — retrain fold 0 (~35 min).
- Memorisation > 0.3 at all checkpoints → fewer steps (200), stronger augmentation, LoRA rank 4.
- Lesions placed but visually implausible across the board → **Fallback F1** (PLAN §13): continue with CP/oversampling benchmark + erase-lesion counterfactual study.
After GO: train folds 1 and 2 with the chosen steps (no further tuning).

---

### P7 — Diffusion generation, gates, memorisation (Day 3; human 1.5 h; L4 ~2.7 h) → **Gate G3**

- **P7.1 Generate** (`gla gen diffuse --fold f`): for each of the 600 sites (in `site_order`), 4 candidates with the chosen config. Store each candidate crop (512 and native-crop size) + composite only for accepted candidates. `index.jsonl` per candidate: site_id, seed, config hash, gate values.
- **P7.2 Memorisation banks** (`gla filters memo-bank --fold f`): training-fold real lesion crops (box + 50% margin each side), plus horizontal flips. Encoders: SSCD `sscd_disc_mixup` torchscript (download `https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt`; preprocessing: RGB, resize to 320×320, ImageNet mean/std; 512-d L2-normalised; MIT licence) and DINOv2-base (`facebook/dinov2-base` via transformers; CLS/pooler output; L2-normalised).
  - τ_A (per encoder, per fold) = 5th percentile of sim(real_i, aug_k(real_i)) over 20 augmentations per lesion (rotation ±10°, scale ±10%, gamma ±10%, blur σ ≤ 1, translation ±5%).
  - τ_B = 99th percentile of the nearest-neighbour similarity between real lesions of **different patients** (within the training fold).
  - Reject a diffusion candidate if `max_sim_SSCD ≥ min(τ_A, τ_B)`. DINOv2 similarity is logged (secondary) and reported, not used to reject.
- **P7.3 Gates** (`gla.filters.gates`; applied on the native composite; thresholds calibrated on training-fold real lesions only):
  - **G-change:** D = |composite − host| (uint8 diff). r_in = mean(D[mask] > 5) ≥ 0.15.
  - **G-contrast:** c = (median(ring) − median(inside)) / (IQR(ring) + 1), ring = dilate(mask, k) \ dilate(mask, 2) with k = 0.5 × equivalent radius (≥ 4 px). Accept if c ∈ [P5, P95] of the same statistic on training-fold real lesions (computed on real images with their polygons). This also enforces realistic intensity, the LeFusion-H "histogram control" idea in gate form.
  - **G-box:** B = bbox of the largest connected component of (D > 5) ∩ dilate(mask, 2 px); require IoU(B, bbox(mask)) ≥ 0.5. **The label is B** (scaled to S), not the mask box.
  - **G-bone:** overlap(filled (D>5) region, bone mask) ≥ τ_bone,f.
  - **G-outside:** max D outside dilate(mask, 6 px) == 0 (assert; failure = bug).
  - **G-memo:** as P7.2 (diffusion only).
  - Choose **one passing candidate per site uniformly at random** (seeded). Sites with no passing candidate are dropped (keep their stats).
- **P7.4 Pools:** `artifacts/synth/f{f}/diff/` — accepted sites in `site_order` (images at S + labels + manifest). Required: ≥ 10 × n_real accepted sites (for A6); if fewer, generate more sites (P3.4 with a new seed range) rather than relaxing gates.
- **P7.5 Gate funnel table** per fold: candidates → each gate → accepted; memorisation stats (τ_A, τ_B, reject rate, top-5 most similar pairs shown side by side).

**Gate G3 (human):** inspect a random 48-sample grid per fold (accepted only), the top-10 most similar pairs (copy check), and the funnel. GO → launch detector arms. If memorisation reject > 0.5 → return to P6 with fewer steps (do not relax thresholds).

---

### P8 — Detector arms (Day 3–5; human 2 h monitoring; L4 ~25 h + Kaggle)

- **P8.1** Build and train arms in priority order `A2, A3, A7, A5, A6, A4, (A8 after G4), (A9 optional)` for folds 0–2, seed 0. A0 and A1 already launched at G1.
- **P8.2** Queue management: a local `scripts/queue.py` reads `configs/arms.yaml` priority, checks `$DRIVE/runs/*/DONE`, and launches the next job on whichever lane is free (Colab session `graz`, Kaggle). One Colab job at a time unless a second concurrent Colab session is confirmed to work (test once: `colab new -s graz2 --gpu L4`; if allowed and units suffice, run two).
- **P8.3** After each training: predict on `test_f` (blind) and on the fold's fingerprint sets (`fp_empty` = 150 test-fold empty-inpaint images, `fp_clean` = the same 150 hosts unedited).
- **P8.4 Optional second seed:** if budget remains after all priority arms, run seed 1 for A0–A3 (MVR arms). Used only for the seed sensitivity analysis in P11.2 (no box fusion across seeds).

Acceptance: every run has `DONE`, manifest, test preds, fingerprint preds.

---

### P9 — B12 embedding judge (Day 4; human 2 h incl. rating session 1) → **Gate G4**

- **P9.1 Encoders** (inference only): DINOv2-base (Apache-2.0), RAD-DINO (`microsoft/rad-dino`; **[VERIFY]** licence file at download: current card lists MIT, older revisions MSRLA), SKELEX (`skhoha/SKELEX`; CC BY-NC-ND 4.0 — inference with unmodified weights only, no fine-tuning; **[VERIFY]** loading code on the model card). MSK-SigLIP (arXiv 2611.39669; repo `ECOFRI/MSK-LLaVA`) only if weights are downloadable with a clear licence — cut first otherwise.
- **P9.2 Banks per fold (training patients only):** L = real lesion crops (~30; 3× box); N = 600 normal crops at placement sites on training negatives (anatomically matched by construction); A = 150 artefacts: 40 hard-paste CP, 40 Gaussian blobs (dark ellipse, sharp edge, random size within real range), 40 empty inpaints, 30 intensity-inverted real lesions.
- **P9.3 Score:** s(x) = mean top-3 cos(x, L) − mean top-3 cos(x, N) (excluding same-patient items for real lesions: leave-one-patient-out).
- **P9.4 Validation:** AUC(L vs N) and AUC(L vs A) per encoder with patient-cluster bootstrap CIs (B = 2,000). Gate: both AUC ≥ 0.80 and the lower CI bound for L vs N ≥ 0.70. Choose the encoder with the highest mean AUC (validation only). τ_p = P10 of LOPO real-lesion scores.
- **Scope of the judge:** it is applied to diffusion candidates that already passed the mandatory gates (so the copy ceiling is the existing G-memo gate); the judge adds only the plausibility lower edge s ≥ τ_p. Judge-accepted = s ≥ τ_p; judge-rejected = s < τ_p.
- **P9.5 Self-rating [HUMAN]:** the rating app (P10.4) shows 120 crops (50 judge-accepted synthetic, 50 judge-rejected synthetic, both drawn from the gate-passing pools of all folds; 20 real; shuffled; blinded): "Plausible bone lesion? Y/N". Session 1 now; session 2 ≥ 48 h later (Day 6). Compute intra-rater κ and judge-vs-self κ (target ≥ 0.6 each). If intra-rater κ < 0.6, report the AUC gate only.

**Gate G4 (human):** judge passes → build A8 (120 random sites from accepted ∩ judge-accepted, per fold) and train. Fails → do not run A8; report the failure as a finding (this is a legitimate result for B12).

---

### P10 — Plausibility suite (Day 4–5; human 2 h incl. Turing test; CPU/L4 ~1 h)

- **P10.1 FRD (v1)**: separate env step: `pip install git+https://github.com/AIM-Harvard/pyradiomics.git@master && pip install frd-score`. Inputs: 8-bit PNG crops (3× box) and masks (real polygons; synthetic = generation masks; CP = warped polygons). Compare pooled sets: real (45) vs diffusion (45 per fold sampled from A3 pools, pooled = 135, subsampled to 45 per bootstrap with `--match_sample_count`), real vs CP, real vs empty inpaints. Floors: real vs real split-half by patient (200 random splits). Report median and 95% interval over 200 bootstrap resamples. Python API: `compute_frd([dirA, dirB], paths_masks=[mA, mB])` **[VERIFY]**.
- **P10.2 C2ST:** features = DINOv2 and SSCD embeddings of lesion crops; logistic regression (standardised, C=1.0); real vs synthetic; 5-fold CV grouped by patient (real) / host patient (synthetic); AUC with bootstrap CI. Target ≈ 0.5. Do for diffusion, CP, empty. (Also serves as a fingerprint diagnostic.)
- **P10.3 TSTR proxy:** per fold, a logistic regression on DINOv2 features trained on {synthetic lesion crops (A3 pool) vs normal crops (training fold)}; tested on {real test-fold lesion crops vs test-fold normal crops} → AUC; compare with train-on-CP and train-on-real-training-lesions. Pool over folds. (Uses test-fold *real lesions* as an evaluation set, so compute only after the analysis lock.)
- **P10.4 Rating & Turing app** (`gla report rating-app`): a single self-contained HTML file (images base64-embedded; no server) with keyboard shortcuts, progress saved to localStorage with try/catch, and a "Download CSV" button. Modes: (a) judge self-rating (P9.5); (b) **forced-choice Turing**: 40 real + 40 synthetic (A3) crops in pages of 10 with an **equal-count constraint** (exactly 5 marked "synthetic" per page); (c) **label check**: 40 synthetic + 20 empty inpaints with the box outline — "Is there a lesion inside the box? Y/N". [HUMAN] Rohit + 1–2 peers after a 10-minute briefing using real GRAZ lesions **not** in the test set.
- **P10.5 Analysis:** Turing accuracy with exact binomial CI (Clopper–Pearson), Fleiss κ across raters; label-check rates.

---

### P11 — Evaluation and statistics (Day 5–6; human 3 h; CPU)

**Analysis lock:** when all priority arms in the plan (or the MVR set if time is up) are done, `make lock` writes `results/ANALYSIS_LOCK` (timestamp, git SHA, list of runs included). Only then compute test metrics.

- **P11.1 Matching** (`gla.eval.matching`): per test image, GT boxes (bonelesion YOLO boxes at S). For each prediction, hit lesion = the GT with the highest IoU among those satisfying (IoU ≥ 0.3 or prediction centre inside GT); else FP. Duplicate hits on an already-hit lesion are neither TP nor FP (standard FROC).
- **P11.2 Seeds:** the primary analysis uses seed 0 for every arm (all arms have it). If extra seeds exist for a subset of arms, report a sensitivity analysis: FROC-4 per seed and the seed-mean, with the bootstrap run within each seed (same patient resamples across seeds). Do not fuse boxes across seeds.
- **P11.3 FROC per fold** (`gla.eval.froc`): sort predictions by confidence; cumulative FP / n_images_f; for target τ, the operating threshold is the largest index where cumFP/n ≤ τ (ties: step back to the previous distinct confidence). Detected lesions = unique hit lesions above threshold. Pooled sensitivity(τ) = Σ_f detected_f / Σ_f lesions_f. FROC-4 = mean over τ ∈ {0.01, 0.02, 0.05, 0.1}. Also the full curve over `fp_targets_curve`.
- **P11.4 Bootstrap** (`gla.eval.bootstrap`): fold-stratified patient resampling via multinomial weights (each patient's images and lesions get weight = its draw count; FP counts and n_images are weighted; sensitivity = weighted detected / weighted lesions). Recompute thresholds per replicate. B = 10,000. Paired differences use the same replicate for both arms. CIs: BCa with acceleration from a grouped jackknife (50 patient groups, stratified so lesion-bearing patients are spread across groups); also report percentile CIs and the number of lesion-bearing clusters.
- **P11.5 Permutation test** (`gla.eval.permutation`): for each patient, with p=0.5 swap arm-X and arm-Y predictions for all that patient's images; recompute FROC-4 difference; 20,000 permutations (100,000 if time). Two-sided p. Holm over H1–H3.
- **P11.6 Secondary metrics:** pooled AP50 (all OOF predictions, single class; VOC-style all-point interpolation); image-level AUROC (max confidence per image vs lesion presence) with cluster-bootstrap CI; per-fold AP50 (descriptive); subgroup sensitivities at 0.05 FP/image by lesion size tertile and projection (descriptive).
- **P11.7 Dose (H4):** sensitivity at FP/image 0.05 and FROC-4 for A0 (0×), A5 (1×), A3 (4×), A6 (10×); pre-registered contrast C_U = A3 − (A5 + A6)/2 with bootstrap CI (> 0 supports an interior optimum). Plot the dose curve with CIs.
- **P11.8 Fingerprint (H5):** for each arm and fold, threshold at the fold's 0.05 FP/image operating point; firing = any prediction above threshold whose box overlaps the empty-inpaint region (IoU ≥ 0.1 with the mask bbox); compare `fp_empty` vs `fp_clean` (paired McNemar, pooled over folds). Fingerprint index FI = rate_empty − rate_clean, with bootstrap CI. Compare A3 vs A7.
- **P11.9 Detector-as-judge (logged diagnostic):** A0 fold-f model's maximum confidence inside synthetic boxes (A3 pool) vs inside real test-fold lesions (post-lock). Never used for filtering.
- **P11.10 Outputs:** `results/main_table.csv`, `results/contrasts.csv`, `results/froc_curves.parquet`, figures: FROC curves (A0–A3 primary panel; all arms secondary), forest plot of paired differences, dose curve, gate funnel, fingerprint bars, plausibility table, example grids. Follow good chart practice (consistent colours per arm, CIs shown, no truncated axes for sensitivity).

---

### P12 — Report and write-up (Day 6–7; human 10 h)

- **P12.1** `reports/final_report.md`: abstract; gap (no generative augmentation for any rare GRAZ finding; no patient-level rare-class evaluation with uncertainty; no comparison to copy-paste/oversampling); methods; results; limitations (45 lesions/≈ few dozen patients, label noise, no clinician validation, 8-bit conversion, single dataset, OpenRAIL-M use restriction); ethics; reproducibility (git tag, lock file, manifests).
- **P12.2** Supplement: all 45 real crops; 45 synthetic (15/fold) random accepted; worst copy-check pairs; Turing grids; gate funnel; all deviations.
- **P12.3** Export code release checklist (AGPL note: Ultralytics is AGPL-3.0; vendored RealFill is Apache-2.0; SKELEX weights not redistributed).
- **P12.4** Course deliverable: slides (10–12) — use the results figures.

---

## 6. Interfaces to implement (key signatures)

```python
# gla/data/splits.py
def load_folds(cfg) -> dict[int, set[str]]: ...           # fold -> patient_ids (test)
def train_patients(fold: int, cfg) -> set[str]: ...
def assert_no_leak(fold: int, patient_ids: Iterable[str], cfg) -> None: ...  # raises if any test-fold patient

# gla/masks/bone.py
def bone_mask(img8: np.ndarray, cfg) -> np.ndarray: ...   # bool HxW, native
def calibrate_tau_bone(fold: int, cfg) -> float: ...

# gla/masks/placement.py
@dataclass
class Placement: site_id: str; fold: int; host: str; source_lesion_id: str
    polygon_native: np.ndarray; centroid: tuple[float,float]; scale: float; rot_deg: float
    mirrored: bool; inliers: int; overlap: float; method: Literal["reg","kde"]
def place(src: LesionRecord, host: ImageRecord, rng, cfg) -> Placement | None: ...

# gla/gen/infer_inpaint.py
def load_pipeline(fold: int, cfg) -> StableDiffusionInpaintPipeline: ...
def generate_site(pipe, site: Placement, host_img: np.ndarray, n: int, seeds: list[int], cfg) -> list[Candidate]: ...

# gla/filters/gates.py
@dataclass
class GateResult: r_in: float; contrast: float; box_native: tuple; box_iou: float; bone_overlap: float
    outside_ok: bool; memo_sscd: float | None; memo_dino: float | None; passed: dict[str,bool]
def run_gates(composite, host, mask, fold_calib, memo_bank | None) -> GateResult: ...

# gla/eval/froc.py
def match(preds: pd.DataFrame, gts: pd.DataFrame, hit_iou=0.3, centre_hit=True) -> pd.DataFrame: ...
def sensitivity_at_fp(matched_f, n_images_f, n_lesions_f, targets, weights=None) -> np.ndarray: ...
def pooled_froc(matched_by_fold, targets, weights_by_fold=None) -> dict: ...
```

---

## 7. Decision gates (summary)

| Gate | When | Inputs | GO criteria | Failure handling |
|---|---|---|---|---|
| G0 | after P1 | audit, sizes, counts | 45/42 confirmed or explained; S chosen; host filters OK | fix parsing; document discrepancies |
| G1 | after P5.4 | timing, adequacy | t ≤ 120 min/run on L4; inner adequacy OK | adjust E/negatives/S per rule; debug labels |
| G2 | after P6.5 | pilot table + grids | a config meets memo ≤ 0.3 & pass ≥ 0.3; lesions look plausible | noise-filled conditioning, fewer steps, rank 4; else Fallback F1 |
| G3 | after P7 | funnel, grids, copy pairs | ≥ 10× n_real accepted sites/fold; memo reject ≤ 0.5 | more sites; fewer LoRA steps |
| G4 | after P9.4 | judge AUCs | AUC ≥ 0.80 (L vs N, L vs A), CI-LB ≥ 0.70 | skip A8; report |
| G5 | analysis lock | runs list | MVR complete | if not, lock with what exists; report incompleteness |

---

## 8. Timeline (7 days, ~40 human hours)

| Day | Human tasks (hours) | Claude Code / GPU work |
|---|---|---|
| 1 | Setup & auth (2), audit review incl. all 45 lesions (1.5), PREREG approval (0.5), G0 (0.5), bone-mask/placement QA (0.5) = **5** | P0, P1 (download+convert ~1.5 h session), P2, P3 |
| 2 | G1 (0.5), CP/empty QA (0.5), LoRA pilot monitoring (0.5), G2 review (2), [Kaggle setup 0.5] = **4** | P4, P5 (timing pilot), launch A0/A1 ×3 folds; P6 pilot (fold 0) |
| 3 | G3 review (1.5), monitoring (1), judge banks review (0.5), **rating session 1** (1) = **4** | P6 folds 1–2; P7 generation all folds; launch A2/A3; P9 |
| 4 | Monitoring (1), Turing test with peers (1.5), plausibility review (1), stats code review on simulated data (1.5) = **5** | A7, A5, A6, A4 runs; P10 |
| 5 | G4 (0.5), monitoring (1), figure drafts review (1), start writing methods (3) = **5.5** | A8 (if G4), optional A9/seeds; P11 code tested on toy data |
| 6 | **rating session 2** (1, ≥ 48 h after session 1), lock + results review (2), writing results (4) = **7** | analysis lock; P11 full; P10.3 TSTR |
| 7 | Writing discussion/limitations (4), slides (2), final check (1.5) = **7.5** | P12 report generation, supplement |
| **Total** | **≈ 38 h** (+2 h buffer) | |

Critical path: P1 → P3 → P6 pilot → G2 → P7 → A3 runs. Keep A0/A1 (and A2 once CP exists) running in parallel early.

---

## 9. Minimum viable result & cut order

**MVR:** A0, A1, A2, A3 × 3 folds × seed 0; FROC-4 with BCa CIs + permutation p (Holm); fingerprint (empty vs clean) for A3; memorisation report; 40+40 self Turing test; grids of all 45 real + 45 synthetic.

**Cut first (in order):** MSK-SigLIP encoder → A9 → extra seeds → prior-preservation ablation (never in main plan) → A4 → A8 (and the judge rating session 2, keep session 1 + AUC gate) → A6 → A5 → TSTR → FRD (keep C2ST) → peers in Turing test (self only).
**Never cut:** A1 and A2 baselines, fingerprint control, memorisation gate, patient-grouped pooled OOF statistics, analysis lock.

---

## 10. Risk register

| Risk | Likelihood | Early signal | Mitigation |
|---|---|---|---|
| Fingerprint shortcut (detector learns inpaint/VAE texture) | Medium | fp_empty firing ≫ fp_clean for A3 | A7 paired hard negatives; report FI; C2ST |
| "Healthy reconstruction" (fills look normal → label noise) | Medium | low r_in, contrast below real P5 | G-change/G-contrast gates; higher CFG; noise-filled conditioning variant |
| Memorisation of ~30 lesions | High-medium | memo reject > 0.3 at G2 | fewer steps, augmentation, rank 4; dual-threshold copy detection |
| Baseline floor (real-only finds nothing) | Medium | inner adequacy pilot | report image AUROC + full FROC to 1 FP/img; still valid comparison |
| Low power (≈ 45 lesions, few patients) | Certain | — | pre-registered MDE; CIs; null is publishable |
| Colab session pruned mid-job | Medium | poll 404/401 | resumable jobs, Drive checkpoints, Kaggle lane |
| Compute units run out | Low-medium | budget.csv | L4 only; Kaggle for A4–A9; cut order |
| Colab CLI auth/flags differ | Medium | P0 | Mode B fallback |
| Registration placement fails | Low-medium | acceptance < 20% | KDE fallback |
| SD safety checker blacks out outputs | High if enabled | all-black images | `safety_checker=None` |
| Label noise in 45 lesions | Medium | audit montage | report; no exclusions without rule |
| Scoop (Ju et al. diffusion for bone anomaly/soft tissue) | Low-medium | — | focus on bone lesion + leakage-free protocol; post preprint early |

---

## 11. Testing and QA

- **Unit tests (CPU, < 2 min):** filename parsing; polygon/box conversions and scaling; split integrity (no patient overlap, all images of a patient together); `assert_no_leak`; bone-mask on a synthetic phantom (bright rectangle bone on dark background); placement transform round-trip (known affine); Poisson CP output shape/dtype and outside-mask invariance; composite outside-mask exactness; gates on synthetic cases (blob added → passes change/box; nothing → fails; blob outside bone → fails bone); FROC on a hand-made toy case with known sensitivities at known FP/image; bootstrap with all weights = 1 equals point estimate; permutation p ≈ uniform under the null on simulated data (KS test, 200 sims, fast mode).
- **Smoke test (`make smoke`, L4 ~15 min):** fold 0 with `--limit`: 200 negatives, 5 positives, LoRA 50 steps, 10 sites × 2 candidates, YOLO 2 epochs at S, predict on 100 test images, compute (non-blind) toy metrics on **inner_val** only. Must run end-to-end before P5/P6 full runs.
- **Simulation check for statistics (P11):** simulate predictions with a known sensitivity difference (e.g., 0 pp and 20 pp) on the real fold structure; confirm CI coverage roughly nominal and power ≈ expectation. Report in `reports/stats_simulation.md`. This also produces the MDE statement empirically.

---

## 12. Deliverables / definition of done

- Code repo with tag `prereg-v1`, tag `analysis-lock`, and tag `final`.
- `results/` tables + figures; `reports/final_report.md`; `reports/gates/G0–G5.md`; `docs/DEVIATIONS.md`; `results/budget.csv`.
- Artifacts on Drive: LoRA adapters (3 folds), site tables, synthetic pools, predictions, manifests.
- Supplement grids and Turing/rating CSVs.

---

## 13. Fallback plans

- **F1 (generator fails at G2/G3):** keep the benchmark: A0, A1, A2, A9 (oversampling + CP) with full statistics → "simple augmentation under leakage-free evaluation for a 45-instance class". Add the **GenAI component** as a counterfactual *lesion-erasure* audit: use base SD inpainting (empty-inpaint procedure) to erase real test-fold lesions after the lock; measure the confidence drop of each detector (does the detector rely on the lesion itself?) and erase-then-reinpaint controls. Optionally extend to the "soft tissue" class (464 annotations; ~±4.5 pp CI half-width) with the same pipeline if time allows.
- **F2 (compute shortfall):** MVR only; Kaggle for remaining arms; drop to E=40 only with a deviation entry (before seeing results).
- **F3 (Colab CLI unusable):** Mode B for everything; Kaggle for YOLO.
