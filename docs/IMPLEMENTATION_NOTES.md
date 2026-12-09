# IMPLEMENTATION_NOTES.md — Code skeletons for the error-prone parts

These are reference skeletons to cut debugging time. They are deliberately close to working code, but **verify every library call against the installed version** (diffusers/ultralytics/colab-cli APIs move). Where a skeleton conflicts with the actual file layout you discover (e.g., Supervisely JSON keys), trust the data and update this file.

---

## 1. Remote job helpers (Mode A, Colab CLI)

`scripts/remote/push_code.sh`
```bash
#!/usr/bin/env bash
set -euo pipefail
S=${1:?session}
git rev-parse HEAD > GIT_SHA; git diff --quiet && echo clean > GIT_DIRTY || echo dirty > GIT_DIRTY
tar czf /tmp/gla_code.tgz src configs scripts env pyproject.toml GIT_SHA GIT_DIRTY
colab upload -s "$S" /tmp/gla_code.tgz /content/gla_code.tgz
cat > /tmp/gla_install.py <<'PY'
import subprocess
subprocess.run("mkdir -p /content/repo && tar xzf /content/gla_code.tgz -C /content/repo", shell=True, check=True)
subprocess.run("pip install -q -r /content/repo/env/requirements.lock.txt && pip install -q -e /content/repo --no-deps", shell=True, check=True)
print("installed")
PY
colab exec -s "$S" -f /tmp/gla_install.py
```

`scripts/remote/launch.sh` (detached job)
```bash
#!/usr/bin/env bash
set -euo pipefail
S=${1:?session}; JOB=${2:?job_id}; CMD=${3:?command}
DRIVE=/content/drive/MyDrive/graz-lesion-aug
cat > /tmp/gla_launch_${JOB}.py <<PY
import subprocess, pathlib, os
log = pathlib.Path("${DRIVE}/logs/${JOB}.log"); log.parent.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, HF_HOME="${DRIVE}/hf_cache", PYTHONUNBUFFERED="1", GLA_PATHS="configs/paths_modeA.yaml")
p = subprocess.Popen(["bash", "-lc", "cd /content/repo && ${CMD}"], stdout=open(log, "ab"),
                     stderr=subprocess.STDOUT, start_new_session=True, env=env)
pathlib.Path("${DRIVE}/logs/${JOB}.pid").write_text(str(p.pid))
print("started", p.pid)
PY
colab exec -s "$S" -f /tmp/gla_launch_${JOB}.py
```

`scripts/remote/poll.sh`
```bash
#!/usr/bin/env bash
S=${1:?session}; JOB=${2:?job_id}
DRIVE=/content/drive/MyDrive/graz-lesion-aug
cat > /tmp/gla_poll.py <<PY
import os, pathlib, subprocess
pid = int(pathlib.Path("${DRIVE}/logs/${JOB}.pid").read_text())
try: os.kill(pid, 0); alive = True
except OSError: alive = False
print("ALIVE" if alive else "EXITED")
print(subprocess.run("tail -n 40 ${DRIVE}/logs/${JOB}.log", shell=True, capture_output=True, text=True).stdout)
print(subprocess.run("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv", shell=True, capture_output=True, text=True).stdout)
PY
colab exec -s "$S" -f /tmp/gla_poll.py
```
If `colab exec` returns 404/401: the VM was pruned → `colab new`, ask the human to `colab drivemount`, `push_code.sh`, relaunch (jobs resume).

---

## 2. Data

16-bit → 8-bit and cache
```python
import cv2, numpy as np
def to8bit(img16: np.ndarray, p=(0.5, 99.5)) -> np.ndarray:
    lo, hi = np.percentile(img16, p)
    x = (img16.astype(np.float32) - lo) / max(hi - lo, 1.0)
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)

def resize_long(img: np.ndarray, S: int) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]; s = S / max(h, w)
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA), s

img16 = cv2.imread(path, cv2.IMREAD_UNCHANGED)   # assert img16.dtype == np.uint16 and img16.ndim == 2
```

Supervisely polygons ([VERIFY] keys against a real file first)
```python
import json
ann = json.load(open(ann_path))
for obj in ann["objects"]:
    if obj["classTitle"] == "bonelesion" and obj["geometryType"] == "polygon":
        exterior = np.array(obj["points"]["exterior"], dtype=np.float32)   # [[x, y], ...] native px
```

Filename parsing (`4229_0020600143_02_WRI-L1_F010.png`)
```python
import re
FN = re.compile(r"^(?P<pid>\d{4})_(?P<hash>\d+)_(?P<study>\d+)_WRI-(?P<lat>[LR])(?P<proj>\d)_(?P<sex>[MF])(?P<age>\d{3})$")
```
Cross-check `pid` with the `patient_id` column of `dataset.csv` (types may differ: int vs zero-padded string).

Fold search
```python
from sklearn.model_selection import StratifiedGroupKFold
best = None
for s in range(1000):
    sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=s)
    folds = [test for _, test in sgkf.split(X=np.zeros(len(df)), y=df.has_lesion, groups=df.patient_id)]
    les = [df.iloc[t].n_lesion.sum() for t in folds]
    lp = [df.iloc[t].query("n_lesion>0").patient_id.nunique() for t in folds]
    n = [len(t) for t in folds]
    score = (max(les) - min(les)) + (max(lp) - min(lp)) + 1e-3 * (max(n) - min(n))
    if best is None or score < best[0]: best = (score, s, folds)
```

---

## 3. Placement (registration)

```python
def similarity_from_orb(src8, dst8, cfg):
    orb = cv2.ORB_create(cfg.orb_features)
    k1, d1 = orb.detectAndCompute(src8, None); k2, d2 = orb.detectAndCompute(dst8, None)
    if d1 is None or d2 is None: return None
    m = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    good = [a for a, b in (p for p in m if len(p) == 2) if a.distance < cfg.lowe_ratio * b.distance]
    if len(good) < cfg.min_inliers: return None
    src = np.float32([k1[g.queryIdx].pt for g in good]); dst = np.float32([k2[g.trainIdx].pt for g in good])
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=cfg.ransac_reproj)
    if M is None or inl.sum() < cfg.min_inliers: return None
    scale = float(np.hypot(M[0, 0], M[1, 0])); rot = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    if not (cfg.scale_range[0] <= scale <= cfg.scale_range[1]) or abs(rot) > cfg.max_rot_deg: return None
    return M, int(inl.sum()), scale, rot
```
Work at long side 512 with CLAHE for both images; convert the polygon: native_src → 512_src (× s_src) → `cv2.transform` with M → 512_dst → native_dst (÷ s_dst). Mirror the source image + polygon first if laterality differs.

---

## 4. Copy-paste and compositing

```python
def poisson_paste(src_patch8, src_mask, host8, center_xy):
    s3, d3 = cv2.merge([src_patch8] * 3), cv2.merge([host8] * 3)
    m = (src_mask > 0).astype(np.uint8) * 255
    out = cv2.seamlessClone(s3, d3, m, (int(center_xy[0]), int(center_xy[1])), cv2.NORMAL_CLONE)
    return out[..., 0]

def feather_composite(host8, gen8, mask, dil=2, sigma=2.0, clip=6):
    k = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    a = cv2.GaussianBlur(cv2.dilate(mask.astype(np.uint8), k(dil)).astype(np.float32), (0, 0), sigma)
    a *= cv2.dilate(mask.astype(np.uint8), k(clip)).astype(np.float32)
    out = a * gen8.astype(np.float32) + (1 - a) * host8.astype(np.float32)
    out = (out + 0.5).astype(np.uint8)
    outside = cv2.dilate(mask.astype(np.uint8), k(clip)) == 0
    assert np.array_equal(out[outside], host8[outside])
    return out
```

---

## 5. LoRA trainer changes (vendored RealFill → `train_lesion_lora.py`)

Keep RealFill's model loading, peft LoRA wrapping, accelerator, optimizer, checkpointing. Replace the dataset and adjust the loss weighting:

```python
class LesionCropDataset(torch.utils.data.Dataset):
    def __init__(self, lesions, native_dir, tokenizer, prompt, cfg, rng_seed): ...
    def __len__(self): return 10_000          # sampled with replacement; steps control length
    def __getitem__(self, i):
        les = self.lesions[self.rng.integers(len(self.lesions))]
        crop, m_les = self._crop_and_augment(les)        # 512x512 uint8 gray, bool lesion mask (dilated U(2,8))
        r = self.rng.random()
        if r < 0.6:   m_train = m_les
        elif r < 0.9: m_train = realfill_make_mask(512)  # reuse RealFill's make_mask (random rectangles)
        else:         m_train = np.ones_like(m_les)
        img = torch.from_numpy(np.repeat(crop[None], 3, 0)).float() / 127.5 - 1.0     # 3x512x512 in [-1,1]
        mt = torch.from_numpy(m_train[None].astype(np.float32))
        cond = img * (mt < 0.5)                                                       # RealFill convention
        weight = 1.0 + self.cfg.lesion_loss_weight * torch.from_numpy(m_les[None].astype(np.float32))
        prompt = "" if self.rng.random() < 0.1 else self.prompt                       # caption dropout
        ids = self.tokenizer(prompt, padding="max_length", max_length=self.tokenizer.model_max_length,
                             truncation=True, return_tensors="pt").input_ids[0]
        return {"images": img, "conditioning_images": cond, "masks": mt, "weightings": weight, "input_ids": ids}
```
Match the key names to the vendored collate function. In the loop (RealFill structure):
```python
latents = vae.encode(batch["images"].to(dtype)).latent_dist.sample() * vae.config.scaling_factor
cond_latents = vae.encode(batch["conditioning_images"].to(dtype)).latent_dist.sample() * vae.config.scaling_factor
size = latents.shape[-2:]
masks = F.interpolate(batch["masks"], size=size)                 # nearest
w = F.interpolate(batch["weightings"], size=size, mode="area")
noise = torch.randn_like(latents)
t = torch.randint(0, noise_scheduler.config.num_train_timesteps, (latents.shape[0],), device=latents.device)
noisy = noise_scheduler.add_noise(latents, noise, t)
pred = unet(torch.cat([noisy, masks, cond_latents], 1), t, text_encoder(batch["input_ids"])[0]).sample
loss = (w * F.mse_loss(pred.float(), noise.float(), reduction="none")).sum() / (w.sum() * pred.shape[1])
```
Save adapters only: `unet.save_pretrained(out/'unet_lora')`, `text_encoder.save_pretrained(out/'te_lora')` (peft models).

---

## 6. Inference with prompt perturbation

```python
import torch
from diffusers import StableDiffusionInpaintPipeline, DPMSolverMultistepScheduler
from peft import PeftModel
pipe = StableDiffusionInpaintPipeline.from_pretrained(cfg.model_id, torch_dtype=torch.float16,
                                                      safety_checker=None, requires_safety_checker=False).to("cuda")
pipe.unet = PeftModel.from_pretrained(pipe.unet, lora_dir / "unet_lora").merge_and_unload()
pipe.text_encoder = PeftModel.from_pretrained(pipe.text_encoder, lora_dir / "te_lora").merge_and_unload()
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, algorithm_type="dpmsolver++")

pe, npe = pipe.encode_prompt(cfg.prompt, "cuda", 1, True, negative_prompt="")
tok = pipe.tokenizer
ids = tok(cfg.prompt).input_ids
tid = tok(cfg.token, add_special_tokens=False).input_ids
pos = [i for i, t in enumerate(ids) if t in tid]
def perturbed(n, sigma, g):
    x = pe.repeat(n, 1, 1).clone()
    if sigma > 0:
        x[:, pos] += sigma * x.std() * torch.randn(x[:, pos].shape, generator=g, device=x.device, dtype=x.dtype)
    return x
gens = [torch.Generator("cuda").manual_seed(s) for s in seeds]
out = pipe(prompt_embeds=perturbed(n, sigma, gens[0]), negative_prompt_embeds=npe.repeat(n, 1, 1),
           image=[crop_rgb_pil] * n, mask_image=[mask_pil] * n, height=512, width=512,
           strength=strength, guidance_scale=guidance, num_inference_steps=30, generator=gens).images
```
[VERIFY] `encode_prompt` signature/return order in the installed diffusers version.

---

## 7. Detector training with resume

```python
from ultralytics import YOLO
def train_arm(run_dir, data_yaml, cfg, seed):
    last = run_dir / "weights" / "last.pt"
    if (run_dir / "DONE").exists(): return
    if last.exists():
        YOLO(str(last)).train(resume=True)
    else:
        YOLO(cfg.model).train(data=str(data_yaml), imgsz=cfg.imgsz, epochs=cfg.epochs, batch=cfg.batch,
                              workers=cfg.workers, cache=cfg.cache, val=False, plots=False, seed=seed,
                              deterministic=False, amp=True, project=str(run_dir.parent), name=run_dir.name,
                              exist_ok=True, save_period=cfg.save_period, **cfg.hyp)
    (run_dir / "DONE").write_text("ok")
```
Kaggle `kernel-metadata.json` example ([VERIFY] GPU-type field):
```json
{"id": "<user>/graz-a3-f0-s0", "title": "graz-a3-f0-s0", "code_file": "run.py", "language": "python",
 "kernel_type": "script", "is_private": true, "enable_gpu": true, "enable_internet": true,
 "dataset_sources": ["<user>/graz-cache-1024", "<user>/graz-artifacts"], "competition_sources": [], "kernel_sources": []}
```
On Kaggle, `/kaggle/input` is read-only: build `images/` symlinks and copy `labels/` into `/kaggle/working/arms/...` so Ultralytics can write its label cache.

---

## 8. FROC, bootstrap, permutation

```python
def first_hit_index(conf, lesion_idx, n_les):
    order = np.argsort(-conf, kind="stable"); li = lesion_idx[order]
    first = np.full(n_les, np.iinfo(np.int64).max)
    tp = np.where(li >= 0)[0]
    u, idx = np.unique(li[tp], return_index=True)
    first[u] = tp[idx]
    return order, first

def sens_at_fp(conf, lesion_idx, pred_w, les_w, n_img_w, targets):
    """conf, lesion_idx (-1 = FP), pred_w = weight of the prediction's image; les_w = lesion weights."""
    order, first = first_hit_index(conf, lesion_idx, len(les_w))
    c = conf[order]; fp = (lesion_idx[order] < 0) * pred_w[order]
    fp_rate = np.cumsum(fp) / n_img_w
    last_of_tie = np.r_[c[1:] != c[:-1], True]
    out = []
    for t in targets:
        ok = np.where(last_of_tie & (fp_rate <= t))[0]
        k = ok.max() if ok.size else -1
        out.append(float((les_w * (first <= k)).sum() / les_w.sum()))
    return np.array(out)
```
Pooled sensitivity across folds: sum detected weights over folds / sum lesion weights over folds (per-fold thresholds). Bootstrap: per fold, `counts = rng.multinomial(n_pat, np.full(n_pat, 1 / n_pat))`; map counts to images (pred_w, n_img_w) and lesions (les_w). Permutation: per patient `swap = rng.random(n_pat) < 0.5`; build arm X' from X preds of unswapped patients + Y preds of swapped patients (and vice versa), recompute pooled FROC-4 difference.

BCa:
```python
from scipy.stats import norm
def bca(theta_hat, boots, jack, alpha=0.05):
    z0 = norm.ppf(np.mean(boots < theta_hat))
    d = jack.mean() - jack
    a = (d ** 3).sum() / (6 * ((d ** 2).sum()) ** 1.5 + 1e-12)
    zs = norm.ppf([alpha / 2, 1 - alpha / 2])
    q = norm.cdf(z0 + (z0 + zs) / (1 - a * (z0 + zs)))
    return np.quantile(boots, q)
```
Grouped jackknife: 50 patient groups (stratified so lesion-bearing patients are spread), leave one group out (weights 0) → `jack` array of 50 estimates.

---

## 9. Rating / Turing app (single HTML)

Generate with Python: embed PNG crops as base64 `<img>`; JSON of item ids (no labels in the page; keep the answer key in a separate CSV the rater never opens). Pages of 10; keyboard `1`/`2` (or `Y`/`N`); for the Turing mode, disable "Next" until exactly 5 items on the page are marked "synthetic". Save progress in `localStorage` inside try/catch; "Download CSV" builds a Blob from the answers (item_id, answer, timestamp, rater, session). Show nothing about truth until the end.
