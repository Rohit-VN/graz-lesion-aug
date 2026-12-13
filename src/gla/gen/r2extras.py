"""Round-2 VM-side generators and checks (PLAN_ROUND2 WP6 / WP7):

  sites_verify  regenerated artifacts/sites (never synced in round 1) vs the synced index boxes
  cpnull        CP-null fingerprint control: Poisson NORMAL_CLONE of a same-shaped normal-bone patch from a
                training-fold negative (same relative position, bone check) into each test-fold fingerprint site
  harm_pilot /  harmonised copy-paste (SDEdit, base SD inpainting, no LoRA) with the VAE-residual blend of Appendix B.3,
  harm          at the 1024 scale of the stored CP composites
  memo_recheck  lesion-only masked SSCD of accepted A3 lesions vs the training real lesions (issue M4)

Polygons: from the regenerated sites when `sites_verify` matched the index boxes, else an ellipse inscribed in the
index box (logged as poly_source). Everything here is training-side except cpnull, whose hosts are test-fold
fingerprint hosts (assert_only_test) and whose donors are training negatives (assert_no_leak).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from gla.data import store
from gla.masks.bone import bone_mask, poly_mask
from gla.utils.config import P
from gla.utils.io import write_json, write_parquet, write_png
from gla.utils.leak import assert_no_leak, assert_only_test
from gla.utils.seeds import derive_seed, rng as mkrng

HARM_STRENGTHS = (0.2, 0.35, 0.5)
HARM_DEFAULT = 0.35


# ------------------------------------------------------------------------------------------- sites + polygons
def sites_verify(cfg, fold: int, atol: float = 0.05) -> dict:
    sd = P(cfg, "artifacts_dir", "sites", f"fold{fold}")
    synth = P(cfg, "artifacts_dir", "synth", f"fold{fold}")
    res = dict(fold=fold)
    for which, sname, iname in (("train", "sites.parquet", "cp"), ("fp", "fp_sites.parquet", "empty_fp")):
        idx = pd.read_parquet(synth / iname / "index.parquet").set_index("site_id")
        if not (sd / sname).exists():
            res[which] = dict(n=len(idx), match=0, ok=False, reason="sites not regenerated"); continue
        st = pd.read_parquet(sd / sname).set_index("site_id")
        common = idx.index.intersection(st.index)
        ok = []
        for s in common:
            a = idx.loc[s]; b = st.loc[s]
            same = a.host_filestem == b.host_filestem and np.allclose(
                [a.x0, a.y0, a.x1, a.y1], np.array([b.x0, b.y0, b.x1, b.y1]) * a.scale, atol=atol)
            ok.append(bool(same))
        n_ok = int(np.sum(ok))
        res[which] = dict(n=len(idx), match=n_ok, ok=n_ok == len(idx))
    res["ok"] = bool(res["train"]["ok"] and res["fp"]["ok"])
    write_json(sd / "verify.json", res)
    return res


def _verified(cfg, fold: int) -> dict:
    p = P(cfg, "artifacts_dir", "sites", f"fold{fold}", "verify.json")
    return json.loads(p.read_text()) if p.exists() else {}


def ellipse_in_box(x0, y0, x1, y1, n: int = 36) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
    return np.stack([cx + rx * np.cos(t), cy + ry * np.sin(t)], 1)


def site_polygons_1024(cfg, fold: int, which: str, idx: pd.DataFrame) -> tuple[dict, str]:
    """{site_id: polygon at the 1024 scale} for the rows of an index table (site_id, scale, x0..y1)."""
    v = _verified(cfg, fold).get(which, {})
    sname = "sites.parquet" if which == "train" else "fp_sites.parquet"
    sp = P(cfg, "artifacts_dir", "sites", f"fold{fold}", sname)
    if v.get("ok") and sp.exists():
        st = pd.read_parquet(sp).set_index("site_id")
        return {r.site_id: np.asarray(json.loads(st.at[r.site_id, "poly"]), float) * r.scale for r in idx.itertuples()}, "sites"
    return {r.site_id: ellipse_in_box(r.x0, r.y0, r.x1, r.y1) for r in idx.itertuples()}, "ellipse"


# ------------------------------------------------------------------------------------------------- CP-null
def cpnull_one(host: np.ndarray, donor: np.ndarray, poly: np.ndarray, bone_min: float = 0.8):
    """Paste the donor patch under the same-shaped polygon at the same relative position (Poisson NORMAL_CLONE).
    Returns (composite, bone_overlap) or (None, overlap) if the donor location is not bone / out of bounds."""
    H, W = host.shape; h, w = donor.shape
    c = poly.mean(0)
    cd = np.array([c[0] / W * w, c[1] / H * h])
    pd_ = poly - c + cd
    x0, y0 = np.floor(pd_.min(0)).astype(int) - 4; x1, y1 = np.ceil(pd_.max(0)).astype(int) + 4
    hx0, hy0 = np.floor(poly.min(0)).astype(int) - 4; hx1, hy1 = np.ceil(poly.max(0)).astype(int) + 4
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h or hx0 < 1 or hy0 < 1 or hx1 >= W - 1 or hy1 >= H - 1:
        return None, 0.0
    m_d = poly_mask(donor.shape, pd_)
    ov = float((m_d & bone_mask(donor)).sum() / max(1, m_d.sum()))
    if ov < bone_min:
        return None, ov
    src = donor[y0:y1, x0:x1]; m = m_d[y0:y1, x0:x1].astype(np.uint8) * 255
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    ctr = (int(round((hx0 + hx1) / 2)), int(round((hy0 + hy1) / 2)))
    try:
        out = cv2.seamlessClone(cv2.merge([src] * 3), cv2.merge([host] * 3), m, ctr, cv2.NORMAL_CLONE)[..., 0]
    except cv2.error:
        return None, ov
    return out, ov


def run_cpnull(cfg, fold: int, force: bool = False, max_tries: int = 40) -> dict:
    from gla.data.pipeline import cpnull_donors
    out = P(cfg, "artifacts_dir", "synth", f"fold{fold}", "cpnull")
    if (out / "DONE").exists() and not force:
        print(f"cpnull f{fold} DONE, skip"); return json.loads((out / "info.json").read_text())
    lists = {f: store.lists(cfg, f) for f in range(cfg.splits.n_folds)}
    imgs = store.images(cfg).set_index("filestem")
    idx = pd.read_parquet(P(cfg, "artifacts_dir", "synth", f"fold{fold}", "empty_fp", "index.parquet"))
    assert_only_test(fold, idx.host_patient.values, "cpnull hosts")
    donors = cpnull_donors(cfg, fold, lists)
    assert_no_leak(fold, imgs.patient_id.loc[donors].values, "cpnull donors")
    polys, src = site_polygons_1024(cfg, fold, "fp", idx)
    cache = P(cfg, "cache_dir", f"img{cfg.data.cache_long_side}")
    rows = []
    for r in idx.itertuples():
        host = cv2.imread(str(cache / f"{r.host_filestem}.png"), cv2.IMREAD_GRAYSCALE)
        rng = mkrng(cfg.global_seed, fold, f"cpnull|{r.site_id}")
        res = None
        for k, di in enumerate(rng.permutation(len(donors))[:max_tries]):
            d = cv2.imread(str(cache / f"{donors[di]}.png"), cv2.IMREAD_GRAYSCALE)
            comp, ov = cpnull_one(host, d, polys[r.site_id])
            if comp is not None:
                res = (comp, donors[di], ov, k + 1); break
        if res is None:
            continue
        write_png(out / f"{r.site_id}.png", res[0])
        rows.append(dict(site_id=r.site_id, host_filestem=r.host_filestem, host_patient=r.host_patient,
                         donor_filestem=res[1], scale=r.scale, x0=r.x0, y0=r.y0, x1=r.x1, y1=r.y1, W=r.W, H=r.H,
                         bone_overlap=res[2], tries=res[3], poly_source=src))
    write_parquet(out / "index.parquet", pd.DataFrame(rows))
    info = dict(fold=fold, n_sites=len(idx), n_made=len(rows), poly_source=src)
    write_json(out / "info.json", info); (out / "DONE").write_text("ok")
    return info


# ------------------------------------------------------------------------------------------- harmonisation
def feather_alpha(m: np.ndarray, dil: int, sigma: float) -> np.ndarray:
    """Dilated mask blurred with a truncated Gaussian (finite support: alpha == 0 exactly outside dil + 3σ)."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, dil) + 1, 2 * max(1, dil) + 1))
    md = cv2.dilate((m > 0).astype(np.uint8), k).astype(np.float32)
    ks = 2 * int(np.ceil(3 * sigma)) + 1
    a = cv2.GaussianBlur(md, (ks, ks), sigma, borderType=cv2.BORDER_CONSTANT)
    a[a < 1e-6] = 0.0
    return np.clip(a, 0, 1)


def harmonise_blend(hc: np.ndarray, den_gray: np.ndarray, rt_gray: np.ndarray, m: np.ndarray, dil: int,
                    sigma: float) -> np.ndarray:
    """Appendix B.3: out = clip(hc + alpha · resize(den − VAE round trip)); untouched where alpha == 0."""
    delta = den_gray.astype(np.float32) - rt_gray.astype(np.float32)
    delta = cv2.resize(delta, (hc.shape[1], hc.shape[0]), interpolation=cv2.INTER_AREA)
    a = feather_alpha(m, dil, sigma)
    out = hc.astype(np.float32) + a * delta
    out = np.clip(np.round(out), 0, 255).astype(np.uint8)
    out[a == 0] = hc[a == 0]
    return out


class Harmoniser:
    def __init__(self, cfg, device: str = "cuda"):
        import torch
        from diffusers import StableDiffusionInpaintPipeline
        self.cfg = cfg; self.dev = device
        self.pipe = StableDiffusionInpaintPipeline.from_pretrained(cfg.generator.model_id, torch_dtype=torch.float16,
                                                                   safety_checker=None, requires_safety_checker=False).to(device)
        self.pipe.set_progress_bar_config(disable=True)

    def __call__(self, img: np.ndarray, poly: np.ndarray, strength: float, seed: int) -> np.ndarray:
        import torch
        from gla.gen.inpaint import prepare
        g = self.cfg.generator
        c, hc, m, im512, m512 = prepare(img, poly, g)
        gen = torch.Generator(self.dev).manual_seed(int(seed))
        with torch.inference_mode():
            den = self.pipe(prompt="", image=im512, mask_image=m512, strength=float(strength), guidance_scale=1.0,
                            num_inference_steps=25, height=g.resolution, width=g.resolution, generator=gen).images[0]
            t = torch.from_numpy(np.asarray(im512, np.float32) / 255.0).permute(2, 0, 1)[None].to(self.dev, torch.float16) * 2 - 1
            rt = self.pipe.vae.decode(self.pipe.vae.encode(t).latent_dist.mode()).sample
        rt = ((rt[0].float().clamp(-1, 1) + 1) / 2 * 255).permute(1, 2, 0).cpu().numpy().mean(2)
        dg = np.asarray(den.convert("RGB"), np.float32).mean(2)
        out_c = harmonise_blend(hc, dg, rt, m, int(g.inference.mask_dilate_px_native), float(g.inference.feather_sigma_px_native))
        out = img.copy(); out[c.y0:c.y0 + c.side, c.x0:c.x0 + c.side] = out_c
        return out


def harm_strength(cfg) -> tuple[float, str]:
    p = P(cfg, "artifacts_dir", "r2", "harm_pilot", "strength.json")
    if p.exists():
        d = json.loads(p.read_text()); return float(d["strength"]), d.get("source", "rated grid (rule 4.6-4)")
    return HARM_DEFAULT, "default 0.35 (no rating before pri 6, rule 4.6-4)"


def run_harm_pilot(cfg, fold: int = 0, n_sites: int = 20, force: bool = False) -> Path:
    from gla.det.yolo import synth_sites
    out = P(cfg, "artifacts_dir", "r2", "harm_pilot")
    grid = out / "harm_pilot_grid.png"
    if grid.exists() and not force:
        return grid
    store.lists(cfg, fold)
    synth = P(cfg, "artifacts_dir", "synth", f"fold{fold}")
    idx = pd.read_parquet(synth / "cp" / "index.parquet").set_index("site_id")
    sites = synth_sites(cfg, fold, n_sites)
    sub = idx.loc[sites].reset_index()
    assert_no_leak(fold, sub.host_patient.values, "harm pilot")
    polys, src = site_polygons_1024(cfg, fold, "train", sub)
    hm = Harmoniser(cfg)
    rows = []
    for r in sub.itertuples():
        cp = cv2.imread(str(synth / "cp" / f"{r.site_id}.png"), cv2.IMREAD_GRAYSCALE)
        from gla.filters.memo import lesion_crop
        tiles = [lesion_crop(cp, (r.x0, r.y0, r.x1, r.y1))]
        for s in HARM_STRENGTHS:
            h = hm(cp, polys[r.site_id], s, derive_seed(cfg.global_seed, fold, f"harm|{r.site_id}"))
            tiles.append(lesion_crop(h, (r.x0, r.y0, r.x1, r.y1)))
        rows.append(np.hstack([cv2.resize(t, (160, 160), interpolation=cv2.INTER_CUBIC) for t in tiles]))
    g = np.vstack(rows)
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(grid), g)
    (out / "README.md").write_text("Harmonisation pilot (rule 4.6-4): rows = 20 fold-0 training sites; columns = CP | "
                                   + " | ".join(f"strength {s}" for s in HARM_STRENGTHS) + f". poly_source={src}.\n"
                                   "Optional human rating: write strength.json {\"strength\": s, \"source\": \"...\"} "
                                   "before pri 6 starts; otherwise 0.35.\n")
    return grid


def run_harm(cfg, fold: int, force: bool = False) -> dict:
    from gla.det.yolo import synth_sites
    from gla.filters.gates import contrast_stat
    out = P(cfg, "artifacts_dir", "synth", f"fold{fold}", "harm")
    if (out / "DONE").exists() and not force:
        print(f"harm f{fold} DONE, skip"); return json.loads((out / "info.json").read_text())
    store.lists(cfg, fold)
    synth = P(cfg, "artifacts_dir", "synth", f"fold{fold}")
    idx = pd.read_parquet(synth / "cp" / "index.parquet").set_index("site_id")
    n = len(store.train_lesions(cfg, fold))
    sites = synth_sites(cfg, fold, 4 * n)
    sub = idx.loc[sites].reset_index()
    assert_no_leak(fold, sub.host_patient.values, "harm")
    polys, src = site_polygons_1024(cfg, fold, "train", sub)
    strength, why = harm_strength(cfg)
    hm = Harmoniser(cfg)
    rows, gates = [], []
    for r in sub.itertuples():
        cp = cv2.imread(str(synth / "cp" / f"{r.site_id}.png"), cv2.IMREAD_GRAYSCALE)
        h = hm(cp, polys[r.site_id], strength, derive_seed(cfg.global_seed, fold, f"harm|{r.site_id}"))
        write_png(out / f"{r.site_id}.png", h)
        m = poly_mask(cp.shape, polys[r.site_id])
        d = np.abs(h.astype(np.int16) - cp.astype(np.int16))
        gates.append(dict(site_id=r.site_id, change_ratio=float((d[m] > cfg.gates.change_delta).mean()) if m.any() else 0.0,
                          contrast_cp=contrast_stat(cp, m), contrast_harm=contrast_stat(h, m)))
        rows.append(dict(site_id=r.site_id, host_filestem=r.host_filestem, host_patient=r.host_patient, scale=r.scale,
                         x0=r.x0, y0=r.y0, x1=r.x1, y1=r.y1, W=r.W, H=r.H))
    write_parquet(out / "index.parquet", pd.DataFrame(rows))
    g = pd.DataFrame(gates); g.to_csv(out / "gates.csv", index=False)
    info = dict(fold=fold, n=len(rows), strength=strength, strength_source=why, poly_source=src,
                change_ratio_median=float(g.change_ratio.median()) if len(g) else None,
                note="memorisation filter not applied (copying intended); gates reported, not used to filter")
    write_json(out / "info.json", info); (out / "DONE").write_text("ok")
    return info


# --------------------------------------------------------------------------------------------- memo recheck
def masked_crop(img: np.ndarray, mask: np.ndarray, box) -> np.ndarray:
    from gla.filters.memo import lesion_crop
    c = lesion_crop(img, box); mc = lesion_crop(mask.astype(np.uint8), box) > 0
    out = c.copy()
    if mc.any() and (~mc).any():
        out[~mc] = np.uint8(np.median(c))
    return out


def run_memo_recheck(cfg, folds=(0, 1, 2)) -> dict:
    """Issue M4: SSCD on lesion-only masked crops (background = crop median) of accepted A3 lesions vs the fold's
    training real lesions; max cosine similarity distribution per fold (1024 scale; synthetic lesion pixels =
    changed pixels |diff − host| > change_delta inside the label box)."""
    from gla.filters.memo import Encoder
    enc = Encoder("sscd", P(cfg, "hf_home"))
    cache = P(cfg, "cache_dir", f"img{cfg.data.cache_long_side}")
    imgs = store.images(cfg).set_index("filestem")
    res, rows = {}, []
    for f in folds:
        les = store.train_lesions(cfg, f)
        assert_no_leak(f, les.patient_id.values, "memo recheck real")
        real = []
        for r in les.itertuples():
            im = cv2.imread(str(cache / f"{r.filestem}.png"), cv2.IMREAD_GRAYSCALE); s = float(imgs.scale1024.loc[r.filestem])
            poly = np.asarray(json.loads(r.poly), float) * s
            real.append(masked_crop(im, poly_mask(im.shape, poly), (r.x0 * s, r.y0 * s, r.x1 * s, r.y1 * s)))
        idx = pd.read_parquet(P(cfg, "artifacts_dir", "synth", f"fold{f}", "diff", "index.parquet"))
        assert_no_leak(f, idx.host_patient.values, "memo recheck synth")
        syn = []
        for r in idx.itertuples():
            im = cv2.imread(str(P(cfg, "artifacts_dir", "synth", f"fold{f}", "diff", f"{r.site_id}.png")), cv2.IMREAD_GRAYSCALE)
            host = cv2.imread(str(cache / f"{r.host_filestem}.png"), cv2.IMREAD_GRAYSCALE)
            m = np.zeros(im.shape, bool)
            x0, y0, x1, y1 = (int(max(0, np.floor(v))) for v in (r.x0, r.y0, r.x1, r.y1))
            m[y0:y1 + 1, x0:x1 + 1] = np.abs(im[y0:y1 + 1, x0:x1 + 1].astype(int) - host[y0:y1 + 1, x0:x1 + 1].astype(int)) > cfg.gates.change_delta
            syn.append(masked_crop(im, m, (r.x0, r.y0, r.x1, r.y1)))
        Er, Es = enc(real), enc(syn)
        sim = Es @ Er.T
        mx = sim.max(1)
        res[f] = dict(n_synth=len(syn), n_real=len(real), max_sim_median=float(np.median(mx)),
                      max_sim_p95=float(np.quantile(mx, 0.95)), max_sim_max=float(mx.max()))
        rows += [dict(fold=f, site_id=s, max_sim=float(v), nn_lesion=str(les.lesion_id.iloc[int(j)]))
                 for s, v, j in zip(idx.site_id, mx, sim.argmax(1))]
    pd.DataFrame(rows).to_csv(P(cfg, "results_dir", "r2", "memo_recheck.csv"), index=False)
    write_json(P(cfg, "results_dir", "r2", "memo_recheck.json"), res)
    return res
