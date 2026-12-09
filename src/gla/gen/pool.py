"""LoRA diffusion candidates at placement sites -> label-integrity gates + memorisation -> random passer per site.

  pilot (F2, fold 0, G2 rule):  artifacts/pilot/fold0/{cands.parquet, configs.json, g2.json, grid_*.png}
  pool  (F3, G3 rule):          artifacts/synth/fold{f}/diff/{<site>.png, index.parquet, funnel.json}, diff_order.json

Everything here uses training-fold material only (sites on training hosts, banks from training-fold lesions)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from gla.data import store
from gla.data.convert import resize_long
from gla.filters.gates import calibrate, evaluate, seam_score
from gla.filters.memo import Encoder, build_bank, lesion_crop
from gla.gen.inpaint import Inpainter, finish, prepare
from gla.masks.bone import bone_native, poly_mask
from gla.utils.config import P
from gla.utils.io import write_json, write_parquet, write_png
from gla.utils.leak import assert_no_leak
from gla.utils.manifest import Manifest
from gla.utils.seeds import derive_seed


class _HostCache:
    def __init__(self, cfg, n: int = 64):
        self.cfg = cfg; self.nd = P(cfg, "cache_dir", "native8"); self.d = {}; self.n = n

    def get(self, stem):
        if stem not in self.d:
            if len(self.d) >= self.n:
                self.d.pop(next(iter(self.d)))
            im = cv2.imread(str(self.nd / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
            self.d[stem] = (im, bone_native(im, self.cfg.masks))
        return self.d[stem]


def encoders(cfg, dino: bool = True):
    mdir = P(cfg, "artifacts_dir", "models")
    return Encoder("sscd", mdir), (Encoder("dinov2", mdir) if dino else None)


def generate(cfg, fold: int, sites: pd.DataFrame, inp: Inpainter, guidance: float, n_cand: int, enc_sscd, bank: dict,
             calib: dict, tag: str, keep_dir: Path | None = None, enc_dino=None, chunk: int = 4, log=print):
    """Generate n_cand candidates per site, gate them, memorisation check. Returns (cands_df, accepted_payload).
    accepted_payload[(site_id, k)] = dict(native composite, gate box native, crop) for accepted candidates."""
    assert_no_leak(fold, sites.host_patient.values, f"generate {tag}")
    hc_cache = _HostCache(cfg)
    g = cfg.generator
    rows, payload = [], {}
    t0 = time.time()
    for i in range(0, len(sites), chunk):
        ch = sites.iloc[i:i + chunk]
        preps, ims, mks, seeds = [], [], [], []
        for s in ch.itertuples():
            host, bone = hc_cache.get(s.host_filestem)
            c, hcrop, m, im512, m512 = prepare(host, json.loads(s.poly), g)
            preps.append((s, host, bone, c, hcrop, m))
            for k in range(n_cand):
                ims.append(im512); mks.append(m512)
                seeds.append(derive_seed(cfg.global_seed, fold, f"diff|{tag}|{s.site_id}|{k}"))
        outs = inp.run(ims, mks, g.prompt, guidance, seeds)
        crops_mem, meta = [], []
        for j, (s, host, bone, c, hcrop, m) in enumerate(preps):
            bone_c = bone[c.y0:c.y0 + c.side, c.x0:c.x0 + c.side]
            for k in range(n_cand):
                gi = outs[j * n_cand + k]
                comp, comp_c = finish(host, c, hcrop, m, gi, g)
                gr = evaluate(comp_c, hcrop, m, bone_c, calib, cfg.gates)
                bx = (gr.box[0] + c.x0, gr.box[1] + c.y0, gr.box[2] + c.x0, gr.box[3] + c.y0)
                lc = lesion_crop(comp, bx)
                crops_mem.append(lc)
                meta.append((s, k, gr, bx, comp, c, lc))
        E = enc_sscd(crops_mem)
        sims = E @ bank["E"].T
        ED = enc_dino(crops_mem) if enc_dino is not None else None
        for q, (s, k, gr, bx, comp, c, lc) in enumerate(meta):
            j = int(np.argmax(sims[q])); ms = float(sims[q, j])
            memo_rej = ms >= float(bank["tau"])
            d = dict(site_id=s.site_id, cand=k, seed=int(seeds[q]), host_filestem=s.host_filestem,
                     host_patient=int(s.host_patient), src_lesion=s.lesion_id, **{kk: v for kk, v in gr.dict().items()
                                                                                    if kk != "box"},
                     bx0=bx[0], by0=bx[1], bx1=bx[2], by1=bx[3], memo_sim=ms, memo_nn=str(bank["lesion_ids"][j]),
                     memo_reject=bool(memo_rej), accepted=bool(gr.passed and not memo_rej))
            if ED is not None:
                d["dino_sim"] = float((ED[q] @ bank["E_dino"].T).max()) if "E_dino" in bank else np.nan
            rows.append(d)
            if keep_dir is not None:
                write_png(Path(keep_dir) / f"{s.site_id}_{k}.png", cv2.resize(lc, (128, 128), interpolation=cv2.INTER_AREA))
            if d["accepted"]:
                payload[(s.site_id, k)] = dict(comp=comp, box=bx, emb_dino=None if ED is None else ED[q], crop=lc)
        log(f"[{tag}] {min(i + chunk, len(sites))}/{len(sites)} sites, {len(rows)} cands, "
            f"acc {sum(r['accepted'] for r in rows)}, {(time.time() - t0) / 60:.1f} min")
    return pd.DataFrame(rows), payload


def real_crops(cfg, fold: int):
    les = store.train_lesions(cfg, fold)
    assert_no_leak(fold, les.patient_id.values, "real_crops")
    nd = P(cfg, "cache_dir", "native8")
    out = []
    for r in les.itertuples():
        im = cv2.imread(str(nd / f"{r.filestem}.png"), cv2.IMREAD_GRAYSCALE)
        out.append(lesion_crop(im, (r.x0, r.y0, r.x1, r.y1)))
    return out, les.patient_id.values


def c2st_auc(E_real, g_real, E_syn, g_syn, seed: int = 0) -> float:
    """Grouped 5-fold logistic-regression C2ST (real vs synthetic) on L2-normalised embeddings -> pooled AUC."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    X = np.concatenate([E_real, E_syn]); y = np.r_[np.zeros(len(E_real)), np.ones(len(E_syn))]
    grp = np.r_[[f"r{p}" for p in g_real], [f"s{p}" for p in g_syn]]
    if len(E_syn) < 5 or len(E_real) < 5:
        return float("nan")
    ns = min(5, len(set(grp[y == 0])), len(set(grp[y == 1])))
    if ns < 2:
        return float("nan")
    sc = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(ns, shuffle=True, random_state=seed).split(X, y, grp):
        clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(X[tr], y[tr])
        sc[te] = clf.predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, sc))


def diversity(E: np.ndarray) -> float:
    if len(E) < 2:
        return 0.0
    S = E @ E.T
    iu = np.triu_indices(len(E), 1)
    return float(np.mean(1 - S[iu]))


def cp_seams(cfg, fold: int, sites: pd.DataFrame) -> np.ndarray:
    from gla.gen.cp import cp_one
    nd = P(cfg, "cache_dir", "native8")
    out = []
    for _, s in sites.iterrows():
        cp, _, m = cp_one(cfg, s, nd)
        host = cv2.imread(str(nd / f"{s.host_filestem}.png"), cv2.IMREAD_GRAYSCALE)
        out.append(seam_score(cp, host, m))
    return np.array(out)


def config_metrics(cands: pd.DataFrame, payload: dict, calib: dict, enc_sscd, E_real_dino, g_real, cp_seam_p95) -> dict:
    n_sites = cands.site_id.nunique()
    acc = cands[cands.accepted]
    m = dict(n_cands=len(cands), n_sites=n_sites,
             gate_pass=float(cands.passed.mean()),
             site_pass=float(acc.site_id.nunique() / max(1, n_sites)),
             memo_reject=float(cands.memo_reject.mean()),
             memo_reject_among_gate_pass=float(cands[cands.passed].memo_reject.mean()) if cands.passed.any() else float("nan"),
             contrast_median=float(acc.contrast.median()) if len(acc) else float("nan"),
             seam_median=float(acc.seam.median()) if len(acc) else float("nan"),
             p_change=float(cands.p_change.mean()), p_contrast=float(cands.p_contrast.mean()),
             p_box=float(cands.p_box.mean()), p_bone=float(cands.p_bone.mean()))
    keys = [(r.site_id, r.cand) for r in acc.itertuples()]
    if keys:
        Es = enc_sscd([payload[k]["crop"] for k in keys])
        m["diversity"] = diversity(Es)
        Ed = np.stack([payload[k]["emb_dino"] for k in keys])
        m["c2st_auc"] = c2st_auc(E_real_dino, g_real, Ed, acc.site_id.values)
    else:
        m["diversity"] = 0.0; m["c2st_auc"] = float("nan")
    fails = []
    if not m["memo_reject"] <= 0.30: fails.append("memorisation")
    if not m["site_pass"] >= 0.30: fails.append("pass")
    if not (calib["contrast_q25"] <= m["contrast_median"] <= calib["contrast_q75"]): fails.append("contrast")
    if not m["seam_median"] <= cp_seam_p95: fails.append("seam")
    if not m["c2st_auc"] <= 0.95: fails.append("c2st")
    m["fails"] = fails; m["eligible"] = not fails
    m["score"] = m["site_pass"] * m["diversity"]
    return m


def _grid(payload_keys, keep_dir: Path, out: Path, n: int = 24):
    tiles = [cv2.imread(str(keep_dir / f"{s}_{k}.png"), cv2.IMREAD_GRAYSCALE) for s, k in payload_keys[:n]]
    tiles = [t for t in tiles if t is not None]
    if not tiles:
        return
    while len(tiles) % 8:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(out), np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]))


def run_pilot(cfg, fold: int = 0, force: bool = False, log=print) -> dict:
    """F2 mini-sweep + automatic G2 rule (incl. one automatic retry)."""
    from gla.gen.train_lesion_lora import run_lora
    out = P(cfg, "artifacts_dir", "pilot", f"fold{fold}")
    if (out / "g2.json").exists() and not force:
        log("pilot DONE, skip"); return json.loads((out / "g2.json").read_text())
    store.lists(cfg, fold)
    pc = cfg.generator.inference.pilot
    sites = pd.read_parquet(P(cfg, "artifacts_dir", "sites", f"fold{fold}", "sites.parquet")).head(int(pc.stage1_sites))
    calib = calibrate(cfg, fold)
    enc_s, enc_d = encoders(cfg)
    bank = build_bank(cfg, fold, enc_s, enc_d)
    rc, g_real = real_crops(cfg, fold)
    E_real_d = enc_d(rc)
    seams = cp_seams(cfg, fold, sites)
    cp_p95 = float(np.nanquantile(seams, 0.95))
    log(f"calib {json.dumps({k: v for k, v in calib.items() if k != 'contrast_real'})} tau={bank['tau']:.3f} "
        f"cp_seam_p95={cp_p95:.3f}")
    man = Manifest(out, "pilot", cfg, fold=fold)
    results, all_c = {}, []

    def sweep(configs, cfg_run):
        for name, (lora_dir, gs) in configs.items():
            if name in results:
                continue
            inp = Inpainter(cfg_run, lora_dir)
            kd = out / "cands" / name
            c, pay = generate(cfg_run, fold, sites, inp, gs, int(pc.candidates), enc_s, bank, calib, f"pilot_{name}",
                              keep_dir=kd, enc_dino=enc_d, log=log)
            del inp
            import torch; torch.cuda.empty_cache()
            c["config"] = name; all_c.append(c)
            m = config_metrics(c, pay, calib, enc_s, E_real_d, g_real, cp_p95)
            m.update(lora=str(lora_dir), guidance=gs)
            results[name] = m
            _grid(sorted(pay.keys()), kd, out / f"grid_{name}.png")
            log(f"{name}: {json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()})}")
            write_json(out / "configs.json", results)

    lroot = P(cfg, "artifacts_dir", "lora", f"fold{fold}")
    base = {f"s{st}_g{gs:g}": (lroot / f"step{st}", float(gs)) for st in (400, 800) for gs in cfg.generator.inference.guidance_pilot}
    sweep(base, cfg)
    decision = dict(stage="initial")
    elig = {k: v for k, v in results.items() if v["eligible"]}
    retry = None
    if not elig:
        from collections import Counter
        cnt = Counter(f for v in results.values() for f in v["fails"])
        if cnt["memorisation"] >= max(1, max(cnt["pass"], cnt["contrast"], cnt["seam"], cnt["c2st"])):
            retry = "memorisation"
            rcfg = {f"r_s300_g{gs:g}": (lroot / "step300", float(gs)) for gs in cfg.generator.inference.guidance_pilot}
            sweep(rcfg, cfg)
        elif cnt["pass"] + cnt["contrast"] >= cnt["seam"] + cnt["c2st"]:
            retry = "pass_contrast"
            from omegaconf import OmegaConf
            cfg2 = OmegaConf.merge(cfg, OmegaConf.create({"generator": {"lesion_loss_weight": 4.0}}))
            run_lora(cfg2, fold, 800, [800], tag="_lw4")
            sweep({"r_lw4_s800_g7.5": (P(cfg, "artifacts_dir", "lora", f"fold{fold}_lw4") / "step800", 7.5)}, cfg2)
        else:
            retry = "seam_c2st"
            from omegaconf import OmegaConf
            cfg2 = OmegaConf.merge(cfg, OmegaConf.create({"generator": {"inference": {
                "mask_dilate_px_native": 5, "feather_sigma_px_native": 3.0}}}))
            sweep({f"r_d5f3_{k}": v for k, v in base.items()}, cfg2)
        decision["retry"] = retry; decision["retry_counts"] = dict(cnt)
        elig = {k: v for k, v in results.items() if v["eligible"]}
    if elig:
        def key(kv):
            k, v = kv
            st = int(Path(v["lora"]).name.replace("step", ""))
            return (-v["score"], st, v["guidance"])
        name, best = sorted(elig.items(), key=key)[0]
        decision.update(outcome="diffusion", chosen=name, lora_dir_name=Path(best["lora"]).parent.name,
                        steps=int(Path(best["lora"]).name.replace("step", "")), guidance=best["guidance"],
                        retry_cfg=retry if name.startswith("r_") else None)
    else:
        decision.update(outcome="fallback")
    decision.update(cp_seam_p95=cp_p95, tau=float(bank["tau"]), tau_A=float(bank["tau_A"]), tau_B=float(bank["tau_B"]),
                    calib={k: v for k, v in calib.items() if k != "contrast_real"}, configs=results,
                    time=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    write_parquet(out / "cands.parquet", pd.concat(all_c, ignore_index=True))
    man.add(decision={k: v for k, v in decision.items() if k != "configs"}).write()
    write_json(out / "g2.json", decision)
    log("G2 " + json.dumps({k: v for k, v in decision.items() if k != "configs"}))
    return decision


def _gen_cfg(cfg, g2: dict):
    from omegaconf import OmegaConf
    over = {}
    if g2.get("retry_cfg") == "seam_c2st":
        over = {"generator": {"inference": {"mask_dilate_px_native": 5, "feather_sigma_px_native": 3.0}}}
    if g2.get("retry_cfg") == "pass_contrast":
        over = {"generator": {"lesion_loss_weight": 4.0}}
    return OmegaConf.merge(cfg, OmegaConf.create(over)) if over else cfg


def _pool_sites(cfg, fold, inp, cfg_g, g2, sites, enc_s, bank, calib, out, tag, log):
    c, pay = generate(cfg_g, fold, sites, inp, float(g2["guidance"]), int(cfg.generator.inference.candidates_per_site),
                      enc_s, bank, calib, tag, log=log)
    S = cfg.data.cache_long_side
    rows = []
    for s in sites.itertuples():
        ks = sorted(k for (sid, k) in pay if sid == s.site_id)
        if not ks:
            continue
        r = np.random.default_rng(derive_seed(cfg.global_seed, fold, f"choose|{s.site_id}"))
        k = ks[int(r.integers(len(ks)))]
        p = pay[(s.site_id, k)]
        im, sc = resize_long(p["comp"], S)
        write_png(out / f"{s.site_id}.png", im)
        bx = p["box"]
        rows.append(dict(site_id=s.site_id, cand=k, host_filestem=s.host_filestem, host_patient=int(s.host_patient),
                         scale=sc, x0=bx[0] * sc, y0=bx[1] * sc, x1=bx[2] * sc, y1=bx[3] * sc, W=im.shape[1], H=im.shape[0]))
    return c, pd.DataFrame(rows)


def run_pool(cfg, fold: int, force: bool = False, log=print) -> dict:
    """F3: diffusion pool for one fold with the G2 config + automatic G3 rule."""
    from gla.gen.cp import run_cp, run_sites
    from gla.gen.train_lesion_lora import run_lora
    g2 = json.loads(P(cfg, "artifacts_dir", "pilot", "fold0", "g2.json").read_text())
    assert g2["outcome"] == "diffusion", "G2 fallback: no diffusion pool"
    out = P(cfg, "artifacts_dir", "synth", f"fold{fold}", "diff")
    if (out / "DONE").exists() and not force:
        log(f"pool fold{fold} DONE, skip"); return json.loads((out / "funnel.json").read_text())
    store.lists(cfg, fold)
    cfg_g = _gen_cfg(cfg, g2)
    n = len(store.train_lesions(cfg, fold)); need = 4 * n
    calib = calibrate(cfg, fold)
    enc_s, _ = encoders(cfg, dino=False)
    bank = build_bank(cfg, fold, enc_s, None)
    lname = g2["lora_dir_name"].replace("fold0", f"fold{fold}")
    steps = int(g2["steps"])
    ldir = P(cfg, "artifacts_dir", "lora", lname, f"step{steps}")
    if not (ldir / "DONE").exists():
        tag = lname.replace(f"fold{fold}", "")
        run_lora(_gen_cfg(cfg, g2), fold, steps, [steps], tag=tag)
    man = Manifest(out, "pool", cfg, fold=fold, inputs=dict(lora=str(ldir), guidance=g2["guidance"]))
    sites = pd.read_parquet(P(cfg, "artifacts_dir", "sites", f"fold{fold}", "sites.parquet"))
    funnel = dict(fold=fold, n_real=n, need=need, steps=steps, guidance=g2["guidance"], events=[])
    inp = Inpainter(cfg_g, ldir)
    c, idx = _pool_sites(cfg, fold, inp, cfg_g, g2, sites, enc_s, bank, calib, out, "pool", log)
    cands = [c]
    memo_rate = float(c.memo_reject.mean())
    if memo_rate > 0.5 and steps > 300:
        funnel["events"].append(f"memo_reject {memo_rate:.3f} > 0.5 -> regenerate with 300-step adapter")
        del inp
        ldir = P(cfg, "artifacts_dir", "lora", lname, "step300")
        if not (ldir / "DONE").exists():
            run_lora(_gen_cfg(cfg, g2), fold, 300, [300], tag=lname.replace(f"fold{fold}", "") + "_s300")
            ldir = P(cfg, "artifacts_dir", "lora", lname + "_s300", "step300")
        for f in out.glob("*.png"):
            f.unlink()
        inp = Inpainter(cfg_g, ldir)
        c, idx = _pool_sites(cfg, fold, inp, cfg_g, g2, sites, enc_s, bank, calib, out, "pool300", log)
        cands = [c]
        funnel["steps"] = 300
    if len(idx) < need:
        funnel["events"].append(f"accepted {len(idx)} < 4n={need} -> 150 extra sites")
        xs = P(cfg, "artifacts_dir", "sites", f"fold{fold}", "sites_extra.parquet")
        if not xs.exists():
            run_sites(cfg, fold, force=True, n_sites=int(cfg.placement.extra_sites_if_short), start_index=1,
                      out_name="sites_extra.parquet")
        run_cp(cfg, fold, sites_name="sites_extra.parquet")
        sx = pd.read_parquet(xs)
        c2, idx2 = _pool_sites(cfg, fold, inp, cfg_g, g2, sx, enc_s, bank, calib, out, "pool_extra", log)
        cands.append(c2); idx = pd.concat([idx, idx2], ignore_index=True)
        if len(idx) < need:
            funnel["events"].append(f"still {len(idx)} < {need} -> k = {len(idx)} for A2 and A3 (matched)")
    C = pd.concat(cands, ignore_index=True)
    write_parquet(out / "cands.parquet", C)
    write_parquet(out / "index.parquet", idx)
    order = idx.site_id.tolist()
    write_json(P(cfg, "artifacts_dir", "synth", f"fold{fold}", "diff_order.json"), order)
    funnel.update(n_cands=len(C), n_sites=int(C.site_id.nunique()), p_change=int(C.p_change.sum()),
                  p_contrast=int(C.p_contrast.sum()), p_box=int(C.p_box.sum()), p_bone=int(C.p_bone.sum()),
                  gates_passed=int(C.passed.sum()), memo_reject=int(C.memo_reject.sum()),
                  memo_reject_rate=float(C.memo_reject.mean()), accepted_cands=int(C.accepted.sum()),
                  accepted_sites=len(idx), k_used=min(len(idx), need), tau=float(bank["tau"]))
    write_json(out / "funnel.json", funnel)
    man.add(**{k: v for k, v in funnel.items() if k != "events"}).write()
    (out / "DONE").write_text("ok")
    log(f"pool fold{fold}: {json.dumps(funnel)}")
    return funnel
