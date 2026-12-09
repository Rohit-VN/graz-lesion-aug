"""Sites (train + fingerprint) and Poisson copy-paste / hard-paste artefacts for one fold.

Outputs (artifacts_dir):
  sites/fold{f}/sites.parquet, fp_sites.parquet, placement.json, qa.png
  synth/fold{f}/{cp,hardpaste}/<site_id>.png   (composited host at cache resolution, long side 1024)
  synth/fold{f}/{cp,hardpaste}/index.parquet   (site_id, host, box at 1024 in xyxy, scale)
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from gla.data import store
from gla.data.convert import resize_long
from gla.gen.composite import poisson_paste
from gla.masks.bone import poly_mask
from gla.masks.placement import Placer, make_sites
from gla.utils.config import P
from gla.utils.io import write_json, write_parquet, write_png
from gla.utils.leak import assert_no_leak, assert_only_test
from gla.utils.manifest import Manifest
from gla.utils.seeds import rng as mkrng


def _k(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def run_sites(cfg, fold: int, force: bool = False, n_sites: int | None = None, start_index: int = 0,
              out_name: str = "sites.parquet") -> None:
    out = P(cfg, "artifacts_dir", "sites", f"fold{fold}")
    if (out / "DONE").exists() and not force and out_name == "sites.parquet":
        print(f"sites fold{fold} DONE, skip"); return
    man = Manifest(out, "sites", cfg, fold=fold)
    L = store.lists(cfg, fold)
    img = store.images(cfg)
    les = store.train_lesions(cfg, fold)
    assert_no_leak(fold, les.patient_id.values, "sites.sources")
    hosts = L["hosts"]
    assert_no_leak(fold, img.set_index("filestem").patient_id.loc[hosts].values, "sites.hosts")
    placer = Placer(cfg, P(cfg, "cache_dir", "native8"), img, les, mkrng(cfg.global_seed, fold, f"sites{start_index}"))
    n = n_sites or cfg.placement.sites_per_fold
    sites = make_sites(placer, hosts, n, prefix=f"f{fold}s" if start_index == 0 else f"f{fold}x")
    assert_no_leak(fold, sites.host_patient.values, "sites")
    sites["fold"] = fold
    write_parquet(out / out_name, sites)
    st_train = dict(placer.stats)
    info = dict(fold=fold, n_sources=len(les), tau_bone=placer.tau_bone, area_bounds=placer.area_bounds,
                source_overlaps=placer.L.bone_overlap.round(3).tolist(), stats_train=st_train,
                reg_acceptance=st_train["reg_ok"] / max(1, st_train["reg_try"]),
                method_counts=sites.method.value_counts().to_dict())
    if out_name == "sites.parquet":
        # fingerprint sites: training-fold sources -> TEST-fold hosts (one site per fp host); test-side artefact
        placer.stats = dict(reg_try=0, reg_ok=0, kde=0, failed=0)
        placer.rng = mkrng(cfg.global_seed, fold, "fp_sites")
        fp = make_sites(placer, L["fp_hosts"], cfg.placement.fingerprint_sites_per_fold, prefix=f"f{fold}fp",
                        one_per_host=True)
        assert_only_test(fold, fp.host_patient.values, "fp_sites")
        fp["fold"] = fold
        write_parquet(out / "fp_sites.parquet", fp)
        info["stats_fp"] = dict(placer.stats); info["n_fp_sites"] = len(fp)
        write_json(out / "placement.json", info)
        _qa_figure(placer, sites, out / "qa.png")
        man.add(**{k: v for k, v in info.items() if k != "source_overlaps"}).write()
        (out / "DONE").write_text("ok")
    print(json.dumps({k: v for k, v in info.items() if k != "source_overlaps"}, default=str))


def _qa_figure(placer, sites, path, n=12):
    tiles = []
    for _, s in sites.head(n).iterrows():
        h = placer.get(s.host_filestem).native
        poly = np.asarray(json.loads(s.poly))
        c = cv2.cvtColor(h, cv2.COLOR_GRAY2BGR)
        cv2.polylines(c, [np.round(poly).astype(np.int32).reshape(-1, 1, 2)], True, (0, 0, 255), 2)
        b = cv2.resize(placer.get(s.host_filestem).bone.astype(np.uint8) * 60, h.shape[::-1])
        c[..., 1] = np.clip(c[..., 1].astype(int) + b, 0, 255)
        tiles.append(cv2.resize(c, (256, 448)))
    while len(tiles) % 6:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack(rows))


def warp_source(cfg, src8: np.ndarray, A: np.ndarray, host_shape) -> np.ndarray:
    H, W = host_shape
    return cv2.warpAffine(src8, np.asarray(A, np.float64)[:2], (W, H), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)


def cp_one(cfg, site: pd.Series, native_dir: Path):
    """Returns (cp_native, hardpaste_native, mask_native)."""
    host = cv2.imread(str(native_dir / f"{site.host_filestem}.png"), cv2.IMREAD_GRAYSCALE)
    src = cv2.imread(str(native_dir / f"{site.src_filestem}.png"), cv2.IMREAD_GRAYSCALE)
    A = np.asarray(json.loads(site.A))
    warped = warp_source(cfg, src, A, host.shape)
    m = poly_mask(host.shape, json.loads(site.poly)).astype(np.uint8)
    md = cv2.dilate(m, _k(int(cfg.generator.inference.mask_dilate_px_native)))
    hard = host.copy(); hard[md > 0] = warped[md > 0]
    ys, xs = np.where(md > 0)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    # crop with margin (seamlessClone needs the ROI strictly inside dst)
    mg = max(8, int(0.5 * max(x1 - x0, y1 - y0)))
    cx0, cy0 = max(0, x0 - mg), max(0, y0 - mg)
    cx1, cy1 = min(host.shape[1], x1 + mg + 1), min(host.shape[0], y1 + mg + 1)
    hc, wc, mc = host[cy0:cy1, cx0:cx1], warped[cy0:cy1, cx0:cx1], md[cy0:cy1, cx0:cx1]
    bx, by, bw, bh = cv2.boundingRect(mc)
    try:
        pc = poisson_paste(wc, mc, hc, (bx + bw // 2, by + bh // 2))
        cp = host.copy(); cp[cy0:cy1, cx0:cx1] = pc
    except cv2.error:
        cp = hard.copy()
    return cp, hard, m


def run_cp(cfg, fold: int, force: bool = False, sites_name: str = "sites.parquet") -> None:
    out = P(cfg, "artifacts_dir", "synth", f"fold{fold}")
    done = out / f"CP_DONE_{sites_name.split('.')[0]}"
    if done.exists() and not force:
        print(f"cp fold{fold} DONE, skip"); return
    man = Manifest(out, "cp", cfg, fold=fold)
    store.lists(cfg, fold)
    sites = pd.read_parquet(P(cfg, "artifacts_dir", "sites", f"fold{fold}", sites_name))
    assert_no_leak(fold, sites.host_patient.values, "cp")
    nd = P(cfg, "cache_dir", "native8")
    S = cfg.data.cache_long_side
    rows = []
    for _, s in sites.iterrows():
        cp, hard, m = cp_one(cfg, s, nd)
        for kind, im in (("cp", cp), ("hardpaste", hard)):
            r, sc = resize_long(im, S)
            write_png(out / kind / f"{s.site_id}.png", r)
        rows.append(dict(site_id=s.site_id, host_filestem=s.host_filestem, host_patient=s.host_patient, scale=sc,
                         x0=s.x0 * sc, y0=s.y0 * sc, x1=s.x1 * sc, y1=s.y1 * sc, W=r.shape[1], H=r.shape[0]))
    idx = pd.DataFrame(rows)
    for kind in ("cp", "hardpaste"):
        p = out / kind / "index.parquet"
        old = pd.read_parquet(p) if p.exists() and sites_name != "sites.parquet" else None
        write_parquet(p, idx if old is None else pd.concat([old, idx]).drop_duplicates("site_id"))
    man.add(n=len(idx)).write(f"manifest_cp_{sites_name.split('.')[0]}.json")
    done.write_text("ok")
    print(f"cp fold{fold}: {len(idx)} sites")
