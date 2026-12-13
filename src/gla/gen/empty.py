"""Empty inpaints (base SD inpainting, prompt "", guidance 1.0): training sites (A7 negatives, judge artefacts) and
test-fold fingerprint sites (fp_empty). Base model only -> no fold information beyond training-fold placement."""
from __future__ import annotations

import json

import cv2
import numpy as np
import pandas as pd

from gla.data import store
from gla.data.convert import resize_long
from gla.filters.gates import calibrate, contrast_stat
from gla.gen.inpaint import Inpainter, finish, prepare
from gla.masks.bone import poly_mask
from gla.utils.config import P
from gla.utils.io import write_parquet, write_png
from gla.utils.leak import assert_no_leak, assert_only_test
from gla.utils.manifest import Manifest
from gla.utils.seeds import derive_seed


def empty_keep(contrast: float, calib: dict) -> bool:
    """'Not lesion-like' empty fill. Real lesions have NEGATIVE contrast c = (median ring − median inside)/(IQR+1)
    in this dataset (bright inside), so the corrected rule (PLAN_ROUND2 §6.1, round-1 DEVIATIONS #2) keeps fills with
    c above the real-lesion P95 (contrast_hi): dark or neutral fills are kept, bright lesion-like discs rejected.
    Round 1 used c <= contrast_median (sign error); its stored index files are not rewritten."""
    return bool(np.isfinite(contrast) and contrast > calib["contrast_hi"])


def gen_inputs(prep: list) -> tuple[list, list]:
    """prep rows (site, host, crop, host_crop, mask_native, im512, m512) -> (512 images, 512 masks); the round-1
    crash came from wrong indices here (DEVIATIONS #1)."""
    return [p[5] for p in prep], [p[6] for p in prep]


def run_empty(cfg, fold: int, which: str = "both", limit: int | None = None, inp: Inpainter | None = None,
              batch: int = 8) -> Inpainter:
    store.lists(cfg, fold)
    calib = calibrate(cfg, fold)
    nd = P(cfg, "cache_dir", "native8")
    S = cfg.data.cache_long_side
    todo = []
    if which in ("both", "fp"):
        todo.append(("fp_sites.parquet", "empty_fp"))
    if which in ("both", "train"):
        todo.append(("sites.parquet", "empty"))
    for sites_name, kind in todo:
        out = P(cfg, "artifacts_dir", "synth", f"fold{fold}", kind)
        if (out / "DONE").exists() and not limit:
            print(f"{kind} fold{fold} DONE, skip", flush=True); continue
        sites = pd.read_parquet(P(cfg, "artifacts_dir", "sites", f"fold{fold}", sites_name))
        if kind == "empty_fp":
            assert_only_test(fold, sites.host_patient.values, "empty_fp")
        else:
            assert_no_leak(fold, sites.host_patient.values, "empty")
        if limit:
            sites = sites.head(limit)
        if inp is None:
            inp = Inpainter(cfg, None)
        man = Manifest(out, f"empty_{kind}", cfg, fold=fold)
        rows = []
        for i in range(0, len(sites), batch):
            ch = sites.iloc[i:i + batch]
            prep = []
            for s in ch.itertuples():
                host = cv2.imread(str(nd / f"{s.host_filestem}.png"), cv2.IMREAD_GRAYSCALE)
                prep.append((s, host, *prepare(host, json.loads(s.poly), cfg.generator)))
            seeds = [derive_seed(cfg.global_seed, fold, f"empty|{s.site_id}") for s, *_ in prep]
            # prep rows: (site, host, crop, host_crop, mask_native, im512, m512) -> 512 image + 512 mask
            ims, ms = gen_inputs(prep)
            gens = inp.run(ims, ms, "", 1.0, seeds)
            for (s, host, c, hc, m, _, _), g in zip(prep, gens):
                comp, comp_c = finish(host, c, hc, m, g, cfg.generator)
                cst = contrast_stat(comp_c, m)
                r1024, sc = resize_long(comp, S)
                write_png(out / f"{s.site_id}.png", r1024)
                rows.append(dict(site_id=s.site_id, host_filestem=s.host_filestem, host_patient=s.host_patient,
                                 scale=sc, x0=s.x0 * sc, y0=s.y0 * sc, x1=s.x1 * sc, y1=s.y1 * sc, W=r1024.shape[1],
                                 H=r1024.shape[0], contrast=cst, keep=empty_keep(cst, calib)))
            print(f"{kind} f{fold}: {len(rows)}/{len(sites)}", flush=True)
        idx = pd.DataFrame(rows)
        write_parquet(out / "index.parquet", idx)
        man.add(n=len(idx), kept=int(idx.keep.sum())).write()
        if not limit:
            (out / "DONE").write_text("ok")
    return inp
