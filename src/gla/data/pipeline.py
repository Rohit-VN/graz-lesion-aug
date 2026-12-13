"""`gla data all`: download -> unzip -> inspect -> parse -> convert. Idempotent (DONE markers)."""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

from gla.utils.config import P, repo_path
from gla.utils.io import write_parquet, write_text
from gla.utils.manifest import Manifest

FILES = {"dataset_csv": "dataset.csv", "folder_structure": "folder_structure.zip", "images_part1": "images_part1.zip",
         "images_part2": "images_part2.zip", "images_part3": "images_part3.zip", "images_part4": "images_part4.zip"}


def sh(cmd: str) -> str:
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd}\n{r.stdout}\n{r.stderr}")
    return r.stdout


def download(cfg) -> None:
    raw = P(cfg, "raw_dir"); raw.mkdir(parents=True, exist_ok=True)
    procs = []
    for key, name in FILES.items():
        f = raw / name; spec = cfg.data.files[key]
        if f.exists() and f.stat().st_size == int(spec.bytes):
            continue
        procs.append(subprocess.Popen(["wget", "-q", "-c", "-O", str(f), spec.url]))
    for p in procs:
        p.wait()
    for key, name in FILES.items():
        f = raw / name
        assert f.exists() and f.stat().st_size == int(cfg.data.files[key].bytes), f"size mismatch {f}"
    print("download ok", flush=True)


def unzip(cfg) -> None:
    raw = P(cfg, "raw_dir")
    if (raw / "UNZIP_DONE").exists():
        return
    (raw / "fs").mkdir(exist_ok=True); (raw / "images").mkdir(exist_ok=True)
    sh(f"cd {raw} && unzip -q -o folder_structure.zip -d fs")
    sh(f"cd {raw} && for i in 1 2 3 4; do unzip -q -n images_part$i.zip -d images & done; wait")
    (raw / "UNZIP_DONE").write_text(time.strftime("%c"))
    print("unzip ok", flush=True)


def inspect(cfg) -> None:
    raw = P(cfg, "raw_dir"); out = P(cfg, "results_dir", "reports", "00_structure.txt")
    txt = sh(f"cd {raw} && cat fs/yolov5/meta.yaml; echo; head -3 dataset.csv; echo; "
             f"f=$(grep -l bonelesion fs/supervisely/wrist/ann/*.json | head -1); echo $f; head -c 1500 $f; echo; "
             f"ls fs/supervisely/wrist/ann | wc -l; ls images | wc -l")
    write_text(out, txt)


def parse_and_convert(cfg, limit: int | None = None) -> None:
    from gla.data.convert import convert_all
    from gla.data.parse import parse_all
    meta = P(cfg, "cache_dir", "meta"); meta.mkdir(parents=True, exist_ok=True)
    if (meta / "DONE").exists():
        print("meta DONE, skip", flush=True); return
    man = Manifest(meta, "data", cfg)
    img, les, rep = parse_all(P(cfg, "raw_dir"), cfg.data.target_class)
    stems = img.filestem.tolist()[: limit or None]
    conv = convert_all(P(cfg, "raw_dir", "images"), stems, P(cfg, "cache_dir", "native8"),
                       P(cfg, "cache_dir", f"img{cfg.data.cache_long_side}"), cfg.data.cache_long_side,
                       tuple(cfg.data.window_percentiles))
    assert "error" not in conv.columns or conv.error.isna().all(), conv[conv.get("error").notna()]
    img = img.merge(conv[["filestem", "native_h", "native_w", "scale1024", "bitdepth"]], on="filestem", how="left")
    if limit is None:
        bad = (img.native_h != img.height) | (img.native_w != img.width)
        rep.append(f"size mismatch json vs png: {int(bad.sum())}")
    write_parquet(meta / "images.parquet", img)
    write_parquet(meta / "lesions.parquet", les)
    write_text(meta / "parse_report.txt", "\n".join(rep))
    man.add(n_images=len(img), n_lesions=len(les), report=rep).write()
    if limit is None:
        (meta / "DONE").write_text("ok")
    print("\n".join(rep), flush=True)


def data_all(cfg, limit=None) -> None:
    download(cfg); unzip(cfg); inspect(cfg); parse_and_convert(cfg, limit)


# ===================================================================== ROUND 2 faster restore (PLAN_ROUND2 WP3.1)
def native8_scope(cfg, img, lists: dict) -> set[str]:
    """data.native8_scope = lesion_and_hosts: positives ∪ hosts ∪ fp_hosts of all folds + 300 random training-fold
    negatives per fold (CP-null donors, mkrng(.., 'cpnull_src'))."""
    from gla.utils.seeds import rng as mkrng
    if str(cfg.data.get("native8_scope", "all")) != "lesion_and_hosts":
        return set(img.filestem)
    out = set()
    for f, L in lists.items():
        out |= set(L["positives"]) | set(L["hosts"]) | set(L["fp_hosts"])
        neg = sorted(L["negatives"])
        out |= {neg[i] for i in mkrng(cfg.global_seed, f, "cpnull_src").permutation(len(neg))[:300]}
    return out


def cpnull_donors(cfg, fold: int, lists: dict) -> list[str]:
    from gla.utils.seeds import rng as mkrng
    neg = sorted(lists[fold]["negatives"])
    return [neg[i] for i in mkrng(cfg.global_seed, fold, "cpnull_src").permutation(len(neg))[:300]]


def data_r2(cfg) -> dict:
    """Round-2 VM data restore: download -> unzip -> parse (checked against the uploaded mirror meta) -> splits
    (recomputed in memory, asserted byte-identical to the uploaded mirror fold{f}.json; abort otherwise) -> convert
    (img1024 for all images, native8 only for the scope). Wall times -> results/r2/timing_restore.json."""
    import json
    import numpy as np
    import pandas as pd
    from gla.data.convert import convert_all
    from gla.data.parse import parse_all
    from gla.data.splits import build_lists, search_folds
    from gla.utils.io import write_json
    t = {}; t0 = time.time()
    done = P(cfg, "cache_dir", "R2_DATA_DONE")
    if done.exists():
        print("r2 data DONE, skip", flush=True); return json.loads(done.read_text())
    download(cfg); t["download_s"] = round(time.time() - t0, 1)
    unzip(cfg); t["unzip_s"] = round(time.time() - t0 - sum(t.values()), 1)
    t1 = time.time()
    meta = P(cfg, "cache_dir", "meta")
    img_ref = pd.read_parquet(meta / "images.parquet"); les_ref = pd.read_parquet(meta / "lesions.parquet")
    img, les, _ = parse_all(P(cfg, "raw_dir"), cfg.data.target_class)
    cols = [c for c in img.columns if c in img_ref.columns]
    a = img[cols].sort_values("filestem").reset_index(drop=True); b = img_ref[cols].sort_values("filestem").reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_dtype=False)
    pd.testing.assert_frame_equal(les.reset_index(drop=True), les_ref.reset_index(drop=True), check_dtype=False)
    t["parse_s"] = round(time.time() - t1, 1); t1 = time.time()
    seed, score, pf, _ = search_folds(img_ref, cfg.splits.n_folds, cfg.splits.seed_search)
    lists = build_lists(img_ref, pf, cfg)
    for f, L in lists.items():
        ref = P(cfg, "cache_dir", "splits", f"fold{f}.json").read_bytes()
        mine = json.dumps(L, indent=2, sort_keys=True, default=str).encode()
        if mine != ref:
            raise SystemExit(f"ABORT: recomputed splits fold{f}.json differ from the mirror copy (library versions?)")
    fr = pd.read_parquet(P(cfg, "cache_dir", "splits", "folds.parquet"))
    pd.testing.assert_frame_equal(pf.sort_values("patient_id").reset_index(drop=True),
                                  fr.sort_values("patient_id").reset_index(drop=True), check_dtype=False)
    t["splits_s"] = round(time.time() - t1, 1); t["splits_seed"] = int(seed); t1 = time.time()
    scope = native8_scope(cfg, img_ref, lists)
    conv = convert_all(P(cfg, "raw_dir", "images"), img_ref.filestem.tolist(), P(cfg, "cache_dir", "native8"),
                       P(cfg, "cache_dir", f"img{cfg.data.cache_long_side}"), cfg.data.cache_long_side,
                       tuple(cfg.data.window_percentiles), native_stems=scope)
    assert "error" not in conv.columns or conv.error.isna().all()
    m = conv.set_index("filestem").scale1024.reindex(img_ref.filestem).to_numpy(float)
    ok = np.isclose(m, img_ref.scale1024.to_numpy(float), atol=1e-9) | np.isnan(m)
    assert ok.all(), f"scale1024 mismatch for {int((~ok).sum())} images"
    t["convert_s"] = round(time.time() - t1, 1); t["n_native8"] = len(scope); t["n_img1024"] = len(conv)
    t["total_s"] = round(time.time() - t0, 1)
    write_json(P(cfg, "results_dir", "r2", "timing_restore.json"), t)
    done.write_text(json.dumps(t))
    return t
