"""YOLO11 harness: arm dataset builder (symlink oversampling, nc=1), resume-safe trainer, blind predictor."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from gla.data import store
from gla.utils.config import P
from gla.utils.io import file_sha, list_sha, write_json, write_parquet, write_text
from gla.utils.leak import assert_no_leak, assert_only_test
from gla.utils.manifest import Manifest


def _yolo_line(x0, y0, x1, y1, W, H) -> str:
    cx, cy = (x0 + x1) / 2 / W, (y0 + y1) / 2 / H
    w, h = (x1 - x0) / W, (y1 - y0) / H
    return f"0 {np.clip(cx, 0, 1):.6f} {np.clip(cy, 0, 1):.6f} {np.clip(w, 0, 1):.6f} {np.clip(h, 0, 1):.6f}"


def diff_order(cfg, fold: int) -> list[str] | None:
    p = P(cfg, "artifacts_dir", "synth", f"fold{fold}", "diff_order.json")
    return json.loads(p.read_text()) if p.exists() else None


def synth_sites(cfg, fold: int, k: int) -> list[str]:
    """First k sites of diff_order (paired across CP/diff/empty). Without a diffusion pool (fallback), site order."""
    order = diff_order(cfg, fold)
    if order is None:
        g2 = P(cfg, "artifacts_dir", "pilot", "fold0", "g2.json")
        if not (g2.exists() and json.loads(g2.read_text()).get("outcome") == "fallback"):
            raise RuntimeError(f"fold {fold}: no diff_order yet and G2 is not 'fallback' -> paired arms must wait")
        order = pd.read_parquet(P(cfg, "artifacts_dir", "sites", f"fold{fold}", "sites.parquet")).site_id.tolist()
    return order[:k]


def build_arm(cfg, arm: str, fold: int, limit: int | None = None, out_root: Path | None = None) -> Path:
    spec = cfg.arms[arm]
    root = Path(out_root or P(cfg, "work_dir", "arms", f"{arm}_f{fold}"))
    img_dir, lab_dir = root / "images", root / "labels"
    for d in (img_dir, lab_dir):
        d.mkdir(parents=True, exist_ok=True)
    L = store.lists(cfg, fold)
    imgs = store.images(cfg).set_index("filestem")
    les = store.train_lesions(cfg, fold)
    cache = P(cfg, "cache_dir", f"img{cfg.data.cache_long_side}")
    synth_root = P(cfg, "artifacts_dir", "synth", f"fold{fold}")
    entries: list[tuple[str, Path, list[str]]] = []  # (name, src image, label lines)

    pos = L["positives"]; neg = L["negatives"]
    assert_no_leak(fold, imgs.patient_id.loc[pos + neg + L["val"]].values, f"build_arm {arm}")
    for s in pos:
        r = imgs.loc[s]
        lines = [_yolo_line(q.x0, q.y0, q.x1, q.y1, r.width, r.height) for q in les[les.filestem == s].itertuples()]
        for k in range(int(spec.real_repeat)):
            entries.append((f"{s}_r{k}", cache / f"{s}.png", lines))
    for s in neg:
        entries.append((s, cache / f"{s}.png", []))
    n = len(les)
    counts = {"real_pos": len(pos) * int(spec.real_repeat), "neg": len(neg), "n_lesions": n}
    for comp in spec.synth:
        k = int(comp.ratio) * n
        sites = synth_sites(cfg, fold, k)
        kind = {"cp": "cp", "diff": "diff", "empty": "empty"}[comp.source]
        idx = pd.read_parquet(synth_root / kind / "index.parquet").set_index("site_id")
        assert_no_leak(fold, idx.host_patient.loc[sites].values, f"build_arm {arm} synth {kind}")
        neg_ = bool(comp.get("as_negative", False))
        for sid in sites:
            q = idx.loc[sid]
            lines = [] if neg_ else [_yolo_line(q.x0, q.y0, q.x1, q.y1, q.W, q.H)]
            entries.append((f"{kind}_{sid}", synth_root / kind / f"{sid}.png", lines))
        counts[f"synth_{kind}"] = len(sites)
        counts[f"synth_{kind}_requested"] = k
    if limit:
        rng = np.random.default_rng(0)
        pos_e = [e for e in entries if e[2]]; neg_e = [e for e in entries if not e[2]]
        keep = pos_e[: limit // 4] + [neg_e[i] for i in rng.permutation(len(neg_e))[: limit - min(len(pos_e), limit // 4)]]
        entries = keep
    train_list = []
    for name, src, lines in entries:
        dst = img_dir / f"{name}.png"
        if not dst.exists():
            assert src.exists(), src
            os.symlink(src, dst)
        write_text(lab_dir / f"{name}.txt", "\n".join(lines) + ("\n" if lines else ""))
        train_list.append(str(dst))
    vdir = root / "val" / "images"; vdir.mkdir(parents=True, exist_ok=True); (root / "val" / "labels").mkdir(exist_ok=True)
    val_list = []
    for s in L["val"]:
        dst = vdir / f"{s}.png"
        if not dst.exists():
            os.symlink(cache / f"{s}.png", dst)
        write_text(root / "val" / "labels" / f"{s}.txt", "")
        val_list.append(str(dst))
    write_text(root / "train.txt", "\n".join(train_list) + "\n")
    write_text(root / "val.txt", "\n".join(val_list) + "\n")
    write_text(root / "data.yaml", f"path: {root}\ntrain: {root / 'train.txt'}\nval: {root / 'val.txt'}\nnc: 1\nnames: ['bonelesion']\n")
    write_json(root / "arm_info.json", dict(arm=arm, fold=fold, counts=counts, n_train=len(train_list),
                                            train_list_sha=list_sha(sorted(train_list))))
    print(f"built {arm} f{fold}: {counts} n_train={len(train_list)}", flush=True)
    return root / "data.yaml"


def train(cfg, run_dir: Path, data_yaml: Path, seed: int = 0, epochs: int | None = None, extra: dict | None = None) -> None:
    from ultralytics import YOLO
    run_dir = Path(run_dir)
    if (run_dir / "DONE").exists():
        print(f"{run_dir.name} DONE, skip"); return
    d = cfg.detector
    man = Manifest(run_dir, "train", cfg, seed=seed, inputs=dict(data_yaml=str(data_yaml),
                                                               train_list=file_sha(Path(data_yaml).parent / "train.txt")))
    last = run_dir / "weights" / "last.pt"
    kw = dict(data=str(data_yaml), imgsz=int(cfg.detector.get("imgsz", 1024)), epochs=int(epochs or d.epochs),
              batch=int(d.batch), workers=int(d.workers), cache=d.cache, val=False, plots=False, seed=seed,
              deterministic=False, amp=bool(d.amp), project=str(run_dir.parent), name=run_dir.name, exist_ok=True,
              save_period=int(d.save_period), single_cls=True, verbose=False, **dict(d.hyp))
    if extra:
        kw.update(extra)
    if last.exists():
        try:
            YOLO(str(last)).train(resume=True)
        except Exception as e:  # finished-run resume raises; treat as done if epochs complete
            print("resume failed:", e, flush=True)
            if "nothing to resume" not in str(e).lower() and "is finished" not in str(e).lower():
                raise
    else:
        YOLO(d.model).train(**kw)
    man.add(epochs=kw["epochs"], imgsz=kw["imgsz"]).write()
    (run_dir / "DONE").write_text(time.strftime("%c"))


def _preds_complete(out: Path, man_file: Path, n_items: int) -> bool:
    """Skip only if an earlier prediction covered the same number of inputs (an fp_empty run made before the empty
    pools existed covered 0 images and must be redone)."""
    if not (out.exists() and man_file.exists()):
        return False
    try:
        prev_n = json.loads(man_file.read_text()).get("n_items")
    except (OSError, ValueError):
        return False
    return prev_n is None or int(prev_n) == int(n_items)


def predict_split(cfg, run_dir: Path, fold: int, split: str, out_dir: Path | None = None, limit: int | None = None) -> Path:
    """Blind prediction. split in {test, fp_empty, fp_clean}. Writes preds parquet (coords at cache scale)."""
    from ultralytics import YOLO
    run_dir = Path(run_dir)
    out_dir = Path(out_dir or P(cfg, "preds_dir", run_dir.name))
    out = out_dir / f"{split}.parquet"
    L = store.lists(cfg, fold)
    imgs = store.images(cfg).set_index("filestem")
    cache = P(cfg, "cache_dir", f"img{cfg.data.cache_long_side}")
    if split == "test":
        assert_only_test(fold, imgs.patient_id.loc[L["test"]].values, "predict test")
        items = [(s, cache / f"{s}.png") for s in L["test"]]
    elif split == "fp_clean":
        fp = pd.read_parquet(P(cfg, "artifacts_dir", "sites", f"fold{fold}", "fp_sites.parquet"))
        items = [(r.site_id, cache / f"{r.host_filestem}.png") for r in fp.itertuples()]
    elif split == "fp_empty":
        d = P(cfg, "artifacts_dir", "synth", f"fold{fold}", "empty_fp")
        fp = pd.read_parquet(P(cfg, "artifacts_dir", "sites", f"fold{fold}", "fp_sites.parquet"))
        items = [(r.site_id, d / f"{r.site_id}.png") for r in fp.itertuples() if (d / f"{r.site_id}.png").exists()]
    elif split == "synth_diff":  # detector-as-judge (F5): training-fold synthetic images, never a test metric
        idx = pd.read_parquet(P(cfg, "artifacts_dir", "synth", f"fold{fold}", "diff", "index.parquet"))
        assert_no_leak(fold, idx.host_patient.values, "predict synth_diff")
        d = P(cfg, "artifacts_dir", "synth", f"fold{fold}", "diff")
        items = [(r.site_id, d / f"{r.site_id}.png") for r in idx.itertuples()]
    else:
        raise ValueError(split)
    if limit:
        items = items[:limit]
    if _preds_complete(out, out_dir / f"manifest_{split}.json", len(items)):
        print(f"preds {run_dir.name}/{split} exist, skip"); return out
    man = Manifest(out_dir, f"predict_{split}", cfg, fold=fold)
    model = YOLO(str(run_dir / "weights" / "last.pt"))
    pc = cfg.detector.predict
    rows = []
    B = 32
    for i in range(0, len(items), B):
        chunk = items[i:i + B]
        res = model.predict([str(p) for _, p in chunk], imgsz=int(cfg.detector.get("imgsz", 1024)), conf=pc.conf,
                            iou=pc.iou, max_det=pc.max_det, half=pc.half, verbose=False, batch=B)
        for (key, _), r in zip(chunk, res):
            b = r.boxes
            if b is None or len(b) == 0:
                continue
            xyxy = b.xyxy.cpu().numpy(); cf = b.conf.cpu().numpy()
            for (x0, y0, x1, y1), c in zip(xyxy, cf):
                rows.append((key, float(x0), float(y0), float(x1), float(y1), float(c)))
    df = pd.DataFrame(rows, columns=["key", "x0", "y0", "x1", "y1", "conf"])
    write_parquet(out, df)
    man.add(split=split, n_items=len(items), n_preds=len(df)).write(f"manifest_{split}.json")
    print(f"pred {run_dir.name}/{split}: {len(items)} images, {len(df)} boxes", flush=True)
    return out
