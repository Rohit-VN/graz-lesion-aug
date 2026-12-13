"""GRAZ8 in-domain pretraining per fold (PLAN_ROUND2 WP3.3, rule 4.6-1). VM only.

Labels: raw/fs/yolov5/labels/<stem>.txt; class names from raw/fs/yolov5/meta.yaml; `bonelesion` dropped, the other 8
remapped to 0..7 in meta.yaml order (a missing label file = empty image). Images are symlinked from cache/img1024;
labels are written as files. Training-fold patients only, no positive image, no inner-val patient (r2lists).
Output: artifacts/pretrain/graz8_f{f}/weights/last.pt + sanity.json (fracture AP50 on the 300-image mini-val).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import yaml

from gla.data import store
from gla.utils.config import P
from gla.utils.io import write_json, write_text
from gla.utils.leak import assert_no_leak
from gla.utils.manifest import Manifest

SANITY_MIN_AP50 = 0.30


def class_map(meta_yaml: Path, drop: str = "bonelesion") -> tuple[dict[int, int], list[str]]:
    """old class index -> new index (drop `drop`), new names in meta.yaml order."""
    meta = yaml.safe_load(Path(meta_yaml).read_text())
    names = meta["names"]
    names = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
    keep = [i for i, n in enumerate(names) if n != drop]
    return {old: new for new, old in enumerate(keep)}, [names[i] for i in keep]


def remap_label_text(txt: str, cmap: dict[int, int]) -> str:
    out = []
    for line in txt.splitlines():
        p = line.split()
        if len(p) >= 5 and int(float(p[0])) in cmap:
            out.append(" ".join([str(cmap[int(float(p[0]))])] + p[1:5]))
    return "\n".join(out) + ("\n" if out else "")


def build_pretrain_data(cfg, fold: int) -> tuple[Path, list[str]]:
    from gla.data.r2lists import load_r2
    pre = load_r2(cfg, fold, "pretrain")
    imgs = store.images(cfg).set_index("filestem")
    store.lists(cfg, fold)
    assert_no_leak(fold, imgs.patient_id.loc[pre["train"] + pre["val"]].values, "pretrain lists")
    cmap, names = class_map(P(cfg, "raw_dir", "fs", "yolov5", "meta.yaml"))
    lab_src = P(cfg, "raw_dir", "fs", "yolov5", "labels")
    cache = P(cfg, "cache_dir", f"img{cfg.data.cache_long_side}")
    root = P(cfg, "work_dir", "pretrain", f"f{fold}")
    for split, stems in (("train", pre["train"]), ("val", pre["val"])):
        idir = root / split / "images"; ldir = root / split / "labels"
        idir.mkdir(parents=True, exist_ok=True); ldir.mkdir(parents=True, exist_ok=True)
        lst = []
        for s in stems:
            dst = idir / f"{s}.png"
            if not dst.exists():
                os.symlink(cache / f"{s}.png", dst)
            src = lab_src / f"{s}.txt"
            write_text(ldir / f"{s}.txt", remap_label_text(src.read_text(), cmap) if src.exists() else "")
            lst.append(str(dst))
        write_text(root / f"{split}.txt", "\n".join(lst) + "\n")
    y = root / "data.yaml"
    write_text(y, yaml.safe_dump(dict(path=str(root), train=str(root / "train.txt"), val=str(root / "val.txt"),
                                      nc=len(names), names=names)))
    return y, names


def run_pretrain(cfg, fold: int, epochs: int = 6, force: bool = False) -> dict:
    from ultralytics import YOLO
    out = P(cfg, "artifacts_dir", "pretrain", f"graz8_f{fold}")
    sj = out / "sanity.json"
    if sj.exists() and not force:
        print(f"pretrain f{fold} DONE, skip"); return json.loads(sj.read_text())
    data, names = build_pretrain_data(cfg, fold)
    man = Manifest(out, "pretrain", cfg, fold=fold, inputs=dict(data=str(data), names=names))
    last = out / "weights" / "last.pt"
    if last.exists() and not (out / "TRAIN_DONE").exists():
        try:
            YOLO(str(last)).train(resume=True)
        except Exception as e:
            if "nothing to resume" not in str(e).lower() and "is finished" not in str(e).lower():
                raise
    elif not last.exists():
        YOLO("yolo11s.pt").train(data=str(data), imgsz=1024, epochs=epochs, batch=16, close_mosaic=1, val=True,
                                 plots=False, cache=False, workers=10, seed=0, hsv_h=0, hsv_s=0, hsv_v=0.3, fliplr=0.5,
                                 project=str(out.parent), name=out.name, exist_ok=True, verbose=False)
    (out / "TRAIN_DONE").write_text(time.strftime("%c"))
    m = YOLO(str(last)).val(data=str(data), split="val", imgsz=1024, batch=16, plots=False, verbose=False)
    fi = names.index("fracture")
    cls_idx = list(getattr(m.box, "ap_class_index", range(len(names))))
    ap50 = float(m.box.ap50[cls_idx.index(fi)]) if fi in cls_idx else 0.0
    res = dict(fold=fold, fracture_ap50=ap50, passed=ap50 >= SANITY_MIN_AP50, threshold=SANITY_MIN_AP50,
               map50=float(m.box.map50), weights=str(last))
    write_json(sj, res)
    man.add(**res).write()
    return res


def decide_pretrain(cfg, folds=(0, 1, 2)) -> dict:
    """Rule 4.6-1: if any fold's fracture AP50 < 0.30 (or a fold is missing), S uses COCO init in all folds and
    S5COCO is dropped."""
    s = {}
    for f in folds:
        p = P(cfg, "artifacts_dir", "pretrain", f"graz8_f{f}", "sanity.json")
        s[f] = json.loads(p.read_text()) if p.exists() else None
    ok = all(v is not None and v["passed"] for v in s.values())
    dec = dict(init="pretrain" if ok else "coco", sanity={f: (v or {}).get("fracture_ap50") for f, v in s.items()},
               rule="4.6-1: fracture AP50 >= 0.30 on the 300-image training-fold mini-val in every fold",
               s5coco="kept" if ok else "dropped", time=time.strftime("%Y-%m-%dT%H:%M:%S"))
    write_json(P(cfg, "artifacts_dir", "pretrain", "decision.json"), dec)
    return dec
