"""YOLO11 harness: arm dataset builder (symlink oversampling, nc=1), resume-safe trainer, blind predictor."""
from __future__ import annotations

import hashlib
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


def regime_of(cfg, arm: str) -> tuple[str, dict]:
    """(regime name, regime dict) for an arm; arms without `regime` use R (round 1)."""
    from omegaconf import OmegaConf
    from gla.utils.config import repo_path
    name = str(cfg.arms[arm].get("regime", "R"))
    regs = cfg.get("regimes") or OmegaConf.load(repo_path("configs", "regimes.yaml"))
    return name, OmegaConf.to_container(regs[name], resolve=True)


def inner_decision(cfg) -> dict | None:
    """artifacts/r2/inner/decision.json (rule 4.6-3) if it exists."""
    p = P(cfg, "artifacts_dir", "r2", "inner", "decision.json")
    return json.loads(p.read_text()) if p.exists() else None


def pretrain_decision(cfg) -> dict | None:
    """artifacts/pretrain/decision.json (rule 4.6-1) if it exists."""
    p = P(cfg, "artifacts_dir", "pretrain", "decision.json")
    return json.loads(p.read_text()) if p.exists() else None


def polygon_boxes(cfg, fold: int) -> pd.DataFrame:
    """Site polygon bbox at the 1024 scale (= cp index box: gen/cp.py writes sites.x0..y1 × scale), all sources."""
    return pd.read_parquet(P(cfg, "artifacts_dir", "synth", f"fold{fold}", "cp", "index.parquet")).set_index("site_id")


def arm_entries(cfg, arm: str, fold: int, inner: bool = False, hard_negatives: list[str] | None = None,
                s_random: list[str] | None = None) -> tuple[list, dict, dict]:
    """Pure assembly of an arm's training entries (name, src image, YOLO label lines) without touching the filesystem.
    R regime = round-1 logic (bit-identical lists). S regimes: random = S random negatives (round-1 list minus
    lesion-patient images, topped up), hard = fold hard negatives; E = 60 by rule 4.6-3 -> first 500 random.
    hard_negatives / s_random override the r2 list files (laptop dry runs)."""
    from gla.data.r2lists import load_r2
    spec = cfg.arms[arm]
    rname, reg = regime_of(cfg, arm)
    L = store.lists(cfg, fold)
    imgs = store.images(cfg).set_index("filestem")
    les = store.train_lesions(cfg, fold)
    cache = P(cfg, "cache_dir", f"img{cfg.data.cache_long_side}")
    synth_root = P(cfg, "artifacts_dir", "synth", f"fold{fold}")
    entries: list[tuple[str, Path, list[str]]] = []
    info = dict(arm=arm, fold=fold, regime=rname, box_rule=reg["box_rule"], inner=bool(inner))
    excl_pat: set = set()
    if inner:
        if rname == "R":
            raise ValueError("inner lists are defined for S regimes only")
        iv = load_r2(cfg, fold, "inner")
        excl_pat = set(iv["lesion_patients"]) | set(iv["negative_patients"])
    pos = [s for s in L["positives"] if int(imgs.patient_id.loc[s]) not in excl_pat]
    if rname == "R":
        neg = list(L["negatives"])
        info["negatives"] = dict(random=len(neg))
    else:
        rnd = list(s_random if s_random is not None else load_r2(cfg, fold, "s_random")["negatives"])
        dec = inner_decision(cfg)
        if dec is not None and int(dec.get("E", 40)) == 60:
            rnd = rnd[: int(dec.get("n_random", 500))]
        hard = list(hard_negatives if hard_negatives is not None else load_r2(cfg, fold, "hardneg")["negatives"])
        if "hard" not in reg["negatives"]:
            hard = []
        neg = rnd + hard
        assert len(set(rnd) & set(hard)) == 0, "random and hard negatives overlap"
        info["negatives"] = dict(random=len(rnd), hard=len(hard), sha_random=list_sha(rnd), sha_hard=list_sha(hard))
    assert not any(int(imgs.patient_id.loc[s]) in excl_pat for s in neg), "inner-val patient in inner-train negatives"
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
    pbox = polygon_boxes(cfg, fold) if reg["box_rule"] == "polygon" and spec.synth else None
    for comp in spec.synth:
        k = int(comp.ratio) * n
        sites = synth_sites(cfg, fold, k)
        take = comp.get("take")
        if take == "even":
            sites = sites[0::2]
        elif take == "odd":
            sites = sites[1::2]
        kind = {"cp": "cp", "diff": "diff", "empty": "empty", "harm": "harm", "proc": "proc"}[comp.source]
        idx_p = synth_root / kind / "index.parquet"
        if not idx_p.exists():
            raise FileNotFoundError(f"MISSING_ARTEFACT {idx_p}")
        idx = pd.read_parquet(idx_p).set_index("site_id")
        avail = [s_ for s_ in sites if s_ in idx.index]
        if len(avail) < len(sites):
            print(f"{arm} f{fold} {kind}: {len(sites) - len(avail)} of {len(sites)} sites missing in the pool", flush=True)
        sites = avail
        if excl_pat:
            sites = [s_ for s_ in sites if int(idx.host_patient.loc[s_]) not in excl_pat]
        assert_no_leak(fold, idx.host_patient.loc[sites].values, f"build_arm {arm} synth {kind}")
        neg_ = bool(comp.get("as_negative", False))
        for sid in sites:
            q = pbox.loc[sid] if pbox is not None else idx.loc[sid]
            lines = [] if neg_ else [_yolo_line(q.x0, q.y0, q.x1, q.y1, q.W, q.H)]
            entries.append((f"{kind}_{sid}", synth_root / kind / f"{sid}.png", lines))
        key = f"synth_{kind}" + (f"_{take}" if take else "")
        counts[key] = len(sites)
        counts[key + "_requested"] = k if not take else len(synth_sites(cfg, fold, k)[0 if take == "even" else 1::2])
    info["counts"] = counts
    return entries, counts, info


def arm_root(cfg, arm: str, fold: int, inner: bool = False) -> Path:
    return Path(P(cfg, "work_dir", "arms", f"{arm}_f{fold}" + ("_inner" if inner else "")))


def train_txt(root: Path, entries) -> str:
    return "\n".join(str(Path(root) / "images" / f"{name}.png") for name, _, _ in entries) + "\n"


def build_arm(cfg, arm: str, fold: int, limit: int | None = None, out_root: Path | None = None, inner: bool = False,
              dry_run: bool = False, hard_negatives: list[str] | None = None, s_random: list[str] | None = None):
    """Materialise an arm (symlinks + labels + data.yaml + arm_info.json). dry_run: return (train.txt text, info)
    without touching the filesystem (train.txt paths use `out_root` or the configured work_dir)."""
    root = Path(out_root or arm_root(cfg, arm, fold, inner))
    entries, counts, info = arm_entries(cfg, arm, fold, inner, hard_negatives, s_random)
    L = store.lists(cfg, fold)
    if limit:
        rng = np.random.default_rng(0)
        pos_e = [e for e in entries if e[2]]; neg_e = [e for e in entries if not e[2]]
        keep = pos_e[: limit // 4] + [neg_e[i] for i in rng.permutation(len(neg_e))[: limit - min(len(pos_e), limit // 4)]]
        entries = keep
    txt = train_txt(root, entries)
    info.update(n_train=len(entries), train_list_sha=list_sha(sorted(txt.splitlines())),
                train_txt_sha=hashlib.sha256(txt.encode()).hexdigest()[:16])
    if dry_run:
        return txt, info
    img_dir, lab_dir = root / "images", root / "labels"
    for d in (img_dir, lab_dir):
        d.mkdir(parents=True, exist_ok=True)
    cache = P(cfg, "cache_dir", f"img{cfg.data.cache_long_side}")
    for name, src, lines in entries:
        dst = img_dir / f"{name}.png"
        if not dst.exists():
            assert src.exists(), src
            os.symlink(src, dst)
        write_text(lab_dir / f"{name}.txt", "\n".join(lines) + ("\n" if lines else ""))
    vdir = root / "val" / "images"; vdir.mkdir(parents=True, exist_ok=True); (root / "val" / "labels").mkdir(exist_ok=True)
    val_list = []
    for s in L["val"]:
        dst = vdir / f"{s}.png"
        if not dst.exists():
            os.symlink(cache / f"{s}.png", dst)
        write_text(root / "val" / "labels" / f"{s}.txt", "")
        val_list.append(str(dst))
    write_text(root / "train.txt", txt)
    write_text(root / "val.txt", "\n".join(val_list) + "\n")
    write_text(root / "data.yaml", f"path: {root}\ntrain: {root / 'train.txt'}\nval: {root / 'val.txt'}\nnc: 1\nnames: ['bonelesion']\n")
    write_json(root / "arm_info.json", info)
    print(f"built {arm} f{fold}{' inner' if inner else ''}: {counts} n_train={len(entries)}", flush=True)
    return root / "data.yaml"


def resolve_init(cfg, arm: str | None, fold: int | None) -> tuple[str, str]:
    """(init weights path/name, how) for an arm. 'pretrain:graz8' -> artifacts/pretrain/graz8_f{f}/weights/last.pt
    unless rule 4.6-1 (artifacts/pretrain/decision.json init == 'coco') switched S to COCO in all folds."""
    if arm is None:
        return str(cfg.detector.model), "default"
    _, reg = regime_of(cfg, arm)
    init = str(reg["init"])
    if init.startswith("pretrain:"):
        dec = pretrain_decision(cfg)
        if dec is not None and dec.get("init") == "coco":
            return str(cfg.detector.model), "coco (rule 4.6-1)"
        w = P(cfg, "artifacts_dir", "pretrain", f"graz8_f{fold}", "weights", "last.pt")
        if not w.exists():
            raise FileNotFoundError(f"MISSING_ARTEFACT pretrain weights {w}")
        return str(w), "pretrain graz8"
    return init, "coco"


def regime_epochs(cfg, arm: str | None) -> int:
    if arm is None:
        return int(cfg.detector.epochs)
    rname, reg = regime_of(cfg, arm)
    if rname != "R":
        dec = inner_decision(cfg)
        if dec is not None:
            return int(dec["E"])
    return int(reg.get("epochs", cfg.detector.epochs))


class _TransferCapture:
    """Captures Ultralytics' 'Transferred N/M items from pretrained weights' log line."""
    def __init__(self):
        import logging
        self.value = None
        outer = self

        class H(logging.Handler):
            def emit(self, record):
                import re
                m = re.search(r"Transferred (\d+)/(\d+) items", record.getMessage())
                if m:
                    outer.value = (int(m.group(1)), int(m.group(2)))
        self.h = H()

    def __enter__(self):
        import logging
        for n in ("ultralytics", ""):
            logging.getLogger(n).addHandler(self.h)
        return self

    def __exit__(self, *a):
        import logging
        for n in ("ultralytics", ""):
            logging.getLogger(n).removeHandler(self.h)


def train(cfg, run_dir: Path, data_yaml: Path, seed: int = 0, epochs: int | None = None, extra: dict | None = None,
          arm: str | None = None, fold: int | None = None, save_period: int | None = None, ckpt_every: int = 0) -> None:
    """Resume-safe training. With `arm`, the regime decides init (rule 4.6-1), hyp (regime hyp merged over
    detector.hyp) and epochs (regime / rule 4.6-3). ckpt_every > 0 copies last.pt to weights/ckpt_e{E}.pt after every
    E-th completed epoch (inner runs; robust to Ultralytics' 0-based epoch{n}.pt naming)."""
    from ultralytics import YOLO
    run_dir = Path(run_dir)
    if (run_dir / "DONE").exists():
        print(f"{run_dir.name} DONE, skip"); return
    d = cfg.detector
    init, how = resolve_init(cfg, arm, fold)
    hyp = dict(d.hyp)
    rname = "R"
    if arm is not None:
        rname, reg = regime_of(cfg, arm)
        hyp.update(reg.get("hyp") or {})
    ep = int(epochs or regime_epochs(cfg, arm))
    sp = int(d.save_period if save_period is None else save_period)
    man = Manifest(run_dir, "train", cfg, seed=seed, inputs=dict(data_yaml=str(data_yaml),
                                                               train_list=file_sha(Path(data_yaml).parent / "train.txt")))
    last = run_dir / "weights" / "last.pt"
    kw = dict(data=str(data_yaml), imgsz=int(cfg.detector.get("imgsz", 1024)), epochs=ep,
              batch=int(d.batch), workers=int(d.workers), cache=d.cache, val=False, plots=False, seed=seed,
              deterministic=False, amp=bool(d.amp), project=str(run_dir.parent), name=run_dir.name, exist_ok=True,
              save_period=sp, single_cls=True, verbose=False, **hyp)
    if extra:
        kw.update(extra)

    def _ckpt_cb(trainer):
        e = int(trainer.epoch) + 1
        if ckpt_every and e % ckpt_every == 0 and Path(trainer.last).exists():
            import shutil
            shutil.copy2(trainer.last, Path(trainer.wdir) / f"ckpt_e{e}.pt")

    transferred = None
    if last.exists():
        try:
            m = YOLO(str(last))
            if ckpt_every:
                m.add_callback("on_model_save", _ckpt_cb)
            m.train(resume=True)
        except Exception as e:  # finished-run resume raises; treat as done if epochs complete
            print("resume failed:", e, flush=True)
            if "nothing to resume" not in str(e).lower() and "is finished" not in str(e).lower():
                raise
    else:
        m = YOLO(init)
        if ckpt_every:
            m.add_callback("on_model_save", _ckpt_cb)
        with _TransferCapture() as cap:
            m.train(**kw)
        transferred = cap.value
    init_sha = file_sha(Path(init), 64) if Path(init).exists() else None
    man.add(epochs=kw["epochs"], imgsz=kw["imgsz"], regime=rname, arm=arm, fold=fold, init=init, init_how=how,
            init_sha=init_sha, transferred=list(transferred) if transferred else None, hyp=hyp, save_period=sp,
            ckpt_every=ckpt_every).write()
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


def predict_split(cfg, run_dir: Path, fold: int, split: str, out_dir: Path | None = None, limit: int | None = None,
                  weights: Path | None = None) -> Path:
    """Blind prediction. split in {test, fp_empty, fp_clean, fp_cpnull, synth_diff, inner_val, mine_pool}.
    Writes preds parquet (coords at cache scale)."""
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
    elif split == "fp_cpnull":  # test-side control: Poisson pastes of normal bone on test-fold fp hosts (WP6)
        idx = pd.read_parquet(P(cfg, "artifacts_dir", "synth", f"fold{fold}", "cpnull", "index.parquet"))
        assert_only_test(fold, idx.host_patient.values, "predict fp_cpnull")
        d = P(cfg, "artifacts_dir", "synth", f"fold{fold}", "cpnull")
        items = [(r.site_id, d / f"{r.site_id}.png") for r in idx.itertuples()]
    elif split in ("inner_val", "mine_pool"):  # training-side splits (inner rule 4.6-3; hard-negative mining)
        from gla.data.r2lists import load_r2
        if split == "inner_val":
            iv = load_r2(cfg, fold, "inner"); stems = iv["positives"] + iv["negatives"]
        else:
            stems = load_r2(cfg, fold, "mine_pool")["pool"]
        assert_no_leak(fold, imgs.patient_id.loc[stems].values, f"predict {split}")
        items = [(s, cache / f"{s}.png") for s in stems]
    else:
        raise ValueError(split)
    if limit:
        items = items[:limit]
    if _preds_complete(out, out_dir / f"manifest_{split}.json", len(items)):
        print(f"preds {run_dir.name}/{split} exist, skip"); return out
    man = Manifest(out_dir, f"predict_{split}", cfg, fold=fold)
    w = Path(weights or run_dir / "weights" / "last.pt")
    model = YOLO(str(w))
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
    man.add(split=split, n_items=len(items), n_preds=len(df), weights=str(w), weights_sha=file_sha(w, 64)).write(f"manifest_{split}.json")
    print(f"pred {run_dir.name}/{split}: {len(items)} images, {len(df)} boxes", flush=True)
    return out


def checkpoint_epoch(ckpt: Path) -> int:
    """Completed epochs of a checkpoint: Ultralytics stores the 0-based trainer epoch in ckpt['epoch'] (-1 when
    training finished and the optimizer was stripped) -> completed = epoch + 1."""
    import torch
    ck = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    e = int(ck.get("epoch", -1))
    return e + 1 if e >= 0 else -1


def predict_checkpoints(cfg, run_dir: Path, fold: int, split: str = "inner_val", ckpt_glob: str = "ckpt_e*.pt") -> dict:
    """Predict `split` with every checkpoint ckpt_e{E}.pt (+ last.pt as the final epoch). The epoch in the file name is
    cross-checked against torch.load(ckpt)['epoch'] (0-based) and the result is keyed by completed epochs."""
    run_dir = Path(run_dir)
    out = {}
    for ck in sorted((run_dir / "weights").glob(ckpt_glob)):
        e_name = int(ck.stem.split("_e")[-1]) if "_e" in ck.stem else None
        e = checkpoint_epoch(ck)
        if e_name is not None and e > 0 and e != e_name:
            raise RuntimeError(f"{ck}: name says epoch {e_name}, checkpoint says {e}")
        e = e_name if e_name is not None else e
        out[e] = str(predict_split(cfg, run_dir, fold, split, out_dir=P(cfg, "preds_dir", run_dir.name, f"ckpt_e{e}"),
                                   weights=ck))
    return out
