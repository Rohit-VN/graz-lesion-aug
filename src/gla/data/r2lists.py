"""Round-2 lists (PLAN_ROUND2 WP3.2): inner validation, pretrain list + mini-val, S-regime random negatives (round-1
list minus lesion-patient images, topped up), mining pool, final hard-negative list.

`gla r2lists --stage inner`  -> cache/splits/r2/fold{f}_{inner,pretrain,s_random,mine_pool}.json (+ manifest)
`gla r2lists --stage final`  -> cache/splits/r2/fold{f}_hardneg.json from artifacts/r2/mine/fold{f}/ranking.parquet,
                                applying docs/r2_hn_exclusions.txt (rule 4.6-2; replaced by ranks 501+)

Everything except the hard-negative ranking is a deterministic function of images.parquet, lesions.parquet,
folds.parquet and the round-1 fold lists, so the laptop can rebuild and test it. Every builder calls the leak guards.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from gla.utils.leak import assert_no_leak, assert_only_test, register_folds
from gla.utils.seeds import rng as mkrng

INNER_FOLDS = (0, 1)
INNER_SOURCE = {0: 1, 1: 0}     # fold 0 draws inner-val lesion patients from fold-1-test lesion patients, and v.v.
N_INNER_PAT = 4
INNER_LES_RANGE = (5, 8)
INNER_MAX_PER_PAT = 3           # no patient with >= 4 lesions
N_INNER_NEG = 1000
N_PRE_VAL = 300
N_HARD = 500


def _whole_patients(rng, pats: np.ndarray, n_img_per_pat: pd.Series, n_target: int) -> list:
    """Draw whole patients in random order until >= n_target images."""
    out, tot = [], 0
    for p in rng.permutation(pats):
        if tot >= n_target:
            break
        out.append(p); tot += int(n_img_per_pat[p])
    return out


def build_inner(img: pd.DataFrame, les: pd.DataFrame, folds: pd.DataFrame, lists: dict, fold: int, gs: int) -> dict:
    """Inner validation for fold (0 or 1): 4 lesion patients (total lesions in [5, 8], each < 4) from the other inner
    fold's test set (= training patients here) + 1,000 negatives from whole training patients with no image in
    positives ∪ negatives ∪ hosts ∪ val."""
    L = lists[fold]
    src = INNER_SOURCE[fold]
    les_f = les.merge(folds, on="patient_id")
    cnt = les_f[les_f.fold == src].groupby("patient_id").size()
    elig = cnt[cnt <= INNER_MAX_PER_PAT]
    rng = mkrng(gs, fold, "inner")
    for _ in range(10000):
        pick = rng.choice(elig.index.values, N_INNER_PAT, replace=False)
        if INNER_LES_RANGE[0] <= int(elig.loc[pick].sum()) <= INNER_LES_RANGE[1]:
            break
    else:
        raise RuntimeError(f"fold {fold}: no inner-val lesion patient set satisfies the constraints")
    pick = sorted(int(p) for p in pick)
    pos_imgs = sorted(set(les[les.patient_id.isin(pick)].filestem))
    assert set(pos_imgs) <= set(L["positives"]), "inner-val lesion images must be training positives"
    im = img.merge(folds, on="patient_id")
    tr = im[im.fold != fold]
    used = set(L["positives"]) | set(L["negatives"]) | set(L["hosts"]) | set(L["val"])
    bad_p = set(tr[tr.filestem.isin(used)].patient_id) | set(les.patient_id)
    cand = tr[~tr.patient_id.isin(bad_p)]
    npp = cand.groupby("patient_id").size()
    neg_p = _whole_patients(mkrng(gs, fold, "inner_neg"), np.array(sorted(npp.index)), npp, N_INNER_NEG)
    neg_imgs = sorted(cand[cand.patient_id.isin(neg_p)].filestem)
    pid = img.set_index("filestem").patient_id
    assert_no_leak(fold, pid.loc[pos_imgs + neg_imgs].values, "r2lists.inner")
    return dict(lesion_patients=pick, negative_patients=sorted(int(p) for p in neg_p), positives=pos_imgs,
                negatives=neg_imgs, n_lesions=int(les[les.patient_id.isin(pick)].shape[0]))


def build_pretrain(img: pd.DataFrame, les: pd.DataFrame, folds: pd.DataFrame, lists: dict, fold: int, gs: int,
                   inner: dict | None) -> dict:
    """Training-fold images minus positives, minus inner-val patients, minus a 300-image whole-patient mini-val."""
    L = lists[fold]
    im = img.merge(folds, on="patient_id")
    tr = im[im.fold != fold]
    inner_p = set(inner["lesion_patients"] + inner["negative_patients"]) if inner else set()
    base = tr[~tr.filestem.isin(L["positives"]) & ~tr.patient_id.isin(inner_p)]
    les_p = set(les.patient_id)
    val_cand = base[~base.patient_id.isin(les_p)]
    npp = val_cand.groupby("patient_id").size()
    vp = _whole_patients(mkrng(gs, fold, "pre_val"), np.array(sorted(npp.index)), npp, N_PRE_VAL)
    val = sorted(base[base.patient_id.isin(vp)].filestem)
    train = sorted(base[~base.patient_id.isin(vp)].filestem)
    pid = img.set_index("filestem").patient_id
    assert_no_leak(fold, pid.loc[train + val].values, "r2lists.pretrain")
    assert not set(train) & set(val) and not set(train) & set(L["positives"])
    return dict(train=train, val=val, val_patients=sorted(int(p) for p in vp))


def build_s_random_and_pool(img: pd.DataFrame, les: pd.DataFrame, folds: pd.DataFrame, lists: dict, fold: int, gs: int,
                            inner: dict | None, pretrain: dict) -> tuple[dict, dict]:
    """S-regime random negatives (round-1 list minus lesion-patient images, topped back up to 1,000 from the eligible
    pool with mkrng(.., 'neg_topup')) and the mining pool (eligible minus the top-up)."""
    L = lists[fold]
    im = img.merge(folds, on="patient_id")
    tr = im[im.fold != fold]
    les_p = set(les.patient_id)
    pid = img.set_index("filestem").patient_id
    r1 = list(L["negatives"])
    drop = [s for s in r1 if int(pid.loc[s]) in les_p]
    keep = [s for s in r1 if int(pid.loc[s]) not in les_p]
    inner_p = set(inner["lesion_patients"] + inner["negative_patients"]) if inner else set()
    used = set(L["positives"]) | set(L["negatives"]) | set(L["hosts"]) | set(L["val"]) | set(pretrain["val"])
    elig = tr[(tr.n_lesion == 0) & (tr.diagnosis_uncertain.fillna(0) == 0) & ~tr.filestem.isin(used)
              & ~tr.patient_id.isin(inner_p) & ~tr.patient_id.isin(les_p)]
    elig_stems = sorted(elig.filestem)
    r = mkrng(gs, fold, "neg_topup")
    top = [elig_stems[i] for i in r.permutation(len(elig_stems))[: len(drop)]]
    s_random = sorted(keep + top)
    pool = sorted(set(elig_stems) - set(top))
    assert_no_leak(fold, pid.loc[s_random + pool].values, "r2lists.s_random/mine_pool")
    assert not (set(pool) & set(s_random))
    return (dict(negatives=s_random, dropped_lesion_patient_images=sorted(drop), topup=sorted(top),
                 n_r1_lesion_patient_images=len(drop)),
            dict(pool=pool))


def build_all_inner(img, les, folds, lists, gs: int) -> dict:
    """{fold: {inner, pretrain, s_random, mine_pool}} for all folds (inner only for folds 0, 1)."""
    register_folds(folds)
    out = {}
    for f in sorted(lists):
        inner = build_inner(img, les, folds, lists, f, gs) if f in INNER_FOLDS else None
        pre = build_pretrain(img, les, folds, lists, f, gs, inner)
        srand, pool = build_s_random_and_pool(img, les, folds, lists, f, gs, inner, pre)
        out[f] = dict(inner=inner, pretrain=pre, s_random=srand, mine_pool=pool)
    return out


def read_exclusions(path: Path) -> set[str]:
    if not Path(path).exists():
        return set()
    out = set()
    for line in Path(path).read_text().splitlines():
        s = line.split("#", 1)[0].strip()
        if s:
            out.add(Path(s).stem)
    return out


def final_hardneg(ranking: pd.DataFrame, exclusions: set[str], n: int = N_HARD) -> tuple[list[str], list[str]]:
    """Top n stems by rank after removing exclusions (replacements come from ranks n+1, …)."""
    r = ranking.sort_values("rank")
    excl = [s for s in r.filestem.head(n) if s in exclusions]
    keep = [s for s in r.filestem if s not in exclusions][:n]
    if len(keep) < n:
        raise RuntimeError(f"only {len(keep)} hard negatives after exclusions (need {n})")
    return keep, excl


# ------------------------------------------------------------------------------------------------ IO (VM/laptop)
def r2_dir(cfg) -> Path:
    from gla.utils.config import P
    return P(cfg, "cache_dir", "splits", "r2")


def load_r2(cfg, fold: int, kind: str) -> dict:
    return json.loads((r2_dir(cfg) / f"fold{fold}_{kind}.json").read_text())


def run_r2lists(cfg, stage: str, exclusions_file: Path | None = None, force: bool = False) -> dict:
    from gla.data import store
    from gla.utils.config import P, repo_path
    from gla.utils.io import list_sha, write_json
    from gla.utils.manifest import Manifest
    out = r2_dir(cfg); out.mkdir(parents=True, exist_ok=True)
    img, les, folds = store.images(cfg), store.lesions(cfg), store.folds(cfg)
    lists = {f: store.lists(cfg, f) for f in range(cfg.splits.n_folds)}
    pid = img.set_index("filestem").patient_id
    summary = {}
    if stage == "inner":
        if (out / "INNER_DONE").exists() and not force:
            print("r2lists inner DONE, skip"); return json.loads((out / "summary_inner.json").read_text())
        man = Manifest(out, "r2lists_inner", cfg)
        allf = build_all_inner(img, les, folds, lists, int(cfg.global_seed))
        for f, d in allf.items():
            for k, v in d.items():
                if v is not None:
                    write_json(out / f"fold{f}_{k}.json", v)
            summary[f] = dict(inner=None if d["inner"] is None else dict(
                                  lesion_patients=d["inner"]["lesion_patients"], n_lesions=d["inner"]["n_lesions"],
                                  n_pos=len(d["inner"]["positives"]), n_neg=len(d["inner"]["negatives"])),
                              pretrain=dict(n_train=len(d["pretrain"]["train"]), n_val=len(d["pretrain"]["val"])),
                              s_random=dict(n=len(d["s_random"]["negatives"]),
                                            r1_lesion_patient_images=d["s_random"]["n_r1_lesion_patient_images"],
                                            sha=list_sha(d["s_random"]["negatives"])),
                              mine_pool=dict(n=len(d["mine_pool"]["pool"]), sha=list_sha(d["mine_pool"]["pool"])))
        write_json(out / "summary_inner.json", summary)
        man.add(summary=summary).write("manifest_inner.json")
        (out / "INNER_DONE").write_text("ok")
    elif stage == "final":
        ex_file = Path(exclusions_file or repo_path("docs", "r2_hn_exclusions.txt"))
        excl = read_exclusions(ex_file)
        man = Manifest(out, "r2lists_final", cfg, inputs=dict(exclusions_file=str(ex_file), n_exclusions=len(excl)))
        for f in range(cfg.splits.n_folds):
            rk = pd.read_parquet(P(cfg, "artifacts_dir", "r2", "mine", f"fold{f}", "ranking.parquet"))
            hn, ex = final_hardneg(rk, excl)
            assert_no_leak(f, pid.loc[hn].values, "r2lists.hardneg")
            les_p = set(les.patient_id)
            assert not any(int(pid.loc[s]) in les_p for s in hn), "hard negative from a lesion-bearing patient"
            pool = set(load_r2(cfg, f, "mine_pool")["pool"])
            assert set(hn) <= pool
            mj = P(cfg, "artifacts_dir", "r2", "mine", f"fold{f}", "mine.json")
            info = dict(negatives=hn, excluded=ex, n_excluded=len(ex), sha=list_sha(hn),
                        model_sha=json.loads(mj.read_text()).get("model_sha", "") if mj.exists() else "")
            write_json(out / f"fold{f}_hardneg.json", info)
            summary[f] = dict(n=len(hn), n_excluded=len(ex), sha=list_sha(hn))
        write_json(out / "summary_final.json", summary)
        man.add(summary=summary).write("manifest_final.json")
        (out / "FINAL_DONE").write_text("ok")
    else:
        raise ValueError(stage)
    print(json.dumps(summary, indent=1))
    return summary


def placeholder_hardneg(cfg, fold: int, n: int = N_HARD, seed: int = 0) -> list[str]:
    """Laptop dry-runs only: n stems from the mining pool (stand-in for the mined list)."""
    from gla.data import store
    img, les, folds = store.images(cfg), store.lesions(cfg), store.folds(cfg)
    lists = {f: store.lists(cfg, f) for f in range(cfg.splits.n_folds)}
    d = build_all_inner(img, les, folds, lists, int(cfg.global_seed))[fold]
    pool = d["mine_pool"]["pool"]
    return [pool[i] for i in np.random.default_rng(seed).permutation(len(pool))[:n]]
