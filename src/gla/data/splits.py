"""Patient-grouped, lesion-stratified 3-fold CV + per-fold lists (positives, negatives, hosts, test, val, fp_hosts)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from gla.utils.leak import assert_no_leak, assert_only_test, register_folds
from gla.utils.seeds import rng as mkrng

HOST_EXCLUDE = ["n_boneanomaly", "n_foreignbody", "n_metal", "cast", "diagnosis_uncertain", "n_bonelesion"]


def search_folds(img: pd.DataFrame, n_folds: int = 3, n_seeds: int = 200):
    """Returns (best_seed, score, patient->fold DataFrame, table of per-fold stats)."""
    y = (img.n_lesion > 0).astype(int).values
    groups = img.patient_id.values
    best = None
    for s in range(n_seeds):
        sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=s)
        folds = [t for _, t in sgkf.split(np.zeros(len(img)), y, groups)]
        les = [int(img.n_lesion.values[t].sum()) for t in folds]
        lp = [img.iloc[t].query("n_lesion>0").patient_id.nunique() for t in folds]
        n = [len(t) for t in folds]
        score = (max(les) - min(les)) + (max(lp) - min(lp)) + 1e-3 * (max(n) - min(n))
        if best is None or score < best[0]:
            best = (score, s, folds, les, lp, n)
    score, s, folds, les, lp, n = best
    rows = []
    for f, t in enumerate(folds):
        for p in np.unique(groups[t]):
            rows.append((int(p), f))
    pf = pd.DataFrame(rows, columns=["patient_id", "fold"]).drop_duplicates()
    assert pf.patient_id.is_unique, "patient in two folds"
    stats = pd.DataFrame(dict(fold=range(n_folds), lesions=les, lesion_patients=lp, images=n))
    return s, score, pf, stats


def build_lists(img: pd.DataFrame, pf: pd.DataFrame, cfg) -> dict[int, dict[str, list[str]]]:
    register_folds(pf)
    img = img.merge(pf, on="patient_id", how="left", validate="many_to_one")
    assert img.fold.notna().all()
    out = {}
    sp = cfg.splits
    for f in sorted(pf.fold.unique()):
        f = int(f)
        r = mkrng(cfg.global_seed, f, "lists")
        tr = img[img.fold != f]
        te = img[img.fold == f]
        pos = tr[tr.n_lesion > 0]
        neg_pool = tr[(tr.n_lesion == 0) & (tr.diagnosis_uncertain == 0)]
        neg_idx = r.permutation(len(neg_pool))
        negatives = neg_pool.iloc[neg_idx[: sp.negatives_per_fold]]
        host_mask = np.ones(len(tr), bool)
        for c in HOST_EXCLUDE:
            host_mask &= (tr[c].fillna(0).values == 0)
        host_pool = tr[host_mask & ~tr.filestem.isin(negatives.filestem).values]
        hosts = host_pool.iloc[r.permutation(len(host_pool))[: sp.host_pool_per_fold]]
        used = set(negatives.filestem) | set(hosts.filestem) | set(pos.filestem)
        val_pool = tr[(tr.n_lesion == 0) & ~tr.filestem.isin(used)]
        val = val_pool.iloc[r.permutation(len(val_pool))[: sp.val_dummy_size]]
        te_host_mask = np.ones(len(te), bool)
        for c in HOST_EXCLUDE:
            te_host_mask &= (te[c].fillna(0).values == 0)
        te_hosts = te[te_host_mask]
        fp_hosts = te_hosts.iloc[r.permutation(len(te_hosts))[: cfg.placement.fingerprint_sites_per_fold]]
        lists = dict(positives=sorted(pos.filestem), negatives=sorted(negatives.filestem), hosts=sorted(hosts.filestem),
                     val=sorted(val.filestem), test=sorted(te.filestem), fp_hosts=sorted(fp_hosts.filestem))
        pid = img.set_index("filestem").patient_id
        for k in ("positives", "negatives", "hosts", "val"):
            assert_no_leak(f, pid.loc[lists[k]].values, f"lists.{k}")
        for k in ("test", "fp_hosts"):
            assert_only_test(f, pid.loc[lists[k]].values, f"lists.{k}")
        assert not (set(lists["negatives"]) & set(lists["hosts"]))
        out[f] = lists
    return out


def run_splits(cfg, force: bool = False) -> None:
    """gla splits: fold search + per-fold lists -> cache/splits/{folds.parquet, fold{f}.json, report.md}."""
    from gla.data import store
    from gla.utils.config import P
    from gla.utils.io import write_json, write_parquet, write_text
    from gla.utils.manifest import Manifest
    out = P(cfg, "cache_dir", "splits")
    if (out / "DONE").exists() and not force:
        print("splits DONE, skip"); return
    man = Manifest(out, "splits", cfg)
    img = store.images(cfg)
    seed, score, pf, stats = search_folds(img, cfg.splits.n_folds, cfg.splits.seed_search)
    write_parquet(out / "folds.parquet", pf)
    lists = build_lists(img, pf, cfg)
    rep = [f"# Splits\n\nbest seed {seed} score {score:.3f}\n", stats.to_string(index=False), ""]
    for f, L in lists.items():
        write_json(out / f"fold{f}.json", L)
        rep.append(f"fold {f}: " + ", ".join(f"{k}={len(v)}" for k, v in L.items()))
    write_text(out / "report.md", "\n".join(rep))
    man.add(seed=int(seed), score=float(score), stats=stats.to_dict("records")).write()
    (out / "DONE").write_text("ok")
    print("\n".join(rep))
