import numpy as np
import pandas as pd
import pytest
from gla.data.splits import search_folds, build_lists
from gla.utils.config import load_config
from gla.utils.leak import assert_no_leak, LeakError, register_folds


def fake_images(n_pat=300, seed=0):
    r = np.random.default_rng(seed)
    rows = []
    for p in range(1, n_pat + 1):
        for k in range(r.integers(1, 5)):
            rows.append(dict(filestem=f"{p:04d}_{k}", patient_id=p))
    df = pd.DataFrame(rows)
    df["n_lesion"] = 0
    les_pat = r.choice(df.patient_id.unique(), 25, replace=False)
    for p in les_pat:
        i = df.index[df.patient_id == p][0]
        df.loc[i, "n_lesion"] = int(r.integers(1, 3))
    for c in ["n_boneanomaly", "n_foreignbody", "n_metal", "cast", "diagnosis_uncertain"]:
        df[c] = (r.random(len(df)) < 0.05).astype(int)
    df["n_bonelesion"] = df.n_lesion
    return df


def test_split_integrity_and_leak():
    img = fake_images()
    cfg = load_config(["splits.negatives_per_fold=100", "splits.host_pool_per_fold=50", "splits.val_dummy_size=10",
                       "placement.fingerprint_sites_per_fold=20", "splits.seed_search=10"])
    seed, score, pf, stats = search_folds(img, 3, 10)
    assert pf.patient_id.is_unique and set(pf.fold) == {0, 1, 2}
    assert stats.lesions.sum() == img.n_lesion.sum()
    lists = build_lists(img, pf, cfg)
    pid = img.set_index("filestem").patient_id
    fold_of = pf.set_index("patient_id").fold
    for f, L in lists.items():
        for k in ("positives", "negatives", "hosts", "val"):
            assert (fold_of.loc[pid.loc[L[k]]] != f).all(), k
        assert (fold_of.loc[pid.loc[L["test"]]] == f).all()
        assert not set(L["negatives"]) & set(L["hosts"])
    # union of test lists = all images, disjoint
    allt = sum((L["test"] for L in lists.values()), [])
    assert len(allt) == len(set(allt)) == len(img)


def test_assert_no_leak():
    register_folds(pd.DataFrame(dict(patient_id=[1, 2, 3, 4], fold=[0, 0, 1, 2])))
    assert_no_leak(0, [3, 4])
    with pytest.raises(LeakError):
        assert_no_leak(0, [3, 1])
    with pytest.raises(LeakError):
        assert_no_leak(1, [3])
