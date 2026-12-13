"""PLAN_ROUND2 §6.3: round-2 list leak guards (laptop mirror; skipped if absent)."""
import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
MIRROR = REPO / "mirror"
pytestmark = pytest.mark.skipif(not (MIRROR / "cache" / "splits" / "fold0.json").exists(), reason="mirror absent")


@pytest.fixture(scope="module")
def d():
    os.environ["GLA_PATHS"] = str(REPO / "configs" / "paths_mirror.yaml")
    from gla.data import store
    from gla.data.r2lists import build_all_inner, placeholder_hardneg
    from gla.utils.config import load_config
    cfg = load_config()
    cfg.paths = {k: str(REPO / v) if not str(v).startswith("/") else v for k, v in cfg.paths.items()}
    img, les, folds = store.images(cfg), store.lesions(cfg), store.folds(cfg)
    lists = {f: store.lists(cfg, f) for f in range(3)}
    allf = build_all_inner(img, les, folds, lists, int(cfg.global_seed))
    hn = {f: placeholder_hardneg(cfg, f) for f in range(3)}
    pid = img.set_index("filestem").patient_id
    test_p = {f: set(folds[folds.fold == f].patient_id) for f in range(3)}
    return dict(cfg=cfg, allf=allf, hn=hn, pid=pid, test_p=test_p, lists=lists, les_p=set(les.patient_id), les=les)


def _pats(d, stems):
    return {int(d["pid"].loc[s]) for s in stems}


def test_no_test_patients(d):
    for f, v in d["allf"].items():
        stems = v["pretrain"]["train"] + v["pretrain"]["val"] + v["mine_pool"]["pool"] + v["s_random"]["negatives"] + d["hn"][f]
        if v["inner"]:
            stems += v["inner"]["positives"] + v["inner"]["negatives"]
        assert not _pats(d, stems) & d["test_p"][f]


def test_no_lesion_patient_in_negatives(d):
    for f, v in d["allf"].items():
        for stems in (v["mine_pool"]["pool"], v["s_random"]["negatives"], d["hn"][f]):
            assert not _pats(d, stems) & d["les_p"]
        assert not set(v["s_random"]["topup"]) & set(d["hn"][f])
        assert not set(v["s_random"]["topup"]) & set(v["mine_pool"]["pool"])
        assert len(v["s_random"]["negatives"]) == 1000


def test_hardneg_disjoint_from_hosts_val_inner(d):
    for f, v in d["allf"].items():
        L = d["lists"][f]
        bad = set(L["hosts"]) | set(L["val"]) | set(L["negatives"]) | set(v["pretrain"]["val"])
        if v["inner"]:
            bad |= set(v["inner"]["positives"]) | set(v["inner"]["negatives"])
            assert not _pats(d, d["hn"][f]) & (set(v["inner"]["lesion_patients"]) | set(v["inner"]["negative_patients"]))
        assert not set(d["hn"][f]) & bad


def test_pretrain_no_positive_no_inner_patient(d):
    for f, v in d["allf"].items():
        tr = v["pretrain"]["train"]
        assert not set(tr) & set(d["lists"][f]["positives"])
        assert not set(tr) & set(v["pretrain"]["val"])
        assert 250 <= len(v["pretrain"]["val"]) <= 330
        if v["inner"]:
            assert not _pats(d, tr) & (set(v["inner"]["lesion_patients"]) | set(v["inner"]["negative_patients"]))


def test_inner_val_constraints(d):
    les = d["les"]
    for f in (0, 1):
        iv = d["allf"][f]["inner"]
        cnt = les[les.patient_id.isin(iv["lesion_patients"])].groupby("patient_id").size()
        assert len(iv["lesion_patients"]) == 4 and 5 <= cnt.sum() <= 8 and cnt.max() < 4
        src = 1 - f
        assert set(iv["lesion_patients"]) <= d["test_p"][src]
        assert len(iv["negatives"]) >= 1000
        assert not _pats(d, iv["negatives"]) & d["les_p"]
    assert d["allf"][2]["inner"] is None


def test_final_hardneg_exclusions_replaced_from_501():
    import pandas as pd
    from gla.data.r2lists import final_hardneg
    rk = pd.DataFrame(dict(filestem=[f"s{i:04d}" for i in range(600)], rank=range(1, 601)))
    hn, ex = final_hardneg(rk, {"s0003", "s0010", "s0599"})
    assert len(hn) == 500 and ex == ["s0003", "s0010"] and hn[-2:] == ["s0500", "s0501"] and "s0003" not in hn


def test_leak_guard_fires():
    import pandas as pd
    from gla.utils.leak import LeakError, assert_no_leak, register_folds
    register_folds(pd.DataFrame(dict(patient_id=[1, 2], fold=[0, 1])))
    with pytest.raises(LeakError):
        assert_no_leak(0, [1], "x")
