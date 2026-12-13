"""PLAN_ROUND2 §6.2: arm assembly. Uses the laptop mirror (skipped if absent)."""
import json
import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
MIRROR = REPO / "mirror"
pytestmark = pytest.mark.skipif(not (MIRROR / "cache" / "splits" / "fold0.json").exists(), reason="mirror absent")


@pytest.fixture(scope="module")
def ctx():
    os.environ["GLA_PATHS"] = str(REPO / "configs" / "paths_mirror.yaml")
    from gla.data import store
    from gla.data.r2lists import build_all_inner, placeholder_hardneg
    from gla.utils.config import load_config
    cfg = load_config()
    cfg.paths = {k: str(REPO / v) if not str(v).startswith("/") else v for k, v in cfg.paths.items()}
    lists = {f: store.lists(cfg, f) for f in range(3)}
    allf = build_all_inner(store.images(cfg), store.lesions(cfg), store.folds(cfg), lists, int(cfg.global_seed))
    hn = {f: placeholder_hardneg(cfg, f) for f in range(3)}
    return cfg, allf, hn


@pytest.mark.parametrize("arm", ["A0", "A1", "A2", "A3"])
def test_r_arms_reproduce_round1_train_list_sha(ctx, arm):
    from gla.det.yolo import build_arm
    cfg = ctx[0]
    for f in range(3):
        man = MIRROR / "runs" / f"{arm}_f{f}_s0" / "manifest.json"
        if not man.exists():
            pytest.skip("round-1 manifest absent")
        txt, info = build_arm(cfg, arm, f, out_root=f"/content/gla/work/arms/{arm}_f{f}", dry_run=True)
        assert info["train_txt_sha"] == json.loads(man.read_text())["inputs"]["train_list"], (arm, f)


EXPECTED = {  # fold: (positive images, synthetic sites 4n)
    0: (29, 128), 1: (29, 128), 2: (26, 104)}


@pytest.mark.parametrize("arm,rep,synth", [("S5", 5, 0), ("S9", 9, 0), ("S5CP", 5, 1), ("S5DF", 5, 1), ("S5MX", 5, 1),
                                           ("S5COCO", 5, 0)])
def test_s_arm_counts(ctx, arm, rep, synth):
    from gla.det.yolo import build_arm
    cfg, allf, hn = ctx
    for f in range(3):
        txt, info = build_arm(cfg, arm, f, dry_run=True, hard_negatives=hn[f], s_random=allf[f]["s_random"]["negatives"])
        npos, k = EXPECTED[f]
        assert info["n_train"] == npos * rep + synth * k + 1500, (arm, f, info["counts"])
    if arm == "S5":
        assert build_arm(cfg, "S5", 0, dry_run=True, hard_negatives=hn[0], s_random=allf[0]["s_random"]["negatives"])[1]["n_train"] == 1645


def test_plan_fold0_counts(ctx):
    from gla.det.yolo import build_arm
    cfg, allf, hn = ctx
    kw = dict(dry_run=True, hard_negatives=hn[0], s_random=allf[0]["s_random"]["negatives"])
    assert [build_arm(cfg, a, 0, **kw)[1]["n_train"] for a in ("S5", "S9", "S5CP")] == [1645, 1761, 1773]


def test_even_odd_cover_each_site_once(ctx):
    from gla.det.yolo import arm_entries, synth_sites
    cfg, allf, hn = ctx
    for f in range(3):
        e, counts, _ = arm_entries(cfg, "S5MX", f, hard_negatives=hn[f], s_random=allf[f]["s_random"]["negatives"])
        k = EXPECTED[f][1]
        cp = [n[3:] for n, _, _ in e if n.startswith("cp_")]
        df = [n[5:] for n, _, _ in e if n.startswith("diff_")]
        assert not set(cp) & set(df)
        assert sorted(cp + df) == sorted(synth_sites(cfg, f, k))


def test_polygon_box_same_for_cp_and_df(ctx):
    from gla.det.yolo import arm_entries
    cfg, allf, hn = ctx
    kw = dict(hard_negatives=hn[0], s_random=allf[0]["s_random"]["negatives"])
    cp = {n[3:]: l for n, _, l in arm_entries(cfg, "S5CP", 0, **kw)[0] if n.startswith("cp_")}
    df = {n[5:]: l for n, _, l in arm_entries(cfg, "S5DF", 0, **kw)[0] if n.startswith("diff_")}
    assert cp.keys() == df.keys() and all(cp[s] == df[s] for s in cp)
    # legacy R rule differs for diffusion (changed-component box) at least somewhere
    a3 = {n[5:]: l for n, _, l in arm_entries(cfg, "A3", 0)[0] if n.startswith("diff_")}
    assert any(a3[s] != df[s] for s in a3)


def test_inner_train_excludes_inner_patients(ctx, monkeypatch):
    from gla.data import r2lists
    from gla.det.yolo import arm_entries
    from gla.data import store
    cfg, allf, hn = ctx
    monkeypatch.setattr(r2lists, "load_r2", lambda c, f, kind: allf[f][kind])
    e, counts, info = arm_entries(cfg, "S5", 0, inner=True, hard_negatives=hn[0], s_random=allf[0]["s_random"]["negatives"])
    pid = store.images(cfg).set_index("filestem").patient_id
    inner_p = set(allf[0]["inner"]["lesion_patients"]) | set(allf[0]["inner"]["negative_patients"])
    stems = {n.rsplit("_r", 1)[0] if "_r" in n[-3:] else n for n, _, _ in e}
    assert not any(int(pid.loc[s]) in inner_p for s in stems if s in pid.index)
    assert counts["real_pos"] == (29 - len(allf[0]["inner"]["positives"])) * 5
