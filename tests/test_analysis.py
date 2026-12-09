import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from gla.eval.analysis import (FoldArm, FoldTruth, PairedFold, _ap_from_sorted, fingerprint, fold_threshold,
                               pooled_sens, primary_analysis)
from gla.eval.froc import match, sens_at_fp
from gla.eval.simulate import make_world, sim_preds

ECFG = OmegaConf.create(dict(hit_iou=0.3, centre_hit=True, fp_targets_primary=[0.01, 0.02, 0.05, 0.1],
                             fp_targets_curve=[0.01, 0.1, 1.0], bootstrap_B=50, jackknife_groups=10, permutations=50,
                             primary_contrasts=[["X", "Y"]]))


def _world(seed=0):
    rng = np.random.default_rng(seed)
    truths, zs = make_world(rng, n_pat_fold=(60, 60, 60))
    return rng, truths, zs


def test_sorted_sens_matches_reference():
    rng, truths, zs = _world()
    t = truths[0]
    p = sim_preds(rng, t, zs[0], -1.0)
    fa = FoldArm.build(p, t)
    s_new = pooled_sens([fa], [t], [np.ones(len(t.patients))], [0.01, 0.05, 0.1, 0.5])
    li = match(p, t.lesions)
    s_ref, _ = sens_at_fp(p.conf.values, li, np.ones(len(p)), np.ones(len(t.lesions)), len(t.images),
                          [0.01, 0.05, 0.1, 0.5])
    assert np.allclose(s_new, s_ref)


def test_identity_permutation_reproduces_arms():
    rng, truths, zs = _world(1)
    t = truths[0]
    x = FoldArm.build(sim_preds(rng, t, zs[0], 0.5), t); y = FoldArm.build(sim_preds(rng, t, zs[0], -1.0), t)
    pf = PairedFold.build(x, y)
    tg = [0.01, 0.05, 0.1]
    no_swap = np.zeros(len(t.patients), bool); all_swap = ~no_swap
    sx = pooled_sens([x], [t], [np.ones(len(t.patients))], tg) * len(t.lesions)
    sy = pooled_sens([y], [t], [np.ones(len(t.patients))], tg) * len(t.lesions)
    assert np.allclose(pf.arm_detected(no_swap, t, tg, True)[0], sx)
    assert np.allclose(pf.arm_detected(no_swap, t, tg, False)[0], sy)
    assert np.allclose(pf.arm_detected(all_swap, t, tg, True)[0], sy)


def test_primary_analysis_runs_and_detects_large_effect():
    rng, truths, zs = _world(2)
    px = [sim_preds(rng, t, z, 3.0) for t, z in zip(truths, zs)]
    py = [sim_preds(rng, t, z, -3.0) for t, z in zip(truths, zs)]
    r = primary_analysis({"X": px, "Y": py}, truths, ECFG, seed=0)
    c = r["contrasts"].iloc[0]
    assert c["diff"] > 0.3 and c["lo"] > 0 and c["p_perm"] < 0.05
    m = r["main"].set_index("arm")
    assert 0 <= m.loc["Y", "froc4"] < m.loc["X", "froc4"] <= 1
    assert set(r["curves"].arm) == {"X", "Y"}


def test_identical_arms_zero_diff():
    rng, truths, zs = _world(3)
    px = [sim_preds(rng, t, z, 0.0) for t, z in zip(truths, zs)]
    r = primary_analysis({"X": px, "Y": [p.copy() for p in px]}, truths, ECFG, seed=0)
    c = r["contrasts"].iloc[0]
    assert c["diff"] == 0 and c["p_perm"] == 1.0


def test_predictions_on_non_test_image_rejected():
    _, truths, _ = _world(4)
    bad = pd.DataFrame(dict(filestem=["nope"], x0=[0.], y0=[0.], x1=[1.], y1=[1.], conf=[0.5]))
    with pytest.raises(ValueError):
        FoldArm.build(bad, truths[0])


def test_ap_perfect_and_duplicate_hits():
    assert _ap_from_sorted(np.array([0, 1, -1]), 2) == pytest.approx(1.0)
    assert _ap_from_sorted(np.array([0, 0, 1]), 2) == pytest.approx(1.0)   # duplicate hit ignored
    assert _ap_from_sorted(np.array([-1, 0]), 2) == pytest.approx(0.25)


def test_fold_threshold_and_fingerprint():
    t = FoldTruth(fold=0, images=pd.DataFrame(dict(filestem=list("abcd"), patient_id=[1, 1, 2, 3])),
                  lesions=pd.DataFrame(dict(filestem=["a"], patient_id=[1], x0=[0.], y0=[0.], x1=[10.], y1=[10.])))
    p = pd.DataFrame(dict(filestem=["a", "b", "c"], x0=[0., 50, 50], y0=[0., 50, 50], x1=[10., 60, 60],
                          y1=[10., 60, 60], conf=[0.9, 0.8, 0.7]))
    fa = FoldArm.build(p, t)
    assert fold_threshold(fa, t, 0.25) == pytest.approx(0.8)
    sites = pd.DataFrame(dict(site_id=["s1", "s2"], host_patient=[5, 6], x0=[0., 0], y0=[0., 0], x1=[10., 10],
                              y1=[10., 10]))
    e = pd.DataFrame(dict(key=["s1", "s2"], x0=[0., 0], y0=[0., 0], x1=[10., 10], y1=[10., 10], conf=[0.9, 0.9]))
    c = pd.DataFrame(dict(key=["s1"], x0=[0.], y0=[0.], x1=[10.], y1=[10.], conf=[0.1]))
    r = fingerprint([e], [c], [sites], [0.5], B=20)
    assert r["rate_empty"] == 1.0 and r["rate_clean"] == 0.0 and r["fi"] == 1.0 and r["discordant_empty_only"] == 2


def test_lock_refuses_without_lock(tmp_path, monkeypatch):
    import gla.eval.lock as lk
    monkeypatch.setattr(lk, "LOCK", tmp_path / "ANALYSIS_LOCK")
    with pytest.raises(PermissionError):
        lk.load_locked_inputs(None)


def test_lock_waits_for_post_done(tmp_path, monkeypatch):
    import datetime as dt
    from omegaconf import OmegaConf
    import gla.eval.lock as lk
    monkeypatch.setattr(lk, "LOCK", tmp_path / "ANALYSIS_LOCK")
    q = tmp_path / "q.yaml"; q.write_text("jobs:\n  - {arm: A0, fold: 0, seed: 0}\n")
    cfg = OmegaConf.create(dict(paths=dict(preds_dir=str(tmp_path / "preds"), logs_dir=str(tmp_path / "logs"))))
    d = tmp_path / "preds" / "A0_f0_s0"; d.mkdir(parents=True)
    (d / "DONE").write_text("ok"); pd.DataFrame(dict(a=[1])).to_parquet(d / "test.parquet")
    t0 = lk._t0()
    early = t0 + dt.timedelta(hours=10)
    assert lk.try_lock(cfg, str(q), now=early) is None          # core done but chain not finished
    (tmp_path / "logs").mkdir(); (tmp_path / "logs" / "POST_DONE").write_text("x")
    r = lk.try_lock(cfg, str(q), now=early)
    assert r is not None and r["reason"] == "all core runs DONE" and (tmp_path / "ANALYSIS_LOCK").exists()


def test_judge_scores_lopo_and_blob():
    from gla.eval.judge import gaussian_blob, judge_scores
    rng = np.random.default_rng(0)
    eL = rng.normal(size=(6, 8)) + np.r_[5, np.zeros(7)]; eN = rng.normal(size=(6, 8)) - np.r_[5, np.zeros(7)]
    E = np.r_[eL, eN]; E /= np.linalg.norm(E, axis=1, keepdims=True)
    kind = np.array(["L"] * 6 + ["N"] * 6); grp = np.array([f"p{i}" for i in range(12)])
    s = judge_scores(E, kind, grp, 3)
    assert (s[:6] > 0).all() and (s[6:] < 0).all()
    # same-patient exclusion: an L item identical to another L of the same patient gains nothing
    E2 = np.r_[E, E[:1]]; k2 = np.r_[kind, ["L"]]; g2 = np.r_[grp, ["p0"]]
    s2 = judge_scores(E2, k2, g2, 1)
    assert s2[-1] == pytest.approx((E2[-1] @ E2[1:6].T).max() - (E2[-1] @ E2[6:12].T).max())  # p0 bank items excluded
    assert np.isfinite(s2).all()
    c = np.full((40, 40), 128, np.uint8)
    b = gaussian_blob(c, rng)
    assert b.shape == c.shape and b.min() < 128 and b[0, 0] == 128


def test_bootstrap_fold_without_lesions_is_finite():
    rng, truths, zs = _world(5)
    arms = [FoldArm.build(sim_preds(rng, t, z, 0.0), t) for t, z in zip(truths, zs)]
    w = [np.ones(len(t.patients)) for t in truths]
    w[0][truths[0].les_pat_idx] = 0.0   # replicate that drew no lesion patient in fold 0
    s = pooled_sens(arms, truths, w, [0.01, 0.1])
    assert np.isfinite(s).all()
