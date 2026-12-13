"""PLAN_ROUND2 §6.4: seed-averaged analysis."""
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.stats import kstest

from gla.eval.analysis import primary_analysis, primary_analysis_seeds
from gla.eval.simulate import make_world, sim_preds

ECFG = OmegaConf.create(dict(hit_iou=0.3, centre_hit=True, fp_targets_primary=[0.01, 0.02, 0.05, 0.1],
                             fp_targets_curve=[0.01, 0.1, 1.0], bootstrap_B=40, jackknife_groups=10, permutations=40,
                             primary_contrasts=[["X", "Y"], ["X", "Z"]]))


def _arms(seed=0, mus=(0.5, -0.5, 0.0), n_pat=50):
    rng = np.random.default_rng(seed)
    truths, zs = make_world(rng, n_pat_fold=(n_pat,) * 3)
    out = {k: [sim_preds(rng, t, z, mu) for t, z in zip(truths, zs)] for k, mu in zip("XYZ", mus)}
    return truths, out


def test_one_seed_reproduces_single_seed_path():
    truths, a = _arms(0)
    r1 = primary_analysis(a, truths, ECFG, seed=3)
    r2 = primary_analysis_seeds(a, truths, ECFG, contrasts=[("X", "Y"), ("X", "Z")], seed=3, bca_ties=False,
                                holm_contrasts=True, n_perm_secondary=ECFG.permutations)
    m1 = r1["main"].set_index("arm"); m2 = r2["main"].set_index("arm")
    for k in ("froc4", "froc4_lo", "froc4_hi", "img_auroc_pooled"):
        assert np.allclose(m1[k], m2.loc[m1.index, k], atol=1e-12, rtol=0)
    assert np.allclose(m1["ap50_pooled"], m2.loc[m1.index, "ap50_lenient_pooled"])
    c1 = r1["contrasts"].set_index("contrast"); c2 = r2["contrasts"].set_index("contrast")
    for k in ("diff", "lo", "hi", "p_perm", "p_holm"):
        assert np.allclose(c1[k], c2.loc[c1.index, k], atol=1e-12, rtol=0)


def test_two_identical_seeds_equal_one():
    truths, a = _arms(1)
    one = primary_analysis_seeds({k: {0: v} for k, v in a.items()}, truths, ECFG, sequence=[("X", "Y")], seed=0)
    two = primary_analysis_seeds({k: {0: v, 1: [p.copy() for p in v]} for k, v in a.items()}, truths, ECFG,
                                 sequence=[("X", "Y")], seed=0)
    m1 = one["main"].set_index("arm"); m2 = two["main"].set_index("arm")
    assert np.allclose(m1.froc4, m2.froc4) and np.allclose(m1.froc4_lo, m2.froc4_lo)
    assert np.allclose(one["contrasts"]["diff"], two["contrasts"]["diff"])
    assert np.allclose(one["contrasts"]["p_perm"], two["contrasts"]["p_perm"])
    assert two["seed_var_pooled"] == 0.0 and len(two["seeds"]) == 6


def test_permutation_p_uniform_under_null():
    from gla.eval.analysis import FoldArm, PairedFold, permutation_test_seeds, pooled_sens
    rng = np.random.default_rng(11)
    tg = [0.01, 0.02, 0.05, 0.1]
    ps = []
    for i in range(200):
        truths, zs = make_world(rng, n_pat_fold=(40, 40, 40), n_les_fold=(8, 8, 8), les_pat_fold=(5, 5, 5))
        # exchangeable arms: same lesion difficulty, independent noise
        xs = [[FoldArm.build(sim_preds(rng, t, z, 0.0), t) for t, z in zip(truths, zs)] for _ in range(2)]
        ys = [[FoldArm.build(sim_preds(rng, t, z, 0.0), t) for t, z in zip(truths, zs)] for _ in range(2)]
        ones = [np.ones(len(t.patients)) for t in truths]
        obs = np.mean([pooled_sens(x, truths, ones, tg).mean() - pooled_sens(y, truths, ones, tg).mean()
                       for x, y in zip(xs, ys)])
        pairs = [[PairedFold.build(a, b) for a, b in zip(x, y)] for x, y in zip(xs, ys)]
        p, _ = permutation_test_seeds(pairs, truths, tg, 99, i, obs)
        ps.append(p)
    assert kstest(ps, "uniform").pvalue > 0.01


def test_fixed_sequence_stops_at_first_non_rejection():
    truths, a = _arms(2, mus=(3.0, -3.0, 3.0))   # X >> Y (rejects), X == Z in distribution (should not reject)
    a["W"] = a["Y"]
    r = primary_analysis_seeds(a, truths, ECFG, sequence=[[("X", "Y")], [("X", "Z"), ("X", "W")]], seed=0,
                               B=40, n_perm=200)
    c = r["contrasts"].set_index("contrast")
    assert c.at["X-Y", "tested"] and c.at["X-Y", "reject"]
    assert c.at["X-Z", "tested"]
    if not c.at["X-Z", "reject"]:
        assert not c.at["X-W", "tested"] and not c.at["X-W", "reject"]   # stopped although X-W would reject
    # independent family: Q2 is tested even if Q1 had not rejected
    r2 = primary_analysis_seeds(a, truths, ECFG, sequence=[[("X", "Z")], [("X", "Y")]], seed=0, B=40, n_perm=200)
    c2 = r2["contrasts"].set_index("contrast")
    assert c2.at["X-Y", "tested"] and c2.at["X-Y", "reject"]


def test_seed_inflated_interval_wider():
    truths, a = _arms(3)
    rng = np.random.default_rng(5)
    b = {k: {0: v, 1: [p.assign(conf=np.clip(p.conf * rng.uniform(0.3, 1.0, len(p)), 0, 1)) for p in v]} for k, v in a.items()}
    r = primary_analysis_seeds(b, truths, ECFG, sequence=[("X", "Y")], seed=0)
    c = r["contrasts"].iloc[0]
    assert r["seed_var_pooled"] > 0
    assert (c.hi_seedinfl - c.lo_seedinfl) > 0
