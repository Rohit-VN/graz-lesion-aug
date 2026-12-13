"""PLAN_ROUND2 §6.6 + §6.10: BCa tie correction (hand-computed) and finite output on degenerate replicates."""
import numpy as np
from scipy.stats import norm

from gla.eval.stats import bca


def test_half_weight_for_ties_hand_computed():
    boots = np.array([0.1, 0.2, 0.2, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    jack = np.array([1.0, 2.0, 3.0, 4.0])
    theta = 0.2
    # p = mean(b < θ) + 0.5·mean(b == θ) = 0.1 + 0.5·0.3 = 0.25
    d = jack.mean() - jack
    a = (d ** 3).sum() / (6 * ((d ** 2).sum()) ** 1.5 + 1e-12)
    z0 = norm.ppf(0.25)
    zs = norm.ppf([0.025, 0.975])
    q = norm.cdf(z0 + (z0 + zs) / (1 - a * (z0 + zs)))
    assert np.allclose(bca(theta, boots, jack, ties=True), np.quantile(boots, q))
    z0_old = norm.ppf(0.1)
    q_old = norm.cdf(z0_old + (z0_old + zs) / (1 - a * (z0_old + zs)))
    assert np.allclose(bca(theta, boots, jack, ties=False), np.quantile(boots, q_old))


def test_bca_finite_on_degenerate_replicates():
    # round-1 regression: lesion-free replicates gave constant / tied bootstrap values
    lo, hi = bca(0.0, np.zeros(100), np.zeros(10), ties=True)
    assert np.isfinite(lo) and np.isfinite(hi) and lo == hi == 0.0
    lo, hi = bca(0.0, np.zeros(100), np.zeros(10), ties=False)
    assert np.isfinite(lo) and np.isfinite(hi)
