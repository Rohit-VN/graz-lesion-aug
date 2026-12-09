"""Patient-cluster bootstrap weights, BCa, permutation helpers."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def cluster_weights(patients: np.ndarray, rng: np.random.Generator | None, identity: bool = False) -> dict:
    """Multinomial patient resampling within one fold -> {patient_id: count}."""
    u = np.unique(patients)
    if identity or rng is None:
        c = np.ones(len(u))
    else:
        c = rng.multinomial(len(u), np.full(len(u), 1 / len(u)))
    return dict(zip(u.tolist(), c.astype(float).tolist()))


def bca(theta_hat, boots, jack, alpha=0.05):
    boots = np.asarray(boots); jack = np.asarray(jack)
    p = np.clip(np.mean(boots < theta_hat), 1e-6, 1 - 1e-6)
    z0 = norm.ppf(p)
    d = jack.mean() - jack
    a = (d ** 3).sum() / (6 * ((d ** 2).sum()) ** 1.5 + 1e-12)
    zs = norm.ppf([alpha / 2, 1 - alpha / 2])
    q = norm.cdf(z0 + (z0 + zs) / (1 - a * (z0 + zs)))
    return np.quantile(boots, q)


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items); out = {}; run = 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out
