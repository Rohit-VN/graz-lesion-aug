import numpy as np

from gla.gen.pool import c2st_auc, diversity


def test_diversity_identical_zero():
    e = np.tile(np.array([[1.0, 0, 0]]), (5, 1))
    assert abs(diversity(e)) < 1e-9


def test_c2st_separable_and_null():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, (30, 8)); b = rng.normal(3, 1, (30, 8))
    ga = np.arange(30) // 2; gb = np.arange(30) // 2 + 100
    assert c2st_auc(a, ga, b, gb) > 0.95
    b0 = rng.normal(0, 1, (30, 8))
    assert c2st_auc(a, ga, b0, gb) < 0.8
