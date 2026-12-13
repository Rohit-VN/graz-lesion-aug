"""PLAN_ROUND2 §6.7: duplicate hits are FP under VOC AP and ignored under lenient AP."""
import numpy as np
import pytest

from gla.eval.analysis import _ap_from_sorted, _ap_voc_from_sorted


def test_duplicate_hit_fp_under_voc_ignored_under_lenient():
    seq = np.array([0, 0, 1])          # lesion 0 hit twice, then lesion 1
    assert _ap_from_sorted(seq, 2) == pytest.approx(1.0)
    # VOC: precision 1 at recall 0.5, then FP (1/2), then TP at recall 1 with precision 2/3 -> 0.5·1 + 0.5·2/3
    assert _ap_voc_from_sorted(seq, 2) == pytest.approx(0.5 + 0.5 * 2 / 3)


def test_voc_equals_lenient_without_duplicates():
    seq = np.array([0, -1, 1, -1, 2])
    assert _ap_voc_from_sorted(seq, 4) == pytest.approx(_ap_from_sorted(seq, 4))
    assert np.isnan(_ap_voc_from_sorted(np.array([], int), 0))
