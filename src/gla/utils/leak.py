"""Leakage guard: nothing from test-fold patients may enter fold-f training artefacts."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd


class LeakError(AssertionError):
    pass


_TEST_PATIENTS: dict[int, frozenset] = {}


def register_folds(folds_df: pd.DataFrame) -> None:
    """folds_df: columns patient_id, fold (fold = test fold of that patient)."""
    _TEST_PATIENTS.clear()
    for f, g in folds_df.groupby("fold"):
        _TEST_PATIENTS[int(f)] = frozenset(int(p) for p in g.patient_id.unique())


def load_folds(path: Path) -> None:
    register_folds(pd.read_parquet(path))


def test_patients(fold: int) -> frozenset:
    if fold not in _TEST_PATIENTS:
        raise LeakError(f"folds not registered for fold {fold}; call register_folds/load_folds first")
    return _TEST_PATIENTS[fold]


def assert_no_leak(fold: int, patient_ids, what: str = "") -> None:
    """Raise LeakError if any patient id belongs to the test fold `fold`."""
    bad = set(int(p) for p in patient_ids) & test_patients(fold)
    if bad:
        raise LeakError(f"LEAK in {what or 'builder'} fold {fold}: {len(bad)} test patients, e.g. {sorted(bad)[:5]}")


def assert_only_test(fold: int, patient_ids, what: str = "") -> None:
    """For test-side artefacts (fingerprint hosts, test lists): every patient must be in the test fold."""
    bad = set(int(p) for p in patient_ids) - test_patients(fold)
    if bad:
        raise LeakError(f"{what}: {len(bad)} non-test patients in a test-side list for fold {fold}")
