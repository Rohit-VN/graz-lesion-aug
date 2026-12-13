"""Blind rule for round 2 (PLAN_ROUND2 §0.6, recheck item 7): no round-2 test metric without
results/r2/ANALYSIS_LOCK_v2.json; the lock re-verifies round-1 files and records missing runs with reasons."""
import json

import pandas as pd
import pytest
from omegaconf import OmegaConf


def test_load_and_analyze_refuse_without_lock(tmp_path, monkeypatch):
    import gla.eval.lock as lk
    from gla.eval.analysis_r2 import run_analyze2
    monkeypatch.setattr(lk, "LOCK_V2", tmp_path / "ANALYSIS_LOCK_v2.json")
    with pytest.raises(PermissionError):
        lk.load_locked_inputs_v2(None)
    with pytest.raises(PermissionError):
        run_analyze2(OmegaConf.create(dict(eval={})), out_dir=tmp_path / "out")
    assert not (tmp_path / "out").exists() or not any((tmp_path / "out").iterdir())


def test_lock_v2_waits_records_missing_and_reverifies_round1(tmp_path, monkeypatch):
    import gla.eval.lock as lk
    monkeypatch.setattr(lk, "LOCK_V2", tmp_path / "r2" / "ANALYSIS_LOCK_v2.json")
    preds = tmp_path / "preds"; logs = tmp_path / "logs"; logs.mkdir()
    cfg = OmegaConf.create(dict(paths=dict(preds_dir=str(preds), logs_dir=str(logs))))
    q = tmp_path / "q.yaml"
    q.write_text("groups:\n  - pri: 1\n    jobs:\n      - {arm: S5, fold: 0, seed: 0}\n      - {arm: S9, fold: 0, seed: 0}\n")
    d = preds / "S5_f0_s0"; d.mkdir(parents=True)
    pd.DataFrame(dict(key=["a"], conf=[0.5])).to_parquet(d / "test.parquet")
    pd.DataFrame(dict(key=["a"], conf=[0.5])).to_parquet(d / "fp_empty.parquet")
    (d / "DONE").write_text("ok")
    (logs / "queue_r2_status.json").write_text(json.dumps(dict(jobs=[dict(name="S9_f0_s0", state="BUDGET")])))
    # round-1 files: fake v1 lock with one A1 file
    r1 = preds / "A1_f0_s0"; r1.mkdir()
    pd.DataFrame(dict(key=["b"], conf=[0.1])).to_parquet(r1 / "test.parquet")
    from gla.utils.io import file_sha
    v1 = tmp_path / "ANALYSIS_LOCK"; v1.write_text(json.dumps(dict(runs={"A1_f0_s0": {"test.parquet": file_sha(r1 / "test.parquet", 64)}})))
    monkeypatch.setattr(lk, "LOCK", v1)
    assert lk.try_lock_v2(cfg, str(q)) is None                       # queue not finished, not forced
    (logs / "QUEUE_R2_DONE").write_text("x")
    lock = lk.try_lock_v2(cfg, str(q))
    assert set(lock["runs"]) == {"S5_f0_s0"} and lock["missing"] == [dict(name="S9_f0_s0", pri=1, reason="BUDGET")]
    assert "A1_f0_s0" in lock["round1_reverified"]
    # a round-1 file changed after the v1 lock -> refuse
    monkeypatch.setattr(lk, "LOCK_V2", tmp_path / "r2" / "other.json")
    pd.DataFrame(dict(key=["c"], conf=[0.2])).to_parquet(r1 / "test.parquet")
    with pytest.raises(RuntimeError):
        lk.try_lock_v2(cfg, str(q))
