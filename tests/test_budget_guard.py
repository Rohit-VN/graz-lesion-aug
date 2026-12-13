"""PLAN_ROUND2 §6.8: the round-2 queue skips a job when the projection exceeds the budget and honours STOP_QUEUE."""
import json

from omegaconf import OmegaConf

from gla.det.queue import run_queue_r2

QUEUE = """
groups:
  - pri: 1
    jobs:
      - {arm: S5, fold: 0, seed: 0}
      - {arm: S9, fold: 0, seed: 0}
  - pri: 2
    jobs:
      - {arm: S5, fold: 1, seed: 0}
  - pri: 7
    optional: true
    before: "proc"
    jobs:
      - {arm: S5PR, fold: 0, seed: 0}
"""


class Fake:
    def __init__(self, n_img, fail=()):
        self.n_img = n_img; self.ran = []; self.fail = set(fail); self.calls = {}

    def estimate(self, job):
        return self.n_img[job["name"]], 40

    def skip_reason(self, job):
        return None

    def done(self, job):
        return False

    def run(self, job):
        self.calls[job["name"]] = self.calls.get(job["name"], 0) + 1
        if job["name"] in self.fail:
            raise RuntimeError("boom")
        self.ran.append(job["name"])

    def observed_ips(self):
        return []

    def before(self, cmd):
        return False


def _cfg(tmp_path):
    return OmegaConf.create(dict(paths=dict(logs_dir=str(tmp_path / "logs"), preds_dir=str(tmp_path / "preds"))))


def test_budget_skip(tmp_path):
    q = tmp_path / "q.yaml"; q.write_text(QUEUE)
    clock = [1000.0]
    (tmp_path / "logs").mkdir(); (tmp_path / "logs" / "VM_START").write_text("1000.0")
    # S5 f0 ≈ 1645×40/49/60 + 3 = 25.4 min ≈ 1.16 units; a 90 000-image job would cost ≈ 56 units
    f = Fake({"S5_f0_s0": 1645, "S9_f0_s0": 90000, "S5_f1_s0": 1645})
    st = run_queue_r2(_cfg(tmp_path), str(q), budget_units=5.0, runner=f, now=lambda: clock[0])
    s = {r["name"]: r["state"] for r in st if "name" in r}
    assert s["S5_f0_s0"] == "ok" and s["S9_f0_s0"] == "BUDGET" and s["S5_f1_s0"] == "ok"
    assert "S5PR_f0_s0" not in s                         # pri 7 only with --allow-pri7
    assert (tmp_path / "logs" / "SYNC_READY_S5_f0_s0").exists() and (tmp_path / "logs" / "QUEUE_R2_DONE").exists()
    js = json.loads((tmp_path / "logs" / "queue_r2_status.json").read_text())
    assert any(j["state"] == "BUDGET" for j in js["jobs"])


def test_spent_time_counts_against_budget(tmp_path):
    q = tmp_path / "q.yaml"; q.write_text(QUEUE)
    (tmp_path / "logs").mkdir(); (tmp_path / "logs" / "VM_START").write_text("0")
    f = Fake({"S5_f0_s0": 1645, "S9_f0_s0": 1645, "S5_f1_s0": 1645})
    # 1.5 h of VM time already spent at 2.73 units/h = 4.1 units of a 5-unit budget -> nothing fits
    st = run_queue_r2(_cfg(tmp_path), str(q), budget_units=5.0, runner=f, now=lambda: 1.5 * 3600)
    assert all(r["state"] == "BUDGET" for r in st if r.get("name")) and not f.ran


def test_stop_queue(tmp_path):
    q = tmp_path / "q.yaml"; q.write_text(QUEUE)
    (tmp_path / "logs").mkdir(); (tmp_path / "logs" / "VM_START").write_text("0")
    (tmp_path / "logs" / "STOP_QUEUE").write_text("stop")
    f = Fake({"S5_f0_s0": 10, "S9_f0_s0": 10, "S5_f1_s0": 10})
    st = run_queue_r2(_cfg(tmp_path), str(q), budget_units=50.0, runner=f, now=lambda: 0.0)
    assert not f.ran and all(r["state"] == "STOPPED" for r in st if r.get("name"))


def test_failed_job_retried_once_and_before_step(tmp_path):
    q = tmp_path / "q.yaml"; q.write_text(QUEUE)
    (tmp_path / "logs").mkdir(); (tmp_path / "logs" / "VM_START").write_text("0")
    f = Fake({"S5_f0_s0": 10, "S9_f0_s0": 10, "S5_f1_s0": 10, "S5PR_f0_s0": 10}, fail={"S9_f0_s0"})
    st = run_queue_r2(_cfg(tmp_path), str(q), budget_units=50.0, runner=f, now=lambda: 0.0, allow_pri7=True)
    assert f.calls["S9_f0_s0"] == 2
    pr = [r for r in st if r.get("name") == "S5PR_f0_s0"]
    assert pr and pr[0]["state"] == "FAILED" and "before-step" in pr[0]["reason"]
