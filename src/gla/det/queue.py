"""On-VM sequential queue: build arm -> train -> blind predictions; heartbeat + status file; failures don't block."""
from __future__ import annotations

import threading
import time
import traceback
from pathlib import Path

from omegaconf import OmegaConf

from gla.utils.config import P
from gla.utils.io import write_text


def _heartbeat(path: Path, stop: threading.Event):
    while not stop.is_set():
        write_text(path, time.strftime("%Y-%m-%d %H:%M:%S"))
        stop.wait(60)


def run_queue(cfg, queue_file: str, include_optional: bool = False) -> None:
    from gla.det.yolo import build_arm, predict_split, train
    q = OmegaConf.load(queue_file)
    logs = P(cfg, "logs_dir"); logs.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    threading.Thread(target=_heartbeat, args=(logs / "queue_heartbeat.txt", stop), daemon=True).start()
    jobs = list(q.jobs) + (list(q.get("optional_jobs", [])) if include_optional else [])
    status = []
    for job in jobs:
        name = f"{job.arm}_f{job.fold}_s{job.seed}"
        run_dir = P(cfg, "runs_dir", name)
        t0 = time.time(); state = "ok"
        try:
            if not (run_dir / "DONE").exists():
                data_yaml = build_arm(cfg, job.arm, int(job.fold))
                train(cfg, run_dir, data_yaml, int(job.seed))
            for s in ("test", "fp_empty", "fp_clean"):
                predict_split(cfg, run_dir, int(job.fold), s)
            write_text(P(cfg, "preds_dir", name, "DONE"), "ok")
        except Exception:
            state = "FAILED"
            write_text(logs / f"queue_{name}.err", traceback.format_exc())
            print(traceback.format_exc(), flush=True)
        status.append((job.arm, job.fold, job.seed, state, round((time.time() - t0) / 60, 1)))
        write_text(logs / "queue_status.md", "| arm | fold | seed | state | min |\n|---|---|---|---|---|\n" +
                   "\n".join(f"| {a} | {f} | {s} | {st} | {m} |" for a, f, s, st, m in status) +
                   f"\n\nupdated {time.strftime('%c')}\n")
    write_text(logs / "QUEUE_DONE", time.strftime("%c"))
    stop.set()


# ===================================================================== ROUND 2 queue (PLAN_ROUND2 WP3.6 / WP7)
import json
import subprocess
import sys

from gla.utils.io import write_json

R2_SPLITS = ("test", "fp_empty", "fp_clean", "fp_cpnull")


def load_queue_r2(queue_file: str, allow_pri7: bool = False) -> list[dict]:
    """Groups in priority order; inside a group jobs sorted by fold, then arm, then seed."""
    q = OmegaConf.load(queue_file)
    groups = []
    for g in sorted(q.groups, key=lambda g: int(g.pri)):
        if bool(g.get("optional", False)) and not allow_pri7:
            continue
        jobs = sorted([dict(arm=str(j.arm), fold=int(j.fold), seed=int(j.seed)) for j in g.jobs],
                      key=lambda j: (j["fold"], j["arm"], j["seed"]))
        for j in jobs:
            j["name"] = f"{j['arm']}_f{j['fold']}_s{j['seed']}"
            j["pri"] = int(g.pri)
        groups.append(dict(pri=int(g.pri), before=g.get("before"), jobs=jobs, optional=bool(g.get("optional", False))))
    return groups


class R2Runner:
    """Real VM actions; tests substitute a fake with the same methods."""
    def __init__(self, cfg):
        self.cfg = cfg

    def estimate(self, job) -> tuple[int, int]:
        from gla.det.yolo import arm_entries, regime_epochs
        entries, _, _ = arm_entries(self.cfg, job["arm"], job["fold"])
        return len(entries), regime_epochs(self.cfg, job["arm"])

    def skip_reason(self, job) -> str | None:
        from gla.det.yolo import pretrain_decision
        dec = pretrain_decision(self.cfg)
        if job["arm"] == "S5COCO" and dec is not None and dec.get("init") == "coco":
            return "DROPPED_RULE_4.6-1"
        try:
            self.estimate(job)
        except FileNotFoundError as e:
            return "MISSING_ARTEFACT" if "MISSING_ARTEFACT" in str(e) else f"MISSING: {e}"
        return None

    def done(self, job) -> bool:
        return (P(self.cfg, "preds_dir", job["name"], "DONE")).exists()

    def run(self, job) -> None:
        from gla.det.yolo import build_arm, predict_split, train
        run_dir = P(self.cfg, "runs_dir", job["name"])
        if not (run_dir / "DONE").exists():
            y = build_arm(self.cfg, job["arm"], job["fold"])
            train(self.cfg, run_dir, y, job["seed"], arm=job["arm"], fold=job["fold"], save_period=-1)
        for s in R2_SPLITS:
            if s == "fp_cpnull" and not P(self.cfg, "artifacts_dir", "synth", f"fold{job['fold']}", "cpnull",
                                          "index.parquet").exists():
                print(f"{job['name']}: no cpnull pool -> fp_cpnull skipped", flush=True); continue
            predict_split(self.cfg, run_dir, job["fold"], s)
        write_text(P(self.cfg, "preds_dir", job["name"], "DONE"), "ok")

    def observed_ips(self) -> list[float]:
        from gla.det.cost import ips_from_results
        out = []
        for d in P(self.cfg, "runs_dir").glob("*_s*"):
            info = P(self.cfg, "work_dir", "arms", d.name.rsplit("_s", 1)[0], "arm_info.json")
            man = d / "manifest.json"
            if (d / "DONE").exists() and info.exists() and man.exists() and (d / "results.csv").exists():
                try:
                    n = json.loads(info.read_text())["n_train"]; ep = json.loads(man.read_text())["epochs"]
                    if json.loads(man.read_text()).get("git_sha") and n:
                        out.append(ips_from_results(d / "results.csv", n, ep))
                except (ValueError, KeyError):
                    pass
        return [x for x in out if x]

    def before(self, cmd: str) -> bool:
        r = subprocess.run([sys.executable, "-m", "gla.cli"] + cmd.split(), cwd=str(Path.cwd()))
        return r.returncode == 0


def run_queue_r2(cfg, queue_file: str, budget_units: float, rate: float = 2.73, allow_pri7: bool = False,
                 runner=None, now=time.time, overhead: float = 1.1) -> list[dict]:
    """Budget-guarded priority queue. budget_units = units that may be spent from logs/VM_START on (balance at VM
    start minus the 6-unit reserve). Before each job: spent + est × overhead ≤ budget_units, else skip (BUDGET);
    spent = (now − VM_START) × rate. logs/STOP_QUEUE stops launching. Failures are retried once at the end of their
    priority group if the budget allows. Writes queue_status.md, queue_r2_status.json, SYNC_READY_<run>,
    QUEUE_R2_DONE."""
    from gla.det.cost import IMG_PER_S, calibrated_ips, run_minutes, units
    runner = runner or R2Runner(cfg)
    logs = P(cfg, "logs_dir"); logs.mkdir(parents=True, exist_ok=True)
    vs = logs / "VM_START"
    if not vs.exists():
        write_text(vs, str(now()))
    t_vm = float(vs.read_text().strip())
    stop = threading.Event()
    threading.Thread(target=_heartbeat, args=(logs / "queue_heartbeat.txt", stop), daemon=True).start()
    status: list[dict] = []

    def spent() -> float:
        return (now() - t_vm) / 3600.0 * rate

    def write_status():
        rows = "\n".join(f"| {s['pri']} | {s['name']} | {s['state']} | {s.get('est_units', '')} | {s.get('minutes', '')} | "
                         f"{s.get('reason', '')} |" for s in status)
        write_text(logs / "queue_status.md", "| pri | run | state | est units | min | reason |\n|---|---|---|---|---|---|\n"
                   + rows + f"\n\nspent ≈ {spent():.2f} of {budget_units:.2f} units · updated {time.strftime('%c')}\n")
        write_json(logs / "queue_r2_status.json", dict(jobs=status, spent_units=round(spent(), 3),
                                                       budget_units=budget_units, rate=rate,
                                                       updated=time.strftime("%Y-%m-%dT%H:%M:%S")))

    def attempt(job, retry=False) -> str:
        rec = dict(pri=job["pri"], name=job["name"], arm=job["arm"], fold=job["fold"], seed=job["seed"],
                   retry=retry)
        status.append(rec)
        if (logs / "STOP_QUEUE").exists():
            rec.update(state="STOPPED", reason="STOP_QUEUE present"); write_status(); return "STOPPED"
        if runner.done(job):
            rec.update(state="ok", reason="already DONE"); write_text(logs / f"SYNC_READY_{job['name']}", "ok")
            write_status(); return "ok"
        why = runner.skip_reason(job)
        if why:
            rec.update(state=why.split(":")[0], reason=why); write_status(); return rec["state"]
        n_img, ep = runner.estimate(job)
        ips = calibrated_ips(runner.observed_ips(), IMG_PER_S)
        est = units(run_minutes(n_img, ep, ips), rate)
        rec.update(est_units=round(est, 3), n_img=n_img, epochs=ep, ips=round(ips, 1))
        if spent() + est * overhead > budget_units:
            rec.update(state="BUDGET", reason=f"spent {spent():.2f} + {est:.2f}×{overhead} > {budget_units:.2f}")
            write_status(); return "BUDGET"
        rec["state"] = "running"; write_status()
        t0 = now()
        try:
            runner.run(job)
            rec["state"] = "ok"
            write_text(logs / f"SYNC_READY_{job['name']}", time.strftime("%c"))
        except Exception:
            rec["state"] = "FAILED"; rec["reason"] = "see logs/queue_" + job["name"] + ".err"
            write_text(logs / f"queue_{job['name']}.err", traceback.format_exc())
            print(traceback.format_exc(), flush=True)
        rec["minutes"] = round((now() - t0) / 60, 1)
        write_status()
        return rec["state"]

    for g in load_queue_r2(queue_file, allow_pri7):
        if (logs / "STOP_QUEUE").exists():
            for j in g["jobs"]:
                status.append(dict(pri=j["pri"], name=j["name"], state="STOPPED", reason="STOP_QUEUE present"))
            write_status(); continue
        if g["before"] and not all(runner.done(j) for j in g["jobs"]):
            if not runner.before(str(g["before"])):
                for j in g["jobs"]:
                    status.append(dict(pri=j["pri"], name=j["name"], state="FAILED", reason=f"before-step '{g['before']}' failed"))
                write_status(); continue
        failed = [j for j in g["jobs"] if attempt(j) == "FAILED"]
        for j in failed:                                   # one retry at the end of the priority group
            attempt(j, retry=True)
    write_text(logs / "QUEUE_R2_DONE", time.strftime("%c"))
    stop.set()
    write_status()
    return status
