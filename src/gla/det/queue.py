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
