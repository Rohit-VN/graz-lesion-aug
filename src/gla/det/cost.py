"""PLAN_ROUND2 §3.1 cost model (recalibrated from finished runs) + projection of the round-2 queue."""
from __future__ import annotations

import numpy as np
import pandas as pd

IMG_PER_S = 49.0      # G1 measurement; replaced by the running median of finished runs (results.csv 'time' column)
PRED_MIN = 3.0        # test prediction (~6.8k images) + fp splits + model load
RATE = 2.73           # units per L4 hour (results/budget.csv)
OVERHEAD = 1.1        # guard factor on the estimate (rule 4.6-5)
SETUP_UNITS = {       # PLAN_ROUND2 §3.2 priority-0 line items (units)
    "vm_data_restore_2_sessions": 2.3,
    "hard_negative_mining": 0.65,
    "graz8_pretrain_3_folds": 4.0,
    "inner_runs_f0_f1": 3.3,
    "harm_pilot_pools_r1_cpnull": 0.5,
}


def run_minutes(n_img: int, epochs: int, ips: float = IMG_PER_S, pred_min: float = PRED_MIN) -> float:
    return n_img * epochs / ips / 60.0 + pred_min


def units(minutes: float, rate: float = RATE) -> float:
    return minutes / 60.0 * rate


def ips_from_results(results_csv, n_img: int, epochs: int | None = None) -> float | None:
    """Throughput of a finished run: n_img × epochs / train seconds (Ultralytics results.csv 'time' = cumulative s)."""
    try:
        df = pd.read_csv(results_csv); df.columns = [c.strip() for c in df.columns]
        if "time" not in df.columns or len(df) == 0:
            return None
        sec = float(df["time"].iloc[-1]); ep = int(epochs or len(df))
        return n_img * ep / sec if sec > 0 else None
    except (OSError, ValueError, KeyError):
        return None


def calibrated_ips(observed: list[float], default: float = IMG_PER_S) -> float:
    obs = [x for x in observed if x and np.isfinite(x)]
    return float(np.median(obs)) if obs else default


def project(jobs: list[dict], ips: float = IMG_PER_S, rate: float = RATE) -> pd.DataFrame:
    """jobs: dicts with pri, name, n_img, epochs. Returns per-job minutes/units and cumulative units."""
    rows = []
    for j in jobs:
        m = run_minutes(int(j["n_img"]), int(j["epochs"]), ips)
        rows.append(dict(j, minutes=round(m, 2), units=round(units(m, rate), 3)))
    df = pd.DataFrame(rows)
    if len(df):
        df["cum_units"] = df.units.cumsum().round(3)
    return df
