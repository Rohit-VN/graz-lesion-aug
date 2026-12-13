"""Laptop projection of the round-2 queue with the §3.1 cost model (PLAN_ROUND2 §3, recheck item 5)."""
from __future__ import annotations

import pandas as pd

from gla.det.cost import IMG_PER_S, OVERHEAD, RATE, SETUP_UNITS, project


def queue_sizes(cfg, queue_file: str = "configs/queue_r2.yaml", allow_pri7: bool = False) -> list[dict]:
    """Per job: n_img from a dry-run of build_arm (placeholder hard negatives, S random negatives rebuilt from the
    mirror), epochs 40 (rule 4.6-3 default). Pools that exist only after VM steps (harm/proc) are sized like CP."""
    from gla.data import store
    from gla.data.r2lists import build_all_inner, placeholder_hardneg
    from gla.det.queue import load_queue_r2
    from gla.det.yolo import arm_entries
    from omegaconf import OmegaConf
    lists = {f: store.lists(cfg, f) for f in range(cfg.splits.n_folds)}
    allf = build_all_inner(store.images(cfg), store.lesions(cfg), store.folds(cfg), lists, int(cfg.global_seed))
    hn = {f: placeholder_hardneg(cfg, f) for f in lists}
    jobs = []
    for g in load_queue_r2(queue_file, allow_pri7):
        for j in g["jobs"]:
            arm, f = j["arm"], j["fold"]
            spec = cfg.arms[arm]
            try:
                n = len(arm_entries(cfg, arm, f, hard_negatives=hn[f], s_random=allf[f]["s_random"]["negatives"])[0])
            except FileNotFoundError:
                c2 = OmegaConf.to_container(spec, resolve=True)
                c2["synth"] = [dict(s, source="cp") for s in c2["synth"]]
                cfg.arms["_proj"] = c2
                n = len(arm_entries(cfg, "_proj", f, hard_negatives=hn[f], s_random=allf[f]["s_random"]["negatives"])[0])
                del cfg.arms["_proj"]
            jobs.append(dict(pri=j["pri"], name=j["name"], n_img=n, epochs=40))
    return jobs


def projection_text(cfg, balance: float, reserve: float = 6.0, ips: float = IMG_PER_S, rate: float = RATE) -> tuple[str, bool]:
    df = project(queue_sizes(cfg), ips, rate)
    setup = float(sum(SETUP_UNITS.values()))
    avail = balance - reserve - setup
    by = df.groupby("pri").agg(runs=("name", "size"), units=("units", "sum")).reset_index()
    by["units_x1.1"] = by.units * OVERHEAD
    by["cum_x1.1"] = by["units_x1.1"].cumsum()
    p12 = float(by.loc[by.pri <= 2, "units_x1.1"].sum())
    ok = p12 <= avail
    fits = by[by["cum_x1.1"] <= avail].pri.tolist()
    L = ["## Cost projection (PLAN_ROUND2 §3.1 model; laptop dry-run sizes)", "",
         f"Model: minutes = n_img × epochs / {ips:.0f} img/s / 60 + 3.0 (prediction); units = minutes / 60 × {rate} "
         f"per L4 hour; guard factor ×{OVERHEAD}. Epochs 40 (rule 4.6-3 default; E = 60 runs 500 + 500 negatives, "
         "≈ the same image-epochs).", "",
         f"- Balance **{balance:.2f}** − reserve **{reserve:.0f}** − setup (pri 0) **{setup:.2f}** "
         f"({', '.join(f'{k} {v}' for k, v in SETUP_UNITS.items())}) = available for the queue **{avail:.2f}** units.",
         f"- Pri 1–2 (27 runs) projected **{by.loc[by.pri <= 2, 'units'].sum():.2f}** units, ×{OVERHEAD} = **{p12:.2f}** → "
         + ("**fits** (" if ok else "**DOES NOT FIT** (") + f"margin {avail - p12:+.2f}).",
         f"- Priority groups that fit cumulatively (×{OVERHEAD}): {fits}; the VM guard cuts the rest in the order 7 → 3.", "",
         "| pri | runs | units | units ×1.1 | cumulative ×1.1 |", "|---|---|---|---|---|"]
    L += [f"| {int(r.pri)} | {int(r.runs)} | {r.units:.2f} | {r['units_x1.1']:.2f} | {r['cum_x1.1']:.2f} |" for _, r in by.iterrows()]
    L += ["", "| run | pri | n_img | epochs | minutes | units |", "|---|---|---|---|---|---|"]
    L += [f"| {r['name']} | {r.pri} | {r.n_img} | {r.epochs} | {r.minutes:.1f} | {r.units:.3f} |" for _, r in df.iterrows()]
    return "\n".join(L) + "\n", ok
