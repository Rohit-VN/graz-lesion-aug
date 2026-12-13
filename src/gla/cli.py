"""gla CLI:  python -m gla.cli <step> [--fold f] [--limit N] [--force]"""
from __future__ import annotations

import json
import time
from typing import List, Optional

import typer

from gla.utils.config import load_config

app = typer.Typer(add_completion=False, no_args_is_help=True)
data_app = typer.Typer(no_args_is_help=True)
app.add_typer(data_app, name="data")
queue_app = typer.Typer(no_args_is_help=True)
app.add_typer(queue_app, name="queue")
Opt = typer.Option


def _cfg(over: Optional[List[str]] = None):
    return load_config(over or None)


@data_app.command("all")
def data_all(limit: Optional[int] = None, skip_if_done: bool = Opt(True, "--skip-if-done/--no-skip")):
    """download -> unzip -> inspect -> parse -> convert (idempotent)."""
    from gla.data.pipeline import data_all as run
    run(_cfg(), limit)


@data_app.command("parse")
def data_parse(limit: Optional[int] = None):
    from gla.data.pipeline import parse_and_convert
    parse_and_convert(_cfg(), limit)


@app.command("splits")
def splits(force: bool = False):
    from gla.data.splits import run_splits
    run_splits(_cfg(), force)


@app.command("sites")
def sites(fold: int = Opt(..., "--fold"), force: bool = False):
    from gla.gen.cp import run_sites
    run_sites(_cfg(), fold, force)


@app.command("cp")
def cp(fold: int = Opt(..., "--fold"), force: bool = False):
    from gla.gen.cp import run_cp
    run_cp(_cfg(), fold, force)


@app.command("f1prep")
def f1prep(force: bool = False):
    """splits + sites + CP for all folds (CPU)."""
    from gla.data.splits import run_splits
    from gla.gen.cp import run_cp, run_sites
    cfg = _cfg()
    run_splits(cfg, False)
    for f in range(cfg.splits.n_folds):
        run_sites(cfg, f, force)
        run_cp(cfg, f, force)


@app.command("arm")
def arm(arm: str = Opt(..., "--arm"), fold: int = Opt(..., "--fold"), limit: Optional[int] = None):
    from gla.det.yolo import build_arm
    build_arm(_cfg(), arm, fold, limit)


@app.command("train")
def train(arm: str = Opt(..., "--arm"), fold: int = Opt(..., "--fold"), seed: int = 0, epochs: Optional[int] = None,
          over: Optional[List[str]] = Opt(None, "--set")):
    from gla.det.yolo import build_arm, train as tr
    from gla.utils.config import P
    cfg = _cfg(over)
    y = build_arm(cfg, arm, fold)
    tr(cfg, P(cfg, "runs_dir", f"{arm}_f{fold}_s{seed}"), y, seed, epochs)


@app.command("smoke")
def smoke(fold: int = 0, timing_epochs: int = 2):
    """Smoke: A0 2 epochs on 200 images + predict 50 test images; timing: A1 `timing_epochs` epochs -> G1 numbers."""
    import pandas as pd
    from gla.det.yolo import build_arm, predict_split, train as tr
    from gla.utils.config import P
    from gla.utils.io import write_json
    cfg = _cfg()
    out = {}
    t = time.time()
    y = build_arm(cfg, "A0", fold, limit=200, out_root=P(cfg, "work_dir", "arms", "smoke"))
    rd = P(cfg, "runs_dir", "smoke")
    tr(cfg, rd, y, 0, 2)
    predict_split(cfg, rd, fold, "test", out_dir=P(cfg, "work_dir", "smoke_preds"), limit=50)
    out["smoke_min"] = round((time.time() - t) / 60, 2)
    t = time.time()
    y = build_arm(cfg, "A1", fold)
    rd = P(cfg, "runs_dir", "timing_A1")
    tr(cfg, rd, y, 0, timing_epochs)
    wall = time.time() - t
    out["timing_wall_min"] = round(wall / 60, 2)
    rc = rd / "results.csv"
    per_epoch = None
    if rc.exists():
        df = pd.read_csv(rc); df.columns = [c.strip() for c in df.columns]
        if "time" in df.columns and len(df) >= 2:
            per_epoch = float(df["time"].iloc[-1] - df["time"].iloc[0]) / (len(df) - 1)
        out["results_cols"] = list(df.columns)
    if per_epoch is None:
        per_epoch = wall / timing_epochs
    out["sec_per_epoch"] = round(per_epoch, 1)
    out["projected_40ep_min"] = round((per_epoch * 40 + max(0.0, wall - per_epoch * timing_epochs)) / 60, 1)
    t = time.time()
    predict_split(cfg, rd, fold, "test", out_dir=P(cfg, "work_dir", "timing_preds"))
    out["predict_test_min"] = round((time.time() - t) / 60, 2)
    write_json(P(cfg, "results_dir", "timing.json"), out)
    print(json.dumps(out), flush=True)


@app.command("predict")
def predict(run: str = Opt(..., "--run"), fold: int = Opt(..., "--fold"), split: str = "test"):
    from gla.det.yolo import predict_split
    from gla.utils.config import P
    cfg = _cfg()
    predict_split(cfg, P(cfg, "runs_dir", run), fold, split)


@app.command("empty")
def empty(fold: Optional[int] = None, which: str = "both", limit: Optional[int] = None):
    """Empty inpaints (base SD) for fingerprint sites (fp) and training sites (train); all folds if --fold omitted."""
    from gla.gen.empty import run_empty
    cfg = _cfg()
    inp = None
    folds = [fold] if fold is not None else list(range(cfg.splits.n_folds))
    for w in (["fp", "train"] if which == "both" else [which]):
        for f in folds:
            inp = run_empty(cfg, f, w, limit, inp)


@app.command("lora")
def lora(fold: List[int] = Opt(..., "--fold"), steps: Optional[int] = None, save: Optional[List[int]] = Opt(None, "--save"),
         tag: str = "", force: bool = False, over: Optional[List[str]] = Opt(None, "--set")):
    """Few-shot LoRA on training-fold lesion crops; adapters saved at --save steps (default cfg checkpoint_steps)."""
    from gla.gen.train_lesion_lora import run_lora
    cfg = _cfg(over)
    for f in fold:
        run_lora(cfg, f, steps, save or None, tag, force)


@app.command("pilot")
def pilot(fold: int = 0, force: bool = False):
    """F2 mini-sweep on training-fold sites + automatic G2 decision (artifacts/pilot/fold0/g2.json)."""
    from gla.gen.pool import run_pilot
    run_pilot(_cfg(), fold, force, log=lambda s: print(s, flush=True))


@app.command("pool")
def pool(fold: List[int] = Opt(..., "--fold"), force: bool = False):
    """F3 diffusion pool with the G2 config + automatic G3 rule."""
    from gla.gen.pool import run_pool
    cfg = _cfg()
    for f in fold:
        run_pool(cfg, f, force, log=lambda s: print(s, flush=True))


@app.command("g3")
def g3(mirror: str = Opt("mirror", "--mirror")):
    """G3 gate report (laptop): reports/gates/G3.md from the mirrored per-fold funnel.json files."""
    from datetime import datetime, timezone
    from gla.report.gates import write_g3
    from gla.utils.config import repo_path
    r = write_g3(repo_path(mirror) / "artifacts" / "synth", repo_path("reports", "gates", "G3.md"),
                 time=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))
    print(json.dumps(r))


@queue_app.command("run")
def queue_run(queue: str = Opt("configs/queue_overnight.yaml", "--queue"), optional: bool = False):
    from gla.det.queue import run_queue
    run_queue(_cfg(), queue, optional)


@app.command("judge")
def judge(fold: List[int] = Opt([0, 1, 2], "--fold"), force: bool = False):
    """F5: B12 judge validation + C2ST (DINOv2) -> results/judge.json (VM)."""
    from gla.eval.judge import run_judge
    run_judge(_cfg(), tuple(fold), force, log=lambda s: print(s, flush=True))


@app.command("dajpred")
def dajpred():
    """F5 detector-as-judge: A0 fold-f model predicts its fold's accepted diffusion images (VM)."""
    from gla.det.yolo import predict_split
    from gla.utils.config import P
    cfg = _cfg()
    for f in range(3):
        rd = P(cfg, "runs_dir", f"A0_f{f}_s0")
        if (rd / "DONE").exists():
            predict_split(cfg, rd, f, "synth_diff")


@app.command("lock")
def lock(queue: str = Opt("configs/queue_overnight.yaml", "--queue"), deadline_h: float = 22.0):
    """G5 auto lock (laptop, mirror paths): all core runs DONE or T0 + deadline_h."""
    from gla.eval.lock import try_lock
    r = try_lock(_cfg(), queue, deadline_h=deadline_h)
    print("NOT LOCKED (core runs missing, before deadline)" if r is None else json.dumps(
        {k: v for k, v in r.items() if k != "runs"}, indent=1))


@app.command("analyze")
def analyze(b: Optional[int] = Opt(None, "--B"), perms: Optional[int] = None, seed: int = 0):
    """F6 primary + secondary analysis on locked predictions (refuses without results/ANALYSIS_LOCK)."""
    from gla.eval.lock import run_f6
    r = run_f6(_cfg(), B=b, n_perm=perms, seed=seed)
    print(r["main"].to_string()); print(r["contrasts"].to_string())


@app.command("simstats")
def simstats(n_sims: int = 200, b: int = Opt(200, "--B"), perms: int = 500, seed: int = 0):
    """Stats simulation on synthetic predictions -> reports/stats_simulation.md (+ results/stats_simulation.csv)."""
    from gla.eval.simulate import run_simulation, summarise
    from gla.utils.config import repo_path
    from gla.utils.io import write_text
    cfg = _cfg()
    df = run_simulation(cfg.eval, n_sims=n_sims, B=b, n_perm=perms, seed=seed, log=lambda s: print(s, flush=True))
    df.to_csv(repo_path("results", "stats_simulation.csv"), index=False)
    write_text(repo_path("reports", "stats_simulation.md"), summarise(df, b, perms))
    print(summarise(df, b, perms))


@app.command("supcrops")
def supcrops(force: bool = False):
    """F7 supplement (VM): export all real lesion crops -> artifacts/supp/real (descriptive figure only)."""
    from gla.data import store
    from gla.report.supplement import export_real_crops
    from gla.utils.config import P
    cfg = _cfg()
    print(export_real_crops(store.lesions(cfg), P(cfg, "cache_dir", "native8"), P(cfg, "artifacts_dir", "supp", "real"),
                            force))


@app.command("report")
def report(results: str = Opt("results", "--results"), mirror: str = Opt("mirror", "--mirror")):
    """F7 (laptop): figures (reports/figs) + Markdown tables (reports/results_tables.md) from F6 outputs + funnels."""
    from pathlib import Path
    from gla.report.figures import make_all
    from gla.report.tables import build
    from gla.utils.config import repo_path
    res = repo_path(results); mir = repo_path(mirror)
    synth = mir / "artifacts" / "synth"
    paths = make_all(res, repo_path("reports", "figs"), synth if synth.exists() else None)
    build(res, synth if synth.exists() else None, repo_path("reports", "results_tables.md"),
          judge_json=mir / "results" / "judge.json")
    from gla.report.supplement import make_supplement
    paths += make_supplement(synth, mir / "artifacts" / "supp" / "real", repo_path("reports", "figs"))
    print("\n".join(str(Path(p)) for p in paths))


@app.command("deliver")
def deliver(mirror: str = Opt("mirror", "--mirror")):
    """F7 (laptop): final_report.md (+ .docx) and slides.pptx from the draft, results tables and figures."""
    from gla.report.assemble import assemble
    from gla.report.docx_export import md_to_docx
    from gla.report.slides import build as build_slides
    from gla.utils.config import repo_path
    rep = repo_path("reports"); locked = repo_path("results", "ANALYSIS_LOCK").exists()
    md = assemble(rep, locked)
    print(md, md_to_docx(md, rep / "final_report.docx"), build_slides(repo_path(), rep / "slides.pptx", repo_path(mirror)),
          sep="\n")


@app.command("info")
def info():
    from omegaconf import OmegaConf
    print(OmegaConf.to_yaml(_cfg()))


# ============================================================================================== ROUND 2 (PLAN_ROUND2)
@app.command("r2inventory")
def r2inventory(mirror: str = Opt("mirror", "--mirror"), out: str = Opt("docs/R2_INVENTORY.md", "--out"),
                json_out: str = Opt("configs/r2_inventory.json", "--json-out")):
    """WP0 (laptop): inventory + SHA-256 of mirror/ vs manifests/ANALYSIS_LOCK -> docs/R2_INVENTORY.md."""
    from gla.utils.config import repo_path
    from gla.utils.inventory import write_inventory
    r = write_inventory(repo_path(mirror), repo_path(out), repo_path(json_out))
    print(json.dumps(r, indent=1))
    if r["blocked"] or r["failed"]:
        raise typer.Exit(2)


@app.command("r2verify")
def r2verify(inv: str = Opt("configs/r2_inventory.json", "--inv")):
    """WP3/WP6 (VM): verify uploaded mirror artefacts under vm_root against configs/r2_inventory.json."""
    from gla.utils.config import P, repo_path
    from gla.utils.inventory import verify_against_inventory
    from gla.utils.io import write_json
    cfg = _cfg()
    r = verify_against_inventory(P(cfg, "vm_root"), repo_path(inv))
    write_json(P(cfg, "results_dir", "r2", "verify_upload.json"), r)
    print(json.dumps(r, indent=1))
    if not r["ok"]:
        raise typer.Exit(3)


@app.command("r1explore")
def r1explore(b: int = Opt(2000, "--B"), perms: int = Opt(2000, "--perms"), seed: int = 0,
              repro: bool = Opt(False, "--repro/--no-repro")):
    """WP1 (laptop, GLA_PATHS=configs/paths_mirror.yaml): EXPLORATORY round-1 re-analysis -> results/exploratory_r1/."""
    from gla.eval.explore_r1 import reproduction_check, run_r1explore
    cfg = _cfg()
    r = run_r1explore(cfg, B=b, n_perm=perms, seed=seed)
    print(json.dumps(r, indent=1, default=str))
    if repro:
        rr = reproduction_check(cfg)
        print(json.dumps({k: v for k, v in rr.items() if k in ("ok", "max_abs_diff_main", "max_abs_diff_contrasts")}))


@app.command("simstats2")
def simstats2(n_sims: int = 150, b: int = Opt(200, "--B"), perms: int = 500, seed: int = 0, n_jobs: int = 2):
    """WP2.8 (laptop): simulation v2 (real lesion counts, 2 seeds, seed noise) -> reports/r2/stats_simulation_v2.md."""
    from gla.eval.simulate import lesion_counts_per_fold, run_simulation_v2, summarise_v2
    from gla.utils.config import repo_path
    from gla.utils.io import write_json, write_text
    cfg = _cfg()
    counts = lesion_counts_per_fold(cfg)
    df, info = run_simulation_v2(cfg.eval, counts, n_sims=n_sims, B=b, n_perm=perms, seed=seed, n_jobs=n_jobs,
                                 log=lambda s: print(s, flush=True))
    df.to_csv(repo_path("results", "r2", "stats_simulation_v2.csv"), index=False)
    md, summ = summarise_v2(df, info, b, perms, counts)
    write_text(repo_path("reports", "r2", "stats_simulation_v2.md"), md)
    write_json(repo_path("results", "r2", "stats_simulation_v2.json"), dict(info=info, summary=summ, counts=counts,
                                                                           n_sims=n_sims, B=b, n_perm=perms))
    print(md)


if __name__ == "__main__":
    app()
