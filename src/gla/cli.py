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
          over: Optional[List[str]] = Opt(None, "--set"), inner: bool = Opt(False, "--inner"),
          save_period: Optional[int] = Opt(None, "--save-period"), ckpt_every: int = Opt(0, "--ckpt-every")):
    """Build the arm and train. Round-2 arms resolve regime init/hyp/epochs; --inner builds the inner-train list
    (run S5_f{f}_inner_s{seed}); --ckpt-every 10 keeps weights/ckpt_e{10,20,..}.pt for the epoch rule."""
    from gla.det.yolo import build_arm, train as tr
    from gla.utils.config import P
    cfg = _cfg(over)
    y = build_arm(cfg, arm, fold, inner=inner)
    name = f"{arm}_f{fold}" + ("_inner" if inner else "") + f"_s{seed}"
    r2 = "regime" in cfg.arms[arm]
    tr(cfg, P(cfg, "runs_dir", name), y, seed, epochs, arm=arm if r2 else None, fold=fold, save_period=save_period,
       ckpt_every=ckpt_every)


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
def predict(run: str = Opt(..., "--run"), fold: int = Opt(..., "--fold"), split: str = "test",
            out_sub: Optional[str] = Opt(None, "--out-sub", help="output dir relative to preds_dir (default: <run>)")):
    from gla.det.yolo import predict_split
    from gla.utils.config import P
    cfg = _cfg()
    predict_split(cfg, P(cfg, "runs_dir", run), fold, split, out_dir=P(cfg, "preds_dir", out_sub) if out_sub else None)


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
def queue_run(queue: str = Opt("configs/queue_overnight.yaml", "--queue"), optional: bool = False,
              budget_units: Optional[float] = Opt(None, "--budget-units"), rate: float = Opt(2.73, "--rate"),
              allow_pri7: bool = Opt(False, "--allow-pri7")):
    """Round 1: sequential `jobs` queue. Round 2 (file with `groups`): budget-guarded priority queue
    (--budget-units = balance at VM start − 6-unit reserve; spent = VM time since logs/VM_START × rate)."""
    from omegaconf import OmegaConf
    from gla.det.queue import run_queue, run_queue_r2
    if "groups" in OmegaConf.load(queue):
        if budget_units is None:
            raise typer.BadParameter("--budget-units is required for the round-2 queue")
        run_queue_r2(_cfg(), queue, budget_units, rate, allow_pri7)
    else:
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


@app.command("versions")
def versions():
    """VM: record torch/ultralytics/diffusers/peft versions -> results/r2/versions.json (warn if not the lock)."""
    import importlib.metadata as md
    from gla.utils.config import P
    from gla.utils.inventory import lock_versions
    from gla.utils.io import write_json
    cfg = _cfg()
    got = {}
    for k in ("torch", "ultralytics", "diffusers", "peft", "transformers", "opencv-python-headless", "scikit-learn", "numpy"):
        try:
            got[k] = md.version(k)
        except md.PackageNotFoundError:
            got[k] = None
    want = lock_versions()
    warn = [k for k, v in want.items() if "pinned" in v or "recorded" in v
            if got.get(k) is not None and not str(v).startswith(str(got[k]).split("+")[0])]
    write_json(P(cfg, "results_dir", "r2", "versions.json"), dict(installed=got, lock=want, mismatch=warn))
    print(json.dumps(dict(installed=got, mismatch=warn), indent=1))


@app.command("r2data")
def r2data():
    """VM (WP3.1): download -> unzip -> parse (vs mirror meta) -> splits (assert byte-identical) -> convert (scope)."""
    from gla.data.pipeline import data_r2
    print(json.dumps(data_r2(_cfg()), indent=1))


@app.command("r2lists")
def r2lists(stage: str = Opt(..., "--stage", help="inner | final"), exclusions: Optional[str] = Opt(None, "--exclusions"),
            force: bool = False):
    """WP3.2: round-2 lists (inner val, pretrain, S random negatives, mining pool; final = hard negatives)."""
    from pathlib import Path
    from gla.data.r2lists import run_r2lists
    run_r2lists(_cfg(), stage, Path(exclusions) if exclusions else None, force)


@app.command("mine")
def mine(fold: List[int] = Opt(..., "--fold"), force: bool = False):
    """VM (WP3.2): hard-negative mining with round-1 A1_f{f}_s0 -> artifacts/r2/mine/fold{f}/ (+ hn_top50 sheet)."""
    from gla.det.mine import run_mine
    cfg = _cfg()
    for f in fold:
        print(json.dumps(run_mine(cfg, f, force)))


@app.command("pretrain")
def pretrain(fold: List[int] = Opt(..., "--fold"), epochs: int = 6, force: bool = False):
    """VM (WP3.3): GRAZ8 pretraining per fold + fracture-AP50 sanity."""
    from gla.det.pretrain import run_pretrain
    cfg = _cfg()
    for f in fold:
        print(json.dumps(run_pretrain(cfg, f, epochs, force)))


@app.command("pretrain-decide")
def pretrain_decide():
    """VM: rule 4.6-1 -> artifacts/pretrain/decision.json (COCO for S in all folds if any sanity fails)."""
    from gla.det.pretrain import decide_pretrain
    print(json.dumps(decide_pretrain(_cfg()), indent=1))


@app.command("sites-verify")
def sites_verify(fold: List[int] = Opt([0, 1, 2], "--fold")):
    """VM: regenerated artifacts/sites vs synced index boxes -> artifacts/sites/fold{f}/verify.json."""
    from gla.gen.r2extras import sites_verify as sv
    cfg = _cfg()
    for f in fold:
        print(json.dumps(sv(cfg, f)))


@app.command("cpnull")
def cpnull(fold: List[int] = Opt([0, 1, 2], "--fold"), force: bool = False):
    """VM (WP6.4): CP-null fingerprint control -> artifacts/synth/fold{f}/cpnull/."""
    from gla.gen.r2extras import run_cpnull
    cfg = _cfg()
    for f in fold:
        print(json.dumps(run_cpnull(cfg, f, force)))


@app.command("memo-recheck")
def memo_recheck():
    """VM (WP6.4, issue M4): lesion-only masked SSCD of accepted A3 lesions vs training real lesions."""
    from gla.gen.r2extras import run_memo_recheck
    print(json.dumps(run_memo_recheck(_cfg()), indent=1))


@app.command("audit-kit")
def audit_kit():
    """VM (WP4): blinded audit kit -> artifacts/r2/audit/{audit.html, crops/, audit_key.csv (hidden)}."""
    from gla.report.audit import build_kit
    print(build_kit(_cfg()))


@app.command("audit-score")
def audit_score(kit: str = Opt("mirror/artifacts/r2/audit", "--kit")):
    """Laptop (WP4): ratings + hidden key -> results/r2/audit.csv (+ reports/r2/figs/audit.png)."""
    from gla.report.audit import score
    from gla.utils.config import repo_path
    (repo_path("reports", "r2", "figs")).mkdir(parents=True, exist_ok=True)
    print(score(repo_path(kit), repo_path("results", "r2", "audit.csv"), repo_path("reports", "r2", "figs", "audit.png")))


@app.command("inner-eval")
def inner_eval():
    """VM (WP6.6): inner-val FROC-4 at checkpoints 10..60 of the fold-0/1 inner S5 runs."""
    from gla.det.inner import run_inner_eval
    run_inner_eval(_cfg())


@app.command("inner-decide")
def inner_decide():
    """VM (WP6.6): rule 4.6-3 -> artifacts/r2/inner/decision.json (E = 40 or 60)."""
    from gla.det.inner import run_inner_decide
    run_inner_decide(_cfg())


@app.command("harm-pilot")
def harm_pilot(fold: int = 0, force: bool = False):
    """VM (WP6.8): 20 fold-0 training sites × strengths {0.2, 0.35, 0.5} -> artifacts/r2/harm_pilot/ grid."""
    from gla.gen.r2extras import run_harm_pilot
    print(run_harm_pilot(_cfg(), fold, force=force))


@app.command("harm")
def harm(fold: List[int] = Opt([0, 1, 2], "--fold"), force: bool = False):
    """VM (WP7, before pri 6): harmonised CP at the first 4n sites (strength by rule 4.6-4)."""
    from gla.gen.r2extras import run_harm
    cfg = _cfg()
    for f in fold:
        print(json.dumps(run_harm(cfg, f, force)))


@app.command("proc")
def proc(fold: List[int] = Opt([0, 1, 2], "--fold")):
    """Pri 7 (optional): procedural lesions. Not implemented before prereg-v2a; exits 4 so the queue skips S5PR."""
    print("S5PR / procedural lesions are not implemented (pri 7, optional; PREREG_v2 §Scope). Skipping.")
    raise typer.Exit(4)


@app.command("r1fpsheet")
def r1fpsheet(csv: str = Opt("configs/r2/top_fp_lesion_patients.csv", "--csv")):
    """VM (WP1.9, human task H3): contact sheet of the top round-1 FPs on unannotated views of lesion patients,
    next to that patient's annotated lesions -> results/r2/r1_fp_lesion_patient_sheet.png."""
    from gla.report.r2sheets import fp_lesion_patient_sheet
    from gla.utils.config import repo_path
    print(fp_lesion_patient_sheet(_cfg(), repo_path(csv)))


@app.command("r2project")
def r2project(balance: float = Opt(70.0, "--balance"), reserve: float = Opt(6.0, "--reserve"),
              out: Optional[str] = Opt(None, "--out")):
    """Laptop: cost-model projection of configs/queue_r2.yaml (dry-run arm sizes, placeholder hard negatives)."""
    from gla.det.projection import projection_text
    from gla.utils.config import repo_path
    txt, ok = projection_text(_cfg(), balance, reserve)
    if out:
        repo_path(out).write_text(txt)
    print(txt)
    if not ok:
        raise typer.Exit(5)


@app.command("lock2")
def lock2(queue: str = Opt("configs/queue_r2.yaml", "--queue"), force: bool = Opt(False, "--force")):
    """WP8 (laptop, mirror paths): results/r2/ANALYSIS_LOCK_v2.json when the queue finished (or --force at deadline)."""
    from gla.eval.lock import try_lock_v2
    r = try_lock_v2(_cfg(), queue, force=force)
    print("NOT LOCKED (QUEUE_R2_DONE not synced; use --force at the deadline)" if r is None else json.dumps(
        {k: v for k, v in r.items() if k not in ("runs", "round1_reverified")}, indent=1))


@app.command("analyze2")
def analyze2(b: Optional[int] = Opt(None, "--B"), perms: Optional[int] = None, perms2: Optional[int] = None, seed: int = 0):
    """WP8 (laptop): round-2 analysis on locked predictions (refuses without results/r2/ANALYSIS_LOCK_v2.json)."""
    from gla.eval.analysis_r2 import run_analyze2
    r = run_analyze2(_cfg(), B=b, n_perm=perms, n_perm_secondary=perms2, seed=seed)
    print(r["main"].to_string()); print(r["contrasts"].to_string())


@app.command("report2")
def report2(results: str = Opt("results/r2", "--results")):
    """WP8 (laptop): round-2 figures -> reports/r2/figs/ (FROC, forest with both intervals, seeds, fingerprint)."""
    from gla.report.figures_r2 import make_r2_figures
    from gla.utils.config import repo_path
    print("\n".join(map(str, make_r2_figures(repo_path(results), repo_path("reports", "r2", "figs")))))


if __name__ == "__main__":
    app()
