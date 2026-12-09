"""Gate reports (reports/gates/G*.md) rendered from the machine decisions written on the VM."""
from __future__ import annotations

import json
from pathlib import Path


def _f(v, nd=3):
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def write_g2(g2_json: Path, out_md: Path, grids_rel: str = "../figs/pilot") -> str:
    d = json.loads(Path(g2_json).read_text())
    cols = None
    lines = [f"# G2 — generator gate (automatic, plan §7) — {d.get('time', '')}", "",
             "Pilot: fold 0, 20 training-fold sites × 3 candidates per config; LoRA steps {400, 800} × guidance {4, 7}.",
             f"Memorisation threshold τ = min(τ_A, τ_B) = {_f(d['tau'])} (τ_A = {_f(d['tau_A'])}, τ_B = {_f(d['tau_B'])}); "
             f"CP seam P95 = {_f(d['cp_seam_p95'])}.", "",
             "Rule: eligible ⇔ memorisation reject ≤ 0.30 ∧ site pass ≥ 0.30 ∧ contrast median within the real IQR ∧ "
             "seam ≤ CP P95 ∧ quick C2ST AUC ≤ 0.95; choose max pass × diversity (ties: fewer steps, lower guidance).", ""]
    rows = d["configs"]
    if rows:
        keys = [k for k in next(iter(rows.values())).keys() if k not in ("lora",)]
        cols = ["config"] + keys
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("|" + "---|" * len(cols))
        for name, m in rows.items():
            lines.append("| " + " | ".join([name] + [_f(m.get(k)) if not isinstance(m.get(k), list) else ", ".join(m[k]) or "—"
                                                    for k in keys]) + " |")
    lines += ["", f"Retry: {d.get('retry') or 'none'}" + (f" (failure counts {d.get('retry_counts')})" if d.get("retry") else ""),
              "", f"**Decision: {d['outcome']}**" + (f" — config `{d['chosen']}` (LoRA {d['steps']} steps, guidance "
                                                    f"{d['guidance']:g}) for all folds." if d["outcome"] == "diffusion"
                                                    else " — plan §10 fallback arms."), "",
              "Grids of accepted candidates: " + ", ".join(f"`{grids_rel}/grid_{n}.png`" for n in rows), ""]
    txt = "\n".join(lines)
    Path(out_md).write_text(txt)
    return txt


G3_RULE = ("Rule (plan §7 G3): per fold, if accepted < 4n → generate 150 extra sites (once); if still < 4n → "
           "k = accepted count for both A2 and A3 in that fold (matched). If memorisation reject > 0.5 → retrain the "
           "fold's LoRA at 300 steps once, then proceed.")


def write_g3(synth_dir: Path, out_md: Path, folds=(0, 1, 2), time: str = "",
             funnel_fig_rel: str = "../figs/funnel.png") -> dict:
    """Render reports/gates/G3.md from artifacts/synth/fold{f}/diff/funnel.json (written by `gla pool` on the VM).

    Returns {"complete": bool, "missing": [folds], "pass": bool}. Writes the gate file even when incomplete
    (status 'pending' for missing folds) so the absent human can see progress.
    """
    synth_dir = Path(synth_dir)
    fun, missing = {}, []
    for f in folds:
        p = synth_dir / f"fold{f}" / "diff" / "funnel.json"
        if p.exists():
            fun[f] = json.loads(p.read_text())
        else:
            missing.append(f)
    cols = ["fold", "n_real", "need (4n)", "sites", "candidates", "gates passed", "memo reject (all cands)", "memo rate",
            "τ_memo", "accepted cands", "accepted sites", "k used", "status"]
    lines = [f"# G3 — pool gate (automatic, plan §7){' — ' + time if time else ''}", "", G3_RULE, "",
             "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    ok = True
    for f in folds:
        if f not in fun:
            lines.append("| " + " | ".join([str(f)] + ["—"] * (len(cols) - 2) + ["pending"]) + " |")
            continue
        d = fun[f]
        matched = d["k_used"] < d["need"]
        status = "pass" if not matched else "pass (k matched to accepted)"
        if d.get("memo_reject_rate", 0) > 0.5:
            status += "; memorisation > 0.5 after retrain"
        ok &= d["k_used"] > 0
        lines.append("| " + " | ".join(str(x) for x in [
            f, d["n_real"], d["need"], d["n_sites"], d["n_cands"], d["gates_passed"], d["memo_reject"],
            _f(float(d["memo_reject_rate"])), _f(float(d["tau"])), d["accepted_cands"], d["accepted_sites"],
            d["k_used"], status]) + " |")
    ev = [f"- fold {f}: {e}" for f, d in fun.items() for e in d.get("events", [])]
    lines += ["", "Per-gate survivors (fold: change / bone / box / contrast): " + "; ".join(
        f"{f}: {d.get('p_change')}/{d.get('p_bone')}/{d.get('p_box')}/{d.get('p_contrast')}" for f, d in fun.items()), ""]
    lines += (["Events:"] + ev) if ev else ["Events: none (no extra sites, no retrain)."]
    lines += ["", f"Funnel figure: `{funnel_fig_rel}`.", ""]
    if missing:
        lines.append(f"**Decision: pending** — folds {missing} not finished yet.")
    else:
        lines.append("**Decision: proceed to F4** — A2/A3 use k = " + ", ".join(
            f"{fun[f]['k_used']} (fold {f})" for f in folds) + "; generator settings unchanged (G2).")
    txt = "\n".join(lines) + "\n"
    out_md = Path(out_md); out_md.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_md.with_suffix(".tmp"); tmp.write_text(txt); tmp.replace(out_md)
    return {"complete": not missing, "missing": missing, "pass": ok and not missing}
