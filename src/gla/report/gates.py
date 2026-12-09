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
