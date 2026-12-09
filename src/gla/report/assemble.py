"""F7 assembler: reports/final_report_draft.md + reports/results_tables.md + figures -> reports/final_report.md
(+ .docx via docx_export). Narrative sections (Abstract, Discussion, Conclusions) are written in the draft; this
module only replaces the '## 9. Results' body with the generated tables/figures and appends the supplement.
Results tables exist only after F6 ran post-lock, so before the lock the Results section says 'pending'.
"""
from __future__ import annotations

import re
from pathlib import Path

FIG_AFTER = {  # results_tables.md section heading prefix -> figure (relative to reports/)
    "Generation funnel": ("figs/funnel.png", "Figure 3. Generation funnel per fold (label-integrity gates, "
                                             "memorisation filter, accepted sites)."),
    "Primary endpoint": ("figs/froc_curves.png", "Figure 1. Pooled out-of-fold FROC curves per arm; shaded band = "
                                                 "primary FROC-4 operating range."),
    "Pre-registered contrasts": ("figs/forest_contrasts.png", "Figure 2. Paired differences in FROC-4 with 95% BCa "
                                                              "cluster-bootstrap CIs."),
    "Fingerprint test": ("figs/fingerprint.png", "Figure 4. Firing rate on empty inpaints vs the same clean regions "
                                                 "(fingerprint test)."),
}
SUPP = [("figs/supp_real_lesions.png", "Figure S1. All annotated bone lesions (real)."),
        ("figs/supp_synthetic_lesions.png", "Figure S2. 45 random accepted synthetic lesions (A3)."),
        ("figs/supp_most_similar_pairs.png", "Figure S3. Most similar accepted synthetic lesions by SSCD, each beside "
                                             "its nearest real training lesion."),
        ("figs/supp_cp_vs_diffusion.png", "Figure S4. Same placement site: copy-paste (A2) vs diffusion (A3)."),
        ("figs/pilot/grid_s800_g7.png", "Figure S5. Pilot grid for the chosen generator configuration (G2).")]


def results_body(tables_md: str, reports_dir: Path) -> str:
    """Demote results_tables.md '## X' sections to '### X' and put each section's figure after its table."""
    blocks = re.split(r"^## ", tables_md, flags=re.M)[1:]
    out = []
    for b in blocks:
        head, _, body = b.partition("\n")
        out.append(f"### {head.strip()}\n{body.rstrip()}\n")
        for key, (fig, cap) in FIG_AFTER.items():
            if head.startswith(key) and (reports_dir / fig).exists():
                out.append(f"![{cap}]({fig})\n")
    return "\n".join(out)


def supplement(reports_dir: Path, gates_dir: Path) -> str:
    parts = ["## Supplement\n"]
    for fig, cap in SUPP:
        if (reports_dir / fig).exists():
            parts.append(f"![{cap}]({fig})\n")
    gates = sorted(Path(gates_dir).glob("G*.md"))
    if gates:
        parts.append("Automatic gate decisions: " + ", ".join(f"`reports/gates/{g.name}`" for g in gates)
                     + "; assumptions `docs/ASSUMPTIONS.md`; deviations `docs/DEVIATIONS.md`.\n")
    return "\n".join(parts)


def assemble(reports_dir: Path, locked: bool) -> Path:
    reports_dir = Path(reports_dir)
    draft = (reports_dir / "final_report_draft.md").read_text()
    tables = reports_dir / "results_tables.md"
    if locked and tables.exists():
        body = results_body(tables.read_text(), reports_dir)
    else:
        body = "*Pending: results are filled after `results/ANALYSIS_LOCK` (gate G5).*\n"
        if tables.exists():  # generation funnel is not a test metric; show it pre-lock
            body = results_body("\n".join(b for b in re.split(r"(?=^## )", tables.read_text(), flags=re.M)
                                          if b.startswith("## Generation funnel")), reports_dir) + "\n" + body
    m = re.search(r"^## 9\. Results\s*\n(.*?)(?=^## )", draft, flags=re.S | re.M)
    if not m:
        raise ValueError("draft has no '## 9. Results' section")
    text = draft[:m.start(1)] + body + "\n" + draft[m.end(1):]
    text = text.replace("DRAFT: methods were written before the analysis lock; results sections are filled from "
                        "`reports/results_tables.md` (`gla report`) after `results/ANALYSIS_LOCK`.",
                        "Methods were written before the analysis lock; results were generated after "
                        "`results/ANALYSIS_LOCK`." if locked else "DRAFT (pre-lock).")
    text = text.rstrip() + "\n\n" + supplement(reports_dir, reports_dir / "gates")
    out = reports_dir / "final_report.md"
    tmp = out.with_suffix(".tmp"); tmp.write_text(text); tmp.replace(out)
    return out
