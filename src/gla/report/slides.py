"""F7 slides: reports/slides.pptx (python-pptx, 16:9, 12 slides) from figures in reports/figs and results/*.csv.

Missing inputs (before the lock) render as a grey 'pending' note, so the deck can be rebuilt at any time; the
final deck is built by `gla slides` after `gla analyze` + `gla report`. Result text is only read from files that F6
wrote after results/ANALYSIS_LOCK; the conclusion bullets come from the '## Conclusions' section of
reports/final_report.md when it exists.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Emu, Inches, Pt

from gla.report.tables import _fmt, contrast_table, funnel_table, main_table

W, H = Inches(13.333), Inches(7.5)
INK = RGBColor(0x19, 0x19, 0x19); INK2 = RGBColor(0x66, 0x66, 0x66); ACCENT = RGBColor(0x25, 0x7D, 0xE0)
FOOT = "Research data only · no clinical claims · automated, no-clinician plausibility evidence"


def _text(slide, x, y, w, h, lines, size=18, color=INK, bold_first=False):
    tb = slide.shapes.add_textbox(x, y, w, h); tf = tb.text_frame; tf.word_wrap = True
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        bullet = ln.startswith("- ")
        r = p.add_run(); r.text = ("• " + ln[2:]) if bullet else ln
        r.font.size = Pt(size); r.font.color.rgb = color; r.font.bold = bold_first and i == 0
        p.space_after = Pt(6)
    return tb


def _slide(prs, title, subtitle=None):
    s = prs.slides.add_slide(prs.slide_layouts[6])  # blank
    _text(s, Inches(0.5), Inches(0.3), Inches(12.3), Inches(0.8), [title], size=28, color=INK, bold_first=True)
    if subtitle:
        _text(s, Inches(0.5), Inches(0.95), Inches(12.3), Inches(0.5), [subtitle], size=14, color=INK2)
    _text(s, Inches(0.5), Inches(7.0), Inches(12.3), Inches(0.4), [FOOT], size=10, color=INK2)
    return s


def _picture(slide, path: Path, x, y, max_w, max_h):
    path = Path(path)
    if not path.exists():
        _text(slide, x, y, max_w, Inches(0.6), [f"[pending: {path.name}]"], size=14, color=INK2)
        return None
    import cv2
    im = cv2.imread(str(path)); h, w = im.shape[:2]
    scale = min(max_w / w, max_h / h)
    pw, ph = int(w * scale), int(h * scale)
    return slide.shapes.add_picture(str(path), x + (max_w - pw) // 2, y, Emu(pw), Emu(ph))


def _table(slide, df: pd.DataFrame, x, y, w, size=11):
    rows, cols = len(df) + 1, len(df.columns)
    t = slide.shapes.add_table(rows, cols, x, y, w, Inches(0.35) * rows).table
    for j, c in enumerate(df.columns):
        t.cell(0, j).text = str(c)
    for i, r in enumerate(df.itertuples(index=False), start=1):
        for j, v in enumerate(r):
            t.cell(i, j).text = _fmt(v, 3)
    for i in range(rows):
        for j in range(cols):
            for p in t.cell(i, j).text_frame.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(size)


def _read(p: Path) -> pd.DataFrame | None:
    try:
        return pd.read_csv(p) if Path(p).exists() else None
    except pd.errors.EmptyDataError:
        return None


def _section(md: Path, name: str) -> list[str]:
    if not Path(md).exists():
        return []
    m = re.search(rf"^## {re.escape(name)}\s*\n(.*?)(?=^## |\Z)", Path(md).read_text(), flags=re.S | re.M)
    if not m:
        return []
    body = re.sub(r"<!--.*?-->", "", m.group(1), flags=re.S)
    return [ln.strip() for ln in body.splitlines() if ln.strip().startswith("- ")][:6]


def build(repo: Path, out: Path, mirror: Path) -> Path:
    repo, mirror = Path(repo), Path(mirror)
    figs, res = repo / "reports" / "figs", repo / "results"
    locked = (res / "ANALYSIS_LOCK").exists()
    prs = Presentation(); prs.slide_width, prs.slide_height = W, H
    L, T, CW, CH = Inches(0.5), Inches(1.5), Inches(12.3), Inches(5.3)

    s = _slide(prs, "Few-shot diffusion inpainting vs oversampling and copy-paste for a rare finding",
               "Bone lesions in paediatric wrist radiographs (GRAZPEDWRI-DX) · leakage-free, pre-registered")
    _text(s, L, Inches(2.5), CW, Inches(3), ["Rohit Nair · BITS Pilani Dubai", "Generative AI course project",
                                            "Automated 36-hour study; pre-registration tag prereg-v1"], size=20)

    s = _slide(prs, "Question and gap")
    _text(s, L, T, CW, CH, [
        "- 45 bone-lesion annotations in 20,327 images: too few for a detector to learn from.",
        "- Published per-class results on rare GRAZ classes use image-level splits (patient leakage).",
        "- No prior work generates rare GRAZ findings or compares generation with oversampling / copy-paste.",
        "- Question: does a few-shot generator (≈ 30 real crops per fold) add information beyond reusing the same "
        "real lesions?",
        "- Pre-registered: a null result versus copy-paste is publishable."])

    s = _slide(prs, "Data and leakage-free design")
    _text(s, L, T, CW, CH, [
        "- GRAZPEDWRI-DX: 6,091 patients; bonelesion = 45 boxes, 42 images, 24 patients.",
        "- Patient-grouped, lesion-stratified 3-fold CV; test folds 13 / 13 / 19 lesions.",
        "- For fold f nothing from test patients touches generator, thresholds, banks, lists or hyperparameters "
        "(assert_no_leak in every builder + unit tests).",
        "- Blind test predictions; metrics only after results/ANALYSIS_LOCK (prediction hashes recorded).",
        "- YOLO11s, imgsz 1024, 40 epochs, identical settings across arms."])

    s = _slide(prs, "Arms", "A2 and A3 use the same placement sites and the same k per fold")
    _table(s, pd.DataFrame({"Arm": ["A0", "A1", "A2", "A3 (primary)"],
                            "Training lesion presentations": ["real only (n)", "each real positive ×5 (5n)",
                                                              "real + Poisson copy-paste at 4n sites",
                                                              "real + LoRA SD-1.5 inpainting at the same 4n sites"]}),
           L, T, Inches(10), size=16)

    s = _slide(prs, "Generator and label-integrity gates",
               "SD 1.5 inpainting + rank-8 LoRA per fold (training lesions only); 800 steps, guidance 7 (gate G2)")
    _text(s, L, T, Inches(4.6), CH, [
        "- 300 sites × 3 candidates per fold", "- Gates: visible change, lesion-like contrast, change in box, on bone",
        "- Memorisation: SSCD vs every training lesion; reject ≥ τ (never relaxed)",
        "- One random accepted candidate per site"], size=16)
    _picture(s, figs / "supp_cp_vs_diffusion.png", Inches(5.2), T, Inches(7.6), CH)

    s = _slide(prs, "Generation funnel (gate G3)")
    fun = [json.loads(p.read_text()) for p in sorted((mirror / "artifacts" / "synth").glob("fold*/diff/funnel.json"))]
    _picture(s, figs / "funnel.png", L, T, Inches(6.4), CH)
    if fun:
        _table(s, funnel_table(fun), Inches(7.1), T, Inches(5.7), size=10)

    s = _slide(prs, "Synthetic lesions (random accepted sample)")
    _picture(s, figs / "supp_synthetic_lesions.png", L, T, CW, CH)

    main = _read(res / "main_table.csv") if locked else None
    s = _slide(prs, "Primary endpoint: pooled out-of-fold FROC-4", "mean sensitivity at 0.01/0.02/0.05/0.1 FP per image")
    _picture(s, figs / "froc_curves.png", L, T, Inches(6.2), CH)
    if main is not None:
        _table(s, main_table(main)[["arm", "FROC-4", "95% CI (BCa)"]], Inches(7.0), T, Inches(5.8), size=12)

    con = _read(res / "contrasts.csv") if locked else None
    s = _slide(prs, "Pre-registered contrasts (Holm, family of three)", "H1 A3 > A1 · H2 A3 > A2 · H3 A3 > A0")
    _picture(s, figs / "forest_contrasts.png", L, T, Inches(6.2), CH)
    if con is not None:
        ct = contrast_table(con)
        _table(s, ct[[c for c in ct.columns if c in ("contrast", "Δ FROC-4", "95% CI (BCa)", "p (Holm)")]],
               Inches(7.0), T, Inches(5.8), size=12)

    s = _slide(prs, "Controls", "fingerprint test · memorisation · C2ST · embedding judge")
    _picture(s, figs / "fingerprint.png", L, T, Inches(6.2), CH)
    pairs = figs / "supp_most_similar_pairs.png"
    _picture(s, pairs if pairs.exists() else figs / "supp_real_lesions.png", Inches(7.0), T, Inches(5.8), CH)

    s = _slide(prs, "Limitations")
    _text(s, L, T, CW, CH, [
        "- 45 lesions / 24 patients: minimum detectable difference ≈ 15–20 pp.",
        "- Source label noise; no re-annotation.",
        "- No clinician or reader study; plausibility evidence is automated only.",
        "- 8-bit conversion, 1024 resizing; 40 epochs, one seed; single dataset.",
        "- SD 1.5 under OpenRAIL-M: research-only synthetic data."])

    s = _slide(prs, "Conclusions and future work")
    concl = _section(repo / "reports" / "final_report.md", "Conclusions")
    _text(s, L, T, CW, CH, (concl or ["[pending: conclusions written after the analysis lock]"]) + [
        "- Next: lesion-erasure counterfactuals and paired empty-inpaint negatives (A4–A9), multiple seeds, "
        "reader study, external data."])

    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.pptx"); prs.save(tmp); tmp.replace(out)
    return out
