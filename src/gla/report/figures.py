"""F6/F7 figures (static PNG, light surface, matplotlib).

Colour follows the entity (arm), never its rank: fixed categorical slots from the validated reference palette
(dataviz skill, light mode). Four arms use slots 1-4, documented to pass the adjacent-pair CVD/normal-vision checks
for line charts; every series also carries a marker shape and a direct end label, so identity is never colour-only
(slots 3/4 are < 3:1 on white -> relief rule: visible labels + tables in the report).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
ARM_ORDER = ["A0", "A1", "A2", "A3", "A7"]
ARM_COLOR = {a: SLOTS[i] for i, a in enumerate(ARM_ORDER)}
ARM_MARKER = {"A0": "o", "A1": "s", "A2": "^", "A3": "D", "A7": "v"}
ARM_LABEL = {"A0": "A0 real-only", "A1": "A1 oversample ×5", "A2": "A2 copy-paste", "A3": "A3 diffusion 4×",
             "A7": "A7 diffusion 4× + empty-inpaint neg."}
TEXT = "#191919"; TEXT2 = "#666666"; GRID = "#e6e6e6"; NEUTRAL = "#9a9a9a"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(NEUTRAL)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.xaxis.label.set_color(TEXT); ax.yaxis.label.set_color(TEXT)


def _save(fig, out: Path):
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    tmp.replace(out)
    return out


def _arms(df: pd.DataFrame) -> list[str]:
    present = list(dict.fromkeys(df.arm))
    return [a for a in ARM_ORDER if a in present] + [a for a in present if a not in ARM_ORDER]


def froc_curves(curves: pd.DataFrame, out: Path, primary=(0.01, 0.02, 0.05, 0.1)) -> Path:
    """Pooled out-of-fold FROC curves; shaded band marks the FROC-4 operating range."""
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    _style(ax)
    ax.axvspan(min(primary), max(primary), color="#f3f3f3", zorder=0, lw=0)
    ends = []
    for a in _arms(curves):
        d = curves[curves.arm == a].sort_values("fp_per_img")
        c = ARM_COLOR.get(a, NEUTRAL)
        ax.plot(d.fp_per_img, d.sens, color=c, lw=2, marker=ARM_MARKER.get(a, "o"), ms=6,
                mec="white", mew=1.2, label=ARM_LABEL.get(a, a))
        ends.append((float(d.sens.iloc[-1]), a, float(d.fp_per_img.iloc[-1])))
    # direct end labels only when the ends sit well apart (else legend + marker shapes carry identity)
    ends.sort()
    min_gap = 0.035
    if len(ends) > 1 and min(b[0] - a[0] for a, b in zip(ends, ends[1:])) >= min_gap:
        for y, a, x in ends:
            ax.annotate(a, (x, y), xytext=(x * 1.12, y), fontsize=9, color=TEXT, va="center")
    ax.set_xscale("log")
    xt = sorted(curves.fp_per_img.unique())
    ax.set_xticks(xt); ax.set_xticklabels([f"{t:g}" for t in xt])
    ax.set_xlim(min(xt) / 1.2, max(xt) * 1.6)
    ax.set_ylim(0, 1)
    ax.set_xlabel("False positives per image (log scale)"); ax.set_ylabel("Lesion sensitivity (pooled out-of-fold)")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right", labelcolor=TEXT)
    ax.text(np.sqrt(min(primary) * max(primary)), 0.975, "FROC-4 range", ha="center", va="top", fontsize=8,
            color=TEXT2)
    return _save(fig, out)


def forest(contrasts: pd.DataFrame, out: Path, xlabel="Δ FROC-4 (first arm − second arm)") -> Path:
    """Paired contrasts: point + BCa 95% CI, Holm-adjusted p printed at right."""
    c = contrasts.reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.4, 0.55 * len(c) + 1.2))
    _style(ax); ax.grid(axis="y", visible=False)
    ax.axvline(0, color=NEUTRAL, lw=1)
    y = np.arange(len(c))[::-1]
    for yi, r in zip(y, c.itertuples()):
        first = r.contrast.split("-")[0]
        col = ARM_COLOR.get(first, SLOTS[0])
        ax.plot([r.lo, r.hi], [yi, yi], color=col, lw=2, solid_capstyle="round")
        ax.plot(r.diff, yi, marker=ARM_MARKER.get(first, "o"), ms=8, color=col, mec="white", mew=1.2)
        p = getattr(r, "p_holm", np.nan)
        lab = f"{r.diff:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]" + ("" if pd.isna(p) else f"  p_Holm={p:.3f}")
        ax.annotate(lab, (1.02, yi), xycoords=("axes fraction", "data"), fontsize=8.5, color=TEXT, va="center")
    ax.set_yticks(y); ax.set_yticklabels([s.replace("-", " vs ") for s in c.contrast], color=TEXT, fontsize=9)
    lim = np.nanmax(np.abs(np.r_[c.lo.to_numpy(float), c.hi.to_numpy(float), 0.05])) * 1.15
    ax.set_xlim(-lim, lim); ax.set_ylim(-0.7, len(c) - 0.3)
    ax.set_xlabel(xlabel)
    return _save(fig, out)


FUNNEL_STAGES = [("n_cands", "candidates"), ("p_change", "visible change"), ("p_contrast", "contrast"),
                 ("p_box", "inside box"), ("p_bone", "on bone"), ("gates_passed", "all label gates"),
                 ("accepted_cands", "accepted (gates + not memorised)")]


def funnel(funnels: list[dict], out: Path) -> Path:
    """Gate pass counts per fold (gates are independent, not sequential) (grouped horizontal bars; three fold slots validate all-pairs)."""
    st = [s for s in FUNNEL_STAGES if all(s[0] in f for f in funnels)]
    fig, ax = plt.subplots(figsize=(6.4, 0.5 * len(st) + 1.4))
    _style(ax); ax.grid(axis="y", visible=False)
    h = 0.8 / max(len(funnels), 1)
    y = np.arange(len(st))[::-1]
    for k, f in enumerate(funnels):
        v = np.array([f[s[0]] for s in st], float)
        yy = y + (len(funnels) - 1) / 2 * h - k * h
        ax.barh(yy, v, height=h - 0.03, color=SLOTS[k], label=f"fold {f['fold']}", edgecolor="white", lw=1)
        ax.annotate(f"{int(v[-1])}", (v[-1], yy[-1]), xytext=(3, 0), textcoords="offset points", fontsize=8,
                    color=TEXT, va="center")
    ax.set_yticks(y); ax.set_yticklabels([s[1] for s in st], color=TEXT, fontsize=9)
    ax.set_xlabel("Candidates passing (each gate counted independently; 3 candidates per site)")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right", labelcolor=TEXT)
    return _save(fig, out)


def fingerprint_plot(fp: pd.DataFrame, out: Path) -> Path:
    """Fingerprint index (firing on empty inpaint − firing on the same clean region) per arm, percentile 95% CI."""
    arms = _arms(fp)
    fig, ax = plt.subplots(figsize=(6.0, 0.55 * len(arms) + 1.2))
    _style(ax); ax.grid(axis="y", visible=False)
    ax.axvline(0, color=NEUTRAL, lw=1)
    y = np.arange(len(arms))[::-1]
    for yi, a in zip(y, arms):
        r = fp[fp.arm == a].iloc[0]; col = ARM_COLOR.get(a, NEUTRAL)
        ax.plot([r.fi_lo, r.fi_hi], [yi, yi], color=col, lw=2, solid_capstyle="round")
        ax.plot(r.fi, yi, marker=ARM_MARKER.get(a, "o"), ms=8, color=col, mec="white", mew=1.2)
        ax.annotate(f"{r.fi:+.3f}  (McNemar p={r.p_mcnemar:.3g})", (1.02, yi),
                    xycoords=("axes fraction", "data"), fontsize=8.5, color=TEXT, va="center")
    ax.set_yticks(y); ax.set_yticklabels([ARM_LABEL.get(a, a) for a in arms], color=TEXT, fontsize=9)
    ax.set_ylim(-0.7, len(arms) - 0.3)
    ax.set_xlabel("Fingerprint index (firing rate empty-inpaint − clean region)")
    return _save(fig, out)


def make_all(results_dir: Path, figs_dir: Path, synth_dir: Path | None = None) -> list[Path]:
    """Render every figure whose inputs exist; returns written paths."""
    results_dir, figs_dir = Path(results_dir), Path(figs_dir)
    out = []
    if (results_dir / "froc_curves.csv").exists():
        out.append(froc_curves(pd.read_csv(results_dir / "froc_curves.csv"), figs_dir / "froc_curves.png"))
    if (results_dir / "contrasts.csv").exists():
        c = pd.read_csv(results_dir / "contrasts.csv")
        if len(c):
            out.append(forest(c, figs_dir / "forest_contrasts.png"))
    if (results_dir / "fingerprint.csv").exists():
        try:
            fp = pd.read_csv(results_dir / "fingerprint.csv")
        except pd.errors.EmptyDataError:
            fp = pd.DataFrame()
        if "subset" in fp.columns:
            fp = fp[fp.subset == "all"]
        if len(fp):
            out.append(fingerprint_plot(fp, figs_dir / "fingerprint.png"))
    if synth_dir is not None:
        fun = [json.loads(p.read_text()) for p in sorted(Path(synth_dir).glob("fold*/diff/funnel.json"))]
        if fun:
            out.append(funnel(fun, figs_dir / "funnel.png"))
    return out
