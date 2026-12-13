"""WP8 `gla report2`: round-2 figures from results/r2/*_v2.csv (legend outside the plot area)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def make_r2_figures(res: Path, out: Path) -> list[Path]:
    plt = _plt(); res = Path(res); out = Path(out); out.mkdir(parents=True, exist_ok=True)
    paths = []
    if (res / "curves_v2.csv").exists():
        c = pd.read_csv(res / "curves_v2.csv")
        fig, ax = plt.subplots(figsize=(7, 4))
        for a, g in c.groupby("arm"):
            ax.plot(g.fp_per_img, g.sens, marker="o", ms=3, label=a)
        ax.set_xscale("log"); ax.set_xlabel("false positives per image"); ax.set_ylabel("lesion sensitivity (seed mean)")
        ax.grid(alpha=0.3); ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
        p = out / "froc_r2.png"; fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig); paths.append(p)
    if (res / "contrasts_v2.csv").exists():
        c = pd.read_csv(res / "contrasts_v2.csv")
        c = c[~c.get("missing", False).astype(bool)] if "missing" in c else c
        fig, ax = plt.subplots(figsize=(7, 0.45 * len(c) + 1.2))
        y = range(len(c))
        ax.errorbar(c["diff"], y, xerr=[c["diff"] - c.lo, c.hi - c["diff"]], fmt="o", capsize=3, label="BCa (models fixed)")
        if "lo_seedinfl" in c:
            ax.errorbar(c["diff"], [v + 0.25 for v in y], xerr=[c["diff"] - c.lo_seedinfl, c.hi_seedinfl - c["diff"]],
                        fmt="s", ms=3, capsize=3, color="gray", label="seed-inflated")
        ax.axvline(0, color="k", lw=0.8); ax.set_yticks(list(y)); ax.set_yticklabels(c.contrast)
        ax.set_xlabel("Δ FROC-4"); ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5)); ax.grid(alpha=0.3)
        p = out / "forest_r2.png"; fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig); paths.append(p)
    if (res / "seeds_v2.csv").exists():
        s = pd.read_csv(res / "seeds_v2.csv")
        fig, ax = plt.subplots(figsize=(7, 3.5))
        arms = sorted(s.arm.unique())
        for i, a in enumerate(arms):
            g = s[s.arm == a]; ax.scatter([i] * len(g), g.froc4, s=25); ax.hlines(g.froc4.mean(), i - 0.25, i + 0.25)
        ax.set_xticks(range(len(arms))); ax.set_xticklabels(arms); ax.set_ylabel("FROC-4 per seed"); ax.grid(alpha=0.3)
        p = out / "seeds_r2.png"; fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig); paths.append(p)
    if (res / "fingerprint_v2.csv").exists():
        f = pd.read_csv(res / "fingerprint_v2.csv")
        ctrls = sorted(f.control.unique())
        fig, axs = plt.subplots(1, len(ctrls), figsize=(4 * len(ctrls), 3.5), sharey=True, squeeze=False)
        for ax, ctl in zip(axs[0], ctrls):
            g = f[f.control == ctl].groupby(["arm", "target"]).rate.mean().reset_index()
            for a, h in g.groupby("arm"):
                ax.plot(h.target, h.rate, marker="o", label=a)
            ax.set_title(ctl); ax.set_xlabel("operating point (FP/img)"); ax.grid(alpha=0.3)
        axs[0][0].set_ylabel("firing rate"); axs[0][-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
        p = out / "fingerprint_r2.png"; fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig); paths.append(p)
    return paths
