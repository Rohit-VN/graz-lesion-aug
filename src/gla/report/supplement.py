"""F7 supplement grids: all real lesion crops, random accepted synthetic lesions, most-similar (synthetic, real NN)
pairs by SSCD, and copy-paste vs diffusion at the same placement sites.

Real crops need the native 8-bit cache (VM only): `gla supcrops` exports them once to artifacts/supp/real/<id>.png
(+ index.json); everything else reads the synced mirror (composites in artifacts/synth/fold*/{diff,cp}).
Purely descriptive; no metric, threshold or choice is derived from these images.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from gla.filters.memo import lesion_crop

TILE = 128


def _tile(c: np.ndarray, size: int = TILE) -> np.ndarray:
    return cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA if min(c.shape) > size else cv2.INTER_CUBIC)


def export_real_crops(lesions: pd.DataFrame, native_dir: Path, out_dir: Path, force: bool = False) -> Path:
    """All annotated lesions (descriptive figure only) -> out_dir/<lesion_id>.png at native scale, margin 0.5."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    idx = out_dir / "index.json"
    if idx.exists() and not force:
        return idx
    rows = []
    for r in lesions.itertuples():
        im = cv2.imread(str(Path(native_dir) / f"{r.filestem}.png"), cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        c = lesion_crop(im, (r.x0, r.y0, r.x1, r.y1))
        cv2.imwrite(str(out_dir / f"{r.lesion_id}.png"), c)
        rows.append({"lesion_id": r.lesion_id, "patient_id": int(r.patient_id), "w": float(r.x1 - r.x0),
                     "h": float(r.y1 - r.y0)})
    tmp = idx.with_suffix(".tmp"); tmp.write_text(json.dumps(rows, indent=1)); tmp.replace(idx)
    return idx


def montage(tiles: list[np.ndarray], labels: list[str], ncols: int, out: Path, title: str | None = None) -> Path:
    """Grayscale tiles with a small caption strip under each; white background; atomic PNG write."""
    n = len(tiles)
    if n == 0:
        raise ValueError("no tiles")
    nrows = int(np.ceil(n / ncols)); cap = 16; pad = 4; top = 26 if title else 0
    H = top + nrows * (TILE + cap + pad) + pad; W = ncols * (TILE + pad) + pad
    canvas = np.full((H, W), 255, np.uint8)
    for i, (t, lab) in enumerate(zip(tiles, labels)):
        rr, cc = divmod(i, ncols)
        y = top + pad + rr * (TILE + cap + pad); x = pad + cc * (TILE + pad)
        canvas[y:y + TILE, x:x + TILE] = _tile(t)
        cv2.putText(canvas, lab[:18], (x + 2, y + TILE + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, 40, 1, cv2.LINE_AA)
    if title:
        cv2.putText(canvas, title, (pad + 2, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 20, 1, cv2.LINE_AA)
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.png"); cv2.imwrite(str(tmp), canvas); tmp.replace(out)
    return out


def _composite_crop(path: Path, box) -> np.ndarray | None:
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return None if im is None else lesion_crop(im, box)


def accepted_synthetic(synth_root: Path) -> pd.DataFrame:
    """Accepted A3 lesions (one per site) with their SSCD NN similarity, from diff/index.parquet + cands.parquet."""
    out = []
    for d in sorted(Path(synth_root).glob("fold*/diff")):
        if not (d / "index.parquet").exists():
            continue
        ix = pd.read_parquet(d / "index.parquet")
        ix["fold"] = int(d.parent.name.replace("fold", ""))
        if (d / "cands.parquet").exists():
            c = pd.read_parquet(d / "cands.parquet")[["site_id", "cand", "memo_sim", "memo_nn"]]
            ix = ix.merge(c, on=["site_id", "cand"], how="left")
        ix["path"] = [str(d / f"{s}.png") for s in ix.site_id]
        out.append(ix)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def synthetic_grid(acc: pd.DataFrame, out: Path, n: int = 45, seed: int = 0) -> Path | None:
    if acc.empty:
        return None
    folds = sorted(acc.fold.unique()); per = int(np.ceil(n / len(folds)))
    rng = np.random.default_rng(seed)
    pick = pd.concat([g.iloc[rng.permutation(len(g))[:per]] for _, g in acc.groupby("fold")]).head(n)
    tiles, labs = [], []
    for r in pick.itertuples():
        c = _composite_crop(Path(r.path), (r.x0, r.y0, r.x1, r.y1))
        if c is not None:
            tiles.append(c); labs.append(r.site_id)
    return montage(tiles, labs, 9, out, f"{len(tiles)} random accepted synthetic lesions (A3), {len(folds)} fold(s)")


def real_grid(real_dir: Path, out: Path) -> Path | None:
    idx = Path(real_dir) / "index.json"
    if not idx.exists():
        return None
    rows = json.loads(idx.read_text())
    tiles = [cv2.imread(str(Path(real_dir) / f"{r['lesion_id']}.png"), cv2.IMREAD_GRAYSCALE) for r in rows]
    labs = [f"{r['lesion_id']} p{r['patient_id']}" for r in rows]
    keep = [i for i, t in enumerate(tiles) if t is not None]
    return montage([tiles[i] for i in keep], [labs[i] for i in keep], 9, out,
                   f"All {len(keep)} annotated bone lesions (real)")


def pairs_grid(acc: pd.DataFrame, real_dir: Path, out: Path, k: int = 12) -> Path | None:
    """Top-k accepted synthetic lesions by SSCD similarity, each beside its nearest real training lesion."""
    if acc.empty or "memo_sim" not in acc or not (Path(real_dir) / "index.json").exists():
        return None
    top = acc.dropna(subset=["memo_sim"]).sort_values("memo_sim", ascending=False).head(k)
    tiles, labs = [], []
    for r in top.itertuples():
        s = _composite_crop(Path(r.path), (r.x0, r.y0, r.x1, r.y1))
        q = cv2.imread(str(Path(real_dir) / f"{r.memo_nn}.png"), cv2.IMREAD_GRAYSCALE)
        if s is None or q is None:
            continue
        tiles += [s, q]; labs += [f"{r.site_id} s={r.memo_sim:.2f}", f"NN {r.memo_nn}"]
    if not tiles:
        return None
    return montage(tiles, labs, 6, out, f"Most similar accepted synthetic (left) vs nearest real training lesion "
                                        f"(right), top {len(tiles) // 2} by SSCD")


def cp_vs_diff_grid(acc: pd.DataFrame, out: Path, n: int = 8, seed: int = 1) -> Path | None:
    """Same placement site: Poisson copy-paste (A2) vs diffusion inpaint (A3)."""
    if acc.empty:
        return None
    rng = np.random.default_rng(seed)
    pick = acc.iloc[rng.permutation(len(acc))]
    tiles, labs = [], []
    for r in pick.itertuples():
        cpd = Path(r.path).parent.parent / "cp"
        if not (cpd / "index.parquet").exists():
            continue
        cpi = pd.read_parquet(cpd / "index.parquet").set_index("site_id")
        if r.site_id not in cpi.index:
            continue
        b = cpi.loc[r.site_id]
        c = _composite_crop(cpd / f"{r.site_id}.png", (b.x0, b.y0, b.x1, b.y1))
        s = _composite_crop(Path(r.path), (r.x0, r.y0, r.x1, r.y1))
        if c is None or s is None:
            continue
        tiles += [c, s]; labs += [f"{r.site_id} CP", f"{r.site_id} diff"]
        if len(tiles) >= 2 * n:
            break
    if not tiles:
        return None
    return montage(tiles, labs, 8, out, "Same site: Poisson copy-paste (A2) | diffusion inpaint (A3)")


def make_supplement(synth_root: Path, real_dir: Path, figs_dir: Path) -> list[Path]:
    figs_dir = Path(figs_dir)
    acc = accepted_synthetic(synth_root) if Path(synth_root).exists() else pd.DataFrame()
    outs = [real_grid(real_dir, figs_dir / "supp_real_lesions.png"),
            synthetic_grid(acc, figs_dir / "supp_synthetic_lesions.png"),
            pairs_grid(acc, real_dir, figs_dir / "supp_most_similar_pairs.png"),
            cp_vs_diff_grid(acc, figs_dir / "supp_cp_vs_diffusion.png")]
    return [p for p in outs if p is not None]
