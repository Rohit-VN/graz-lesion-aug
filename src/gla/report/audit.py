"""WP4 blinded visual audit kit (crops on the VM: `gla audit-kit`; scoring on the laptop: `gla audit-score`).

Crops: 100 random accepted A3 (diffusion) sites pooled over folds, 100 A2 (CP) sites at *different* sites, all real
lesions (45 exist; the plan's 50 is capped), + up to 40 harmonised and 40 procedural crops if those pools exist.
Every crop comes from a 1024-scale image with the same rule (lesion_crop, margin 0.5) and is resized to 256 px with
INTER_CUBIC, so resolution cannot unblind. Shuffled with a hidden key (audit_key.csv; never read before scoring).
The single-file HTML page (keys 1–4 = plausible lesion / artefact / nothing visible / off bone) saves audit_ratings.csv.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from gla.data import store
from gla.filters.memo import lesion_crop
from gla.utils.config import P
from gla.utils.io import write_text
from gla.utils.seeds import rng as mkrng

LABELS = {"1": "plausible_lesion", "2": "artefact", "3": "nothing_visible", "4": "off_bone"}


def _crop256(img: np.ndarray, box) -> np.ndarray:
    return cv2.resize(lesion_crop(img, box, margin=0.5), (256, 256), interpolation=cv2.INTER_CUBIC)


def build_kit(cfg, out_dir: Path | None = None, n_diff: int = 100, n_cp: int = 100, n_real: int = 50,
              n_extra: int = 40) -> Path:
    out = Path(out_dir or P(cfg, "artifacts_dir", "r2", "audit"))
    (out / "crops").mkdir(parents=True, exist_ok=True)
    r = mkrng(cfg.global_seed, None, "audit")
    items = []   # (source, fold, ref, image path, box)
    pools = {}
    for f in range(3):
        b = P(cfg, "artifacts_dir", "synth", f"fold{f}")
        for k in ("diff", "cp", "harm", "proc"):
            p = b / k / "index.parquet"
            if p.exists():
                pools.setdefault(k, []).append(pd.read_parquet(p).assign(fold=f, src_dir=str(b / k)))
    pools = {k: pd.concat(v, ignore_index=True) for k, v in pools.items()}
    d = pools["diff"].iloc[r.permutation(len(pools["diff"]))[:n_diff]]
    items += [("diffusion", int(q.fold), q.site_id, Path(q.src_dir) / f"{q.site_id}.png", (q.x0, q.y0, q.x1, q.y1)) for q in d.itertuples()]
    cp = pools["cp"][~pools["cp"].site_id.isin(set(d.site_id))]
    cp = cp.iloc[r.permutation(len(cp))[:n_cp]]
    items += [("copy_paste", int(q.fold), q.site_id, Path(q.src_dir) / f"{q.site_id}.png", (q.x0, q.y0, q.x1, q.y1)) for q in cp.itertuples()]
    for k, name in (("harm", "harmonised_cp"), ("proc", "procedural")):
        if k in pools:
            e = pools[k].iloc[r.permutation(len(pools[k]))[:n_extra]]
            items += [(name, int(q.fold), q.site_id, Path(q.src_dir) / f"{q.site_id}.png", (q.x0, q.y0, q.x1, q.y1)) for q in e.itertuples()]
    les = store.lesions(cfg); imgs = store.images(cfg).set_index("filestem")
    cache = P(cfg, "cache_dir", f"img{cfg.data.cache_long_side}")
    for q in les.iloc[r.permutation(len(les))[:n_real]].itertuples():
        s = float(imgs.scale1024.loc[q.filestem])
        items.append(("real", -1, q.lesion_id, cache / f"{q.filestem}.png", (q.x0 * s, q.y0 * s, q.x1 * s, q.y1 * s)))
    order = r.permutation(len(items))
    key, pics = [], []
    for i, j in enumerate(order):
        src, fold, ref, path, box = items[j]
        im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        c = _crop256(im, box)
        cid = f"c{i:03d}"
        cv2.imwrite(str(out / "crops" / f"{cid}.png"), c)
        key.append(dict(crop_id=cid, source=src, fold=fold, ref=ref))
        pics.append((cid, base64.b64encode(cv2.imencode(".png", c)[1].tobytes()).decode()))
    pd.DataFrame(key).to_csv(out / "audit_key.csv", index=False)
    write_text(out / "audit.html", _html(pics))
    write_text(out / "README.md", f"Blinded audit kit: {len(pics)} crops. Open audit.html in a browser, rate each crop "
               "with keys 1-4 (1 plausible lesion, 2 artefact, 3 nothing visible, 4 off bone), then press 'Save' and put "
               "audit_ratings.csv next to this file (mirror/artifacts/r2/audit/). Do NOT open audit_key.csv.\n")
    return out / "audit.html"


def _html(pics) -> str:
    data = json.dumps([dict(id=c, src="data:image/png;base64," + b) for c, b in pics])
    return """<!doctype html><html><head><meta charset="utf-8"><title>Blinded audit</title><style>
body{font-family:sans-serif;text-align:center;background:#222;color:#eee} img{width:512px;height:512px;image-rendering:auto}
.k{display:inline-block;margin:6px;padding:6px 10px;border:1px solid #888}</style></head><body>
<h3 id="t"></h3><img id="im"><div><span class="k">1 plausible lesion</span><span class="k">2 artefact</span>
<span class="k">3 nothing visible</span><span class="k">4 off bone</span><span class="k">Backspace = back</span></div>
<button onclick="save()">Save audit_ratings.csv</button><script>
const D=""" + data + """;const L={"1":"plausible_lesion","2":"artefact","3":"nothing_visible","4":"off_bone"};
let i=0,R={};function show(){if(i>=D.length){document.getElementById('t').innerText='done ('+Object.keys(R).length+'/'+D.length+') - press Save';return;}
document.getElementById('t').innerText=(i+1)+' / '+D.length+'  '+D[i].id+(R[D[i].id]?' ['+R[D[i].id]+']':'');document.getElementById('im').src=D[i].src;}
document.addEventListener('keydown',e=>{if(L[e.key]&&i<D.length){R[D[i].id]=L[e.key];i++;show();}else if(e.key=='Backspace'&&i>0){i--;show();}});
function save(){let s='crop_id,rating\\n';for(const d of D){if(R[d.id])s+=d.id+','+R[d.id]+'\\n';}
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([s],{type:'text/csv'}));a.download='audit_ratings.csv';a.click();}
show();</script></body></html>"""


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(c - h), float(c + h))


def score(kit_dir: Path, out_csv: Path, fig: Path | None = None) -> pd.DataFrame:
    """Join ratings with the hidden key (first time the key is read) -> rates per source with Wilson 95% CIs."""
    kit_dir = Path(kit_dir)
    rt = pd.read_csv(kit_dir / "audit_ratings.csv")
    assert rt.crop_id.is_unique, "one row per crop"
    key = pd.read_csv(kit_dir / "audit_key.csv")
    m = key.merge(rt, on="crop_id", how="inner")
    rows = []
    for src, g in m.groupby("source"):
        for lab in LABELS.values():
            k = int((g.rating == lab).sum()); lo, hi = wilson(k, len(g))
            rows.append(dict(source=src, rating=lab, k=k, n=len(g), rate=k / len(g), lo=lo, hi=hi))
    df = pd.DataFrame(rows)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    if fig is not None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        p = df[df.rating == "plausible_lesion"]
        fig_, ax = plt.subplots(figsize=(6, 3.5))
        ax.errorbar(p.source, p.rate, yerr=[p.rate - p.lo, p.hi - p.rate], fmt="o", capsize=4)
        ax.set_ylabel("rated 'plausible lesion' (Wilson 95% CI)"); ax.set_ylim(0, 1); ax.grid(alpha=0.3)
        fig_.tight_layout(); fig_.savefig(fig, dpi=130); plt.close(fig_)
    return df
