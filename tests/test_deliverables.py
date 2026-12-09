import json

import cv2
import numpy as np
import pandas as pd
from pptx import Presentation

from gla.report.assemble import assemble
from gla.report.slides import build as build_slides
from gla.report.supplement import export_real_crops, make_supplement


def _fake_mirror(root, n_sites=6):
    rng = np.random.default_rng(0)
    d = root / "artifacts" / "synth" / "fold0" / "diff"; cp = d.parent / "cp"; d.mkdir(parents=True); cp.mkdir()
    rows, cands = [], []
    for i in range(n_sites):
        sid = f"f0s{i:04d}"
        im = (rng.random((256, 160)) * 255).astype(np.uint8)
        cv2.imwrite(str(d / f"{sid}.png"), im); cv2.imwrite(str(cp / f"{sid}.png"), im)
        rows.append(dict(site_id=sid, cand=1, host_filestem="h", host_patient=1, scale=1.0, x0=40.0, y0=60.0,
                         x1=80.0, y1=100.0, W=160, H=256))
        cands.append(dict(site_id=sid, cand=1, memo_sim=0.1 * i, memo_nn=f"L{i % 2:03d}"))
    pd.DataFrame(rows).to_parquet(d / "index.parquet")
    pd.DataFrame(rows).drop(columns="cand").to_parquet(cp / "index.parquet")
    pd.DataFrame(cands).to_parquet(d / "cands.parquet")
    (d / "funnel.json").write_text(json.dumps(dict(fold=0, n_cands=18, p_change=18, p_contrast=12, p_box=15, p_bone=14,
                                                   gates_passed=10, accepted_cands=9, memo_reject_rate=0.1,
                                                   accepted_sites=6, need=4, k_used=4, events=[])))
    nd = root / "native8"; nd.mkdir()
    les = []
    for j in range(2):
        cv2.imwrite(str(nd / f"img{j}.png"), (rng.random((300, 200)) * 255).astype(np.uint8))
        les.append(dict(lesion_id=f"L{j:03d}", filestem=f"img{j}", patient_id=j, x0=50.0, y0=50.0, x1=90.0, y1=80.0))
    export_real_crops(pd.DataFrame(les), nd, root / "artifacts" / "supp" / "real")
    return root


def test_supplement_report_slides(tmp_path):
    mir = _fake_mirror(tmp_path / "mirror")
    repo = tmp_path / "repo"; rep = repo / "reports"; (rep / "gates").mkdir(parents=True); (repo / "results").mkdir()
    figs = make_supplement(mir / "artifacts" / "synth", mir / "artifacts" / "supp" / "real", rep / "figs")
    assert {p.name for p in figs} == {"supp_real_lesions.png", "supp_synthetic_lesions.png",
                                      "supp_most_similar_pairs.png", "supp_cp_vs_diffusion.png"}
    (rep / "final_report_draft.md").write_text("# T\n\nDRAFT\n\n## 9. Results\n<!-- AUTO -->\n\n## 10. Discussion\nx\n")
    (rep / "results_tables.md").write_text("# R\n\n## Generation funnel (A3)\n\n| a |\n|---|\n| 1 |\n\n"
                                           "## Primary endpoint: FROC-4\n\n| SECRET |\n|---|\n| 0.9 |\n")
    txt = assemble(rep, locked=False).read_text()
    assert "Generation funnel" in txt and "SECRET" not in txt and "Pending" in txt and "## Supplement" in txt
    txt = assemble(rep, locked=True).read_text()
    assert "SECRET" in txt and "### Primary endpoint" in txt and txt.index("## 10. Discussion") > txt.index("SECRET")
    out = build_slides(repo, rep / "slides.pptx", mir)
    assert len(Presentation(str(out)).slides) == 12


def test_preds_complete_redoes_short_fp_empty(tmp_path):
    import json
    from gla.det.yolo import _preds_complete
    out = tmp_path / "fp_empty.parquet"; man = tmp_path / "manifest_fp_empty.json"
    assert not _preds_complete(out, man, 10)
    out.write_bytes(b"x"); man.write_text(json.dumps(dict(n_items=0)))
    assert not _preds_complete(out, man, 120)      # earlier run saw 0 images -> redo
    man.write_text(json.dumps(dict(n_items=120)))
    assert _preds_complete(out, man, 120)
