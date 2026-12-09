import json

import numpy as np
from omegaconf import OmegaConf

from gla.eval.analysis import primary_analysis
from gla.eval.simulate import make_world, sim_preds
from gla.report.figures import make_all
from gla.report.tables import build

ECFG = OmegaConf.create(dict(hit_iou=0.3, centre_hit=True, fp_targets_primary=[0.01, 0.02, 0.05, 0.1],
                             fp_targets_curve=[0.01, 0.05, 0.1, 0.5], bootstrap_B=20, jackknife_groups=5,
                             permutations=20, primary_contrasts=[["A3", "A0"], ["A3", "A2"]]))


def test_report_renders_on_simulated(tmp_path):
    rng = np.random.default_rng(0)
    truths, zs = make_world(rng, n_pat_fold=(40, 40, 40))
    preds = {a: [sim_preds(rng, t, z, mu) for t, z in zip(truths, zs)]
             for a, mu in [("A0", 0.0), ("A1", 0.1), ("A2", 0.2), ("A3", 0.4)]}
    r = primary_analysis(preds, truths, ECFG, seed=0)
    res = tmp_path / "results"; res.mkdir()
    r["main"].to_csv(res / "main_table.csv", index=False)
    r["contrasts"].to_csv(res / "contrasts.csv", index=False)
    r["curves"].to_csv(res / "froc_curves.csv", index=False)
    (res / "fingerprint.csv").write_text("")
    synth = tmp_path / "synth"
    for f in range(3):
        d = synth / f"fold{f}" / "diff"; d.mkdir(parents=True)
        (d / "funnel.json").write_text(json.dumps(dict(fold=f, n_cands=900, p_change=900, p_contrast=600, p_box=850,
                                                       p_bone=850, gates_passed=550, accepted_cands=520,
                                                       memo_reject_rate=0.03, need=128, k_used=128, events=[])))
    judge = tmp_path / "judge.json"
    judge.write_text(json.dumps(dict(folds={"0": dict(auc_L_vs_N=[0.8, 0.7, 0.9])},
                                     aggregate=dict(auc_L_vs_N=0.8, judge_valid=True))))
    out = make_all(res, tmp_path / "figs", synth)
    assert {p.name for p in out} == {"froc_curves.png", "forest_contrasts.png", "funnel.png"}
    txt = build(res, synth, tmp_path / "t.md", judge_json=judge)
    assert "FROC-4" in txt and "A3 − A0" in txt and "accepted (gates" in txt and "judge valid" in txt


def test_md_to_docx(tmp_path):
    from docx import Document
    from gla.report.docx_export import md_to_docx
    md = tmp_path / "r.md"
    md.write_text("# T\n\n<!-- hidden -->\n## S\n\nSome **bold** and *it*.\n\n- a\n\n| x | y |\n|---|---|\n| 1 | 2 |\n")
    d = Document(str(md_to_docx(md, tmp_path / "r.docx")))
    assert len(d.tables) == 1 and "hidden" not in "\n".join(p.text for p in d.paragraphs)
