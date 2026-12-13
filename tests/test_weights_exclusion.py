"""PLAN_ROUND2 §6.5: patient weighting and patient/image exclusion."""
import numpy as np
import pandas as pd

from gla.eval.analysis import FoldArm, FoldTruth, pooled_sens
from gla.eval.simulate import make_world, sim_preds

TG = [0.01, 0.05, 0.1, 0.5]


def test_patient_weighted_equals_unweighted_with_one_lesion_per_patient():
    rng = np.random.default_rng(0)
    truths, zs = make_world(rng, n_pat_fold=(60, 60, 60), les_pat_fold=(8, 8, 8), n_les_fold=(8, 8, 8))
    for t, z in zip(truths, zs):
        assert t.lesions.patient_id.is_unique
        fa = FoldArm.build(sim_preds(rng, t, z, 0.0), t)
        w = [np.ones(len(t.patients))]
        tw = t.patient_weighted()
        assert np.allclose(tw.les_w0, 1.0)
        assert np.allclose(pooled_sens([fa], [t], w, TG), pooled_sens([fa], [tw], w, TG))


def test_patient_weighted_sums_to_one_per_patient():
    t = FoldTruth(0, pd.DataFrame(dict(filestem=["a", "b", "c"], patient_id=[1, 1, 2])),
                  pd.DataFrame(dict(filestem=["a", "a", "b", "c"], patient_id=[1, 1, 1, 2], x0=[0., 20, 40, 0],
                                    y0=[0.] * 4, x1=[10., 30, 50, 10], y1=[10.] * 4)))
    tw = t.patient_weighted()
    assert np.allclose(tw.les_w0, [1 / 3, 1 / 3, 1 / 3, 1.0])
    # only patient 2's lesion detected: unweighted 1/4, patient-weighted 1/2
    p = pd.DataFrame(dict(filestem=["c"], x0=[0.], y0=[0.], x1=[10.], y1=[10.], conf=[0.9]))
    assert pooled_sens([FoldArm.build(p, t)], [t], [np.ones(2)], [1.0])[0] == 0.25
    assert pooled_sens([FoldArm.build(p, tw)], [tw], [np.ones(2)], [1.0])[0] == 0.5


def test_drop_patient_removes_images_lesions_predictions():
    t = FoldTruth(0, pd.DataFrame(dict(filestem=["a", "b", "c", "d"], patient_id=[1, 1, 2, 3])),
                  pd.DataFrame(dict(filestem=["a", "c"], patient_id=[1, 2], x0=[0., 0], y0=[0., 0], x1=[10., 10],
                                    y1=[10., 10])))
    d = t.drop_patients([1])
    assert set(d.images.filestem) == {"c", "d"} and list(d.lesions.filestem) == ["c"]
    assert set(d.dropped_stems) == {"a", "b"} and list(d.patients) == [2, 3]
    p = pd.DataFrame(dict(filestem=["a", "b", "c", "d"], x0=[0., 50, 0, 50], y0=[0., 50, 0, 50], x1=[10., 60, 10, 60],
                          y1=[10., 60, 10, 60], conf=[0.9, 0.8, 0.7, 0.6]))
    fa = FoldArm.build(p, d)                     # predictions on a/b dropped, no "non-test image" error
    assert len(fa.conf) == 2 and fa.lesion.tolist() == [0, -1]
    assert pooled_sens([fa], [d], [np.ones(2)], [0.5])[0] == 1.0


def test_drop_unannotated_lesion_patient_views():
    t = FoldTruth(0, pd.DataFrame(dict(filestem=["a", "b", "c"], patient_id=[1, 1, 2])),
                  pd.DataFrame(dict(filestem=["a"], patient_id=[1], x0=[0.], y0=[0.], x1=[10.], y1=[10.])))
    assert t.unannotated_lesion_patient_views() == ["b"]
    d = t.drop_images(t.unannotated_lesion_patient_views())
    p = pd.DataFrame(dict(filestem=["b", "a"], x0=[50., 0], y0=[50., 0], x1=[60., 10], y1=[60., 10], conf=[0.9, 0.8]))
    # FP on b is ignored -> lesion found at 0 FP/image; images counted: a, c
    assert pooled_sens([FoldArm.build(p, d)], [d], [np.ones(len(d.patients))], [0.0])[0] == 1.0
    assert pooled_sens([FoldArm.build(p, t)], [t], [np.ones(len(t.patients))], [0.0])[0] == 0.0
