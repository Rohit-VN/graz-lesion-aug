"""PLAN_ROUND2 §6.10: regression tests for round-1 production bugs (BCa NaN is in test_bca_ties; lesion-free
bootstrap replicate in test_analysis; prediction skip logic in test_deliverables)."""
import cv2
import numpy as np
from omegaconf import OmegaConf

from gla.gen.empty import gen_inputs
from gla.gen.inpaint import prepare

GCFG = OmegaConf.create(dict(crop_factor=3.0, crop_min_native=64, crop_max_native=512, resolution=512,
                             inference=dict(mask_dilate_px_native=3)))


def test_empty_batch_indexing_returns_512_images_and_masks():
    rng = np.random.default_rng(0)
    host = rng.integers(0, 255, (400, 300)).astype(np.uint8)
    polys = [np.array([[100, 100], [130, 100], [130, 140], [100, 140]], float),
             np.array([[200, 250], [220, 250], [220, 270], [200, 270]], float)]
    prep = [(f"s{i}", host, *prepare(host, p, GCFG)) for i, p in enumerate(polys)]
    ims, ms = gen_inputs(prep)
    assert len(ims) == 2 and all(im.size == (512, 512) and im.mode == "RGB" for im in ims)
    assert all(m.size == (512, 512) and np.asarray(m).max() == 255 for m in ms)


def test_r2_runner_done_requires_preds_marker(tmp_path):
    from gla.det.queue import R2Runner
    cfg = OmegaConf.create(dict(paths=dict(preds_dir=str(tmp_path))))
    r = R2Runner(cfg); job = dict(name="S5_f0_s0")
    assert not r.done(job)
    (tmp_path / "S5_f0_s0").mkdir(); (tmp_path / "S5_f0_s0" / "DONE").write_text("ok")
    assert r.done(job)
