"""Lesion-site placement: ORB+RANSAC similarity registration of training-fold lesion sites into same-projection
hosts (mirrored if laterality differs) + shape augmentation; KDE fallback. Sites are stored in HOST NATIVE pixels
together with the full 2x3 affine source-native -> host-native (used by copy-paste)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from gla.masks.bone import bone_mask, overlap, poly_mask


def clahe512(img8: np.ndarray, S: int = 512):
    h, w = img8.shape
    s = S / max(h, w)
    im = cv2.resize(img8, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return cv2.createCLAHE(2.0, (8, 8)).apply(im), s


def orb_feats(img512: np.ndarray, n: int):
    orb = cv2.ORB_create(n)
    return orb.detectAndCompute(img512, None)


def similarity_from_feats(f1, f2, pc):
    k1, d1 = f1; k2, d2 = f2
    if d1 is None or d2 is None or len(k1) < pc.min_inliers or len(k2) < pc.min_inliers:
        return None
    m = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    good = [p[0] for p in m if len(p) == 2 and p[0].distance < pc.lowe_ratio * p[1].distance]
    if len(good) < pc.min_inliers:
        return None
    src = np.float32([k1[g.queryIdx].pt for g in good]); dst = np.float32([k2[g.trainIdx].pt for g in good])
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=pc.ransac_reproj)
    if M is None or inl is None or int(inl.sum()) < pc.min_inliers:
        return None
    scale = float(np.hypot(M[0, 0], M[1, 0])); rot = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    if not (pc.scale_range[0] <= scale <= pc.scale_range[1]) or abs(rot) > pc.max_rot_deg:
        return None
    return M, int(inl.sum()), scale, rot


def h3(A2x3: np.ndarray) -> np.ndarray:
    return np.vstack([A2x3, [0, 0, 1]])


def apply_affine(A: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    return pts @ A[:2, :2].T + A[:2, 2]


def mirror_mat(W: int) -> np.ndarray:
    return np.array([[-1, 0, W - 1], [0, 1, 0], [0, 0, 1]], np.float64)


def aug_mat(center, scale, rot_deg, flip) -> np.ndarray:
    """Shape augmentation about `center`: optional horizontal flip, rotation, isotropic scale."""
    cx, cy = center
    T1 = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], float)
    F = np.diag([-1.0 if flip else 1.0, 1.0, 1.0])
    t = np.radians(rot_deg)
    R = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]]) * np.array([[scale], [scale], [1]])
    R[2] = [0, 0, 1]
    T2 = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]], float)
    return T2 @ R @ F @ T1


@dataclass
class Img:
    stem: str
    native: np.ndarray      # uint8 native
    s512: float
    feats: tuple
    bone: np.ndarray        # bone mask at native resolution (bool)


class Placer:
    def __init__(self, cfg, native_dir: Path, images: pd.DataFrame, lesions_train: pd.DataFrame, rng):
        self.cfg = cfg; self.pc = cfg.placement; self.native_dir = Path(native_dir)
        self.images = images.set_index("filestem"); self.L = lesions_train.reset_index(drop=True); self.rng = rng
        self._cache: dict[str, Img] = {}
        self.stats = dict(reg_try=0, reg_ok=0, kde=0, failed=0)
        # bone-overlap threshold and area bounds from TRAINING lesions only
        ovs, areas = [], []
        for _, r in self.L.iterrows():
            im = self.get(r.filestem)
            pm = poly_mask(im.native.shape, json.loads(r.poly))
            ovs.append(overlap(pm, im.bone)); areas.append(pm.sum() / (max(im.native.shape) ** 2))
        self.L["bone_overlap"] = ovs; self.L["area_frac"] = areas
        self.tau_bone = float(max(0.5, np.quantile(ovs, cfg.masks.bone_overlap_quantile)))
        q = self.pc.area_bounds_quantiles
        self.area_bounds = (float(np.quantile(areas, q[0])), float(np.quantile(areas, q[1])))
        # KDE support: lesion centres normalised to [0,1] in an R-laterality frame, per projection
        self.kde_pts = {}
        for proj, g in self.L.groupby("projection"):
            pts = []
            for _, r in g.iterrows():
                cx = (r.x0 + r.x1) / 2 / r.width; cy = (r.y0 + r.y1) / 2 / r.height
                pts.append((1 - cx if r.laterality == "L" else cx, cy))
            self.kde_pts[int(proj)] = np.array(pts)

    def get(self, stem: str) -> Img:
        if stem not in self._cache:
            if len(self._cache) > 600:
                self._cache.clear()
            nat = cv2.imread(str(self.native_dir / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
            assert nat is not None, stem
            c, s = clahe512(nat, self.pc.reg_long_side)
            m = self.cfg.masks
            bone = bone_mask(c, m.clahe_clip, m.clahe_tile, m.multiotsu_classes, m.close_radius_frac)
            bone = cv2.resize(bone.astype(np.uint8), nat.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
            self._cache[stem] = Img(stem, nat, s, orb_feats(c, self.pc.orb_features), bone)
        return self._cache[stem]

    def _check(self, host: Img, poly: np.ndarray):
        H, W = host.native.shape
        x0, y0 = poly.min(0); x1, y1 = poly.max(0)
        mg = 0.02 * max(H, W)
        if x0 < mg or y0 < mg or x1 > W - 1 - mg or y1 > H - 1 - mg:
            return None
        pm = poly_mask((H, W), poly)
        a = pm.sum() / (max(H, W) ** 2)
        if not (self.area_bounds[0] * 0.8 <= a <= self.area_bounds[1] * 1.25):
            return None
        ov = overlap(pm, host.bone)
        if ov < self.tau_bone:
            return None
        return ov, a

    def _aug_and_jitter(self, A_base: np.ndarray, src_poly: np.ndarray, host: Img):
        sa = self.pc.shape_aug
        H, W = host.native.shape
        for _ in range(self.pc.max_jitter_tries):
            p0 = apply_affine(A_base, src_poly)
            c = p0.mean(0)
            A_aug = aug_mat(c, self.rng.uniform(*sa.scale), self.rng.uniform(-sa.rot_deg, sa.rot_deg),
                            self.rng.random() < sa.flip_p)
            j = self.rng.normal(0, self.pc.jitter_frac * max(H, W), 2)
            A = np.array([[1, 0, j[0]], [0, 1, j[1]], [0, 0, 1]]) @ A_aug @ A_base
            poly = apply_affine(A, src_poly)
            chk = self._check(host, poly)
            if chk is not None:
                return A, poly, chk
        return None

    def place(self, les: pd.Series, host_stem: str, allow_kde: bool = True, n_kde: int = 30):
        """Try registration into host; returns dict or None."""
        src = self.get(les.filestem); host = self.get(host_stem)
        hrow = self.images.loc[host_stem]
        src_poly = np.asarray(json.loads(les.poly), np.float64)
        Hs, Ws = src.native.shape
        F = mirror_mat(Ws) if les.laterality != hrow.laterality else np.eye(3)
        self.stats["reg_try"] += 1
        # registration is done on the (possibly mirrored) source at 512
        src512 = clahe512(src.native if les.laterality == hrow.laterality else src.native[:, ::-1].copy(),
                          self.pc.reg_long_side)[0]
        feats = orb_feats(src512, self.pc.orb_features) if les.laterality != hrow.laterality else src.feats
        reg = similarity_from_feats(feats, host.feats, self.pc)
        if reg is not None:
            M, ninl, sc, rot = reg
            A_base = np.diag([1 / host.s512, 1 / host.s512, 1]) @ h3(M) @ np.diag([src.s512, src.s512, 1]) @ F
            out = self._aug_and_jitter(A_base, src_poly, host)
            if out is not None:
                self.stats["reg_ok"] += 1
                A, poly, (ov, a) = out
                return dict(method="reg", A=A, poly=poly, bone_overlap=ov, area_frac=a, n_inliers=ninl, reg_scale=sc,
                            reg_rot=rot)
        if not allow_kde:
            return None
        return self.place_kde(les, host_stem, n_kde)

    def place_kde(self, les, host_stem, n_try=30):
        src = self.get(les.filestem); host = self.get(host_stem)
        hrow = self.images.loc[host_stem]
        src_poly = np.asarray(json.loads(les.poly), np.float64)
        Hs, Ws = src.native.shape; H, W = host.native.shape
        F = mirror_mat(Ws) if les.laterality != hrow.laterality else np.eye(3)
        pts = self.kde_pts.get(int(hrow.projection))
        if pts is None or len(pts) == 0:
            pts = np.concatenate(list(self.kde_pts.values()))
        bw = 0.05
        s = max(H, W) / max(Hs, Ws)
        c_src = apply_affine(F, src_poly).mean(0)
        for _ in range(n_try):
            p = pts[self.rng.integers(len(pts))] + self.rng.normal(0, bw, 2)
            px = (1 - p[0]) if hrow.laterality == "L" else p[0]
            tgt = np.array([px * W, p[1] * H])
            A_base = np.array([[s, 0, tgt[0] - s * c_src[0]], [0, s, tgt[1] - s * c_src[1]], [0, 0, 1]]) @ F
            out = self._aug_and_jitter(A_base, src_poly, host)
            if out is not None:
                self.stats["kde"] += 1
                A, poly, (ov, a) = out
                return dict(method="kde", A=A, poly=poly, bone_overlap=ov, area_frac=a, n_inliers=0, reg_scale=s,
                            reg_rot=0.0)
        return None


def make_sites(placer: Placer, hosts: list[str], n_sites: int, prefix: str, max_reg_hosts: int = 6,
               one_per_host: bool = False) -> pd.DataFrame:
    """Round-robin over shuffled training lesions; same-projection hosts; registration then KDE fallback."""
    rng = placer.rng; L = placer.L; imgs = placer.images
    order = rng.permutation(len(L))
    hosts = list(hosts)
    hosts_by_proj = {}
    for h in hosts:
        hosts_by_proj.setdefault(int(imgs.loc[h].projection), []).append(h)
    rows = []; k = 0; attempts = 0
    host_iter = iter(rng.permutation(hosts).tolist()) if one_per_host else None
    while len(rows) < n_sites and attempts < n_sites * 4:
        attempts += 1
        les = L.iloc[order[k % len(L)]]; k += 1
        if one_per_host:
            try:
                h = next(host_iter)
            except StopIteration:
                break
            cands = [h]
        else:
            pool = hosts_by_proj.get(int(les.projection)) or hosts
            cands = [pool[i] for i in rng.permutation(len(pool))[:max_reg_hosts]]
        res = None
        for h in cands:
            res = placer.place(les, h, allow_kde=False)
            if res is not None:
                break
        if res is None:
            h = cands[0]
            res = placer.place_kde(les, h)
        if res is None:
            placer.stats["failed"] += 1
            continue
        hrow = imgs.loc[h]
        poly = res["poly"]
        rows.append(dict(site_id=f"{prefix}{len(rows):04d}", lesion_id=les.lesion_id, src_filestem=les.filestem,
                         host_filestem=h, host_patient=int(hrow.patient_id), method=res["method"],
                         A=json.dumps(np.round(res["A"][:2], 6).tolist()), poly=json.dumps(np.round(poly, 2).tolist()),
                         x0=float(poly[:, 0].min()), y0=float(poly[:, 1].min()), x1=float(poly[:, 0].max()),
                         y1=float(poly[:, 1].max()), host_w=int(hrow.native_w), host_h=int(hrow.native_h),
                         bone_overlap=res["bone_overlap"], area_frac=res["area_frac"], n_inliers=res["n_inliers"],
                         reg_scale=res["reg_scale"], reg_rot=res["reg_rot"]))
    return pd.DataFrame(rows)
