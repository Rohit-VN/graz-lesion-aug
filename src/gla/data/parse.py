"""Parse GRAZPEDWRI-DX metadata: filenames, dataset.csv, Supervisely polygons, YOLO labels."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

FN = re.compile(r"^(?P<pid>\d{4})_(?P<hash>\d+)_(?P<study>\d+)_WRI-(?P<lat>[LR])(?P<proj>\d)_(?P<sex>[A-Z])(?P<age>\d{3})$")

OBJ_CLASSES = ["boneanomaly", "bonelesion", "foreignbody", "fracture", "metal", "periostealreaction",
               "pronatorsign", "softtissue", "text"]


def parse_filestem(stem: str) -> dict:
    m = FN.match(stem)
    if not m:
        raise ValueError(f"unparseable filestem: {stem}")
    g = m.groupdict()
    return dict(filestem=stem, patient_id=int(g["pid"]), timehash=g["hash"], study=int(g["study"]),
                laterality=g["lat"], projection=int(g["proj"]), sex=g["sex"], age_code=int(g["age"]))


def polygon_bbox(pts: np.ndarray) -> tuple[float, float, float, float]:
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    return float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())


def polygon_area(pts: np.ndarray) -> float:
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(p) < 3:
        return 0.0
    x, y = p[:, 0], p[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def scale_points(pts: np.ndarray, s: float) -> np.ndarray:
    return np.asarray(pts, dtype=np.float64) * s


def box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def yolo_to_xyxy(cx, cy, w, h, W, H):
    return ((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H)


def parse_all(raw_dir: Path, target: str = "bonelesion"):
    """Returns (images_df, lesions_df, report_lines)."""
    raw_dir = Path(raw_dir)
    fs = raw_dir / "fs"
    ds = pd.read_csv(raw_dir / "dataset.csv", encoding="utf-8-sig")
    ann_dir = fs / "supervisely" / "wrist" / "ann"
    meta = __import__("yaml").safe_load(open(fs / "yolov5" / "meta.yaml"))
    names = list(meta["names"])
    cls_idx = names.index(target)
    rep = [f"yolo meta names={names}; {target} index={cls_idx}"]

    rows, les = [], []
    for jf in sorted(ann_dir.glob("*.json")):
        stem = jf.name[:-len(".json")]
        if stem.endswith(".png"):
            stem = stem[:-4]
        info = parse_filestem(stem)
        d = json.load(open(jf))
        W, H = int(d["size"]["width"]), int(d["size"]["height"])
        counts = {c: 0 for c in OBJ_CLASSES}
        for obj in d["objects"]:
            c = obj["classTitle"]
            if c in counts:
                counts[c] += 1
            if c == target:
                ext = np.asarray(obj["points"]["exterior"], dtype=np.float64)
                if len(ext) == 2:  # rectangle stored as two corners
                    (x0, y0), (x1, y1) = ext
                    ext = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
                bb = polygon_bbox(ext)
                les.append(dict(filestem=stem, patient_id=info["patient_id"], projection=info["projection"],
                                laterality=info["laterality"], width=W, height=H,
                                poly=json.dumps(ext.round(2).tolist()), x0=bb[0], y0=bb[1], x1=bb[2], y1=bb[3],
                                poly_area=polygon_area(ext), n_pts=len(ext)))
        rows.append(dict(**info, width=W, height=H, **{f"n_{c}": v for c, v in counts.items()},
                         tags=",".join(t if isinstance(t, str) else t.get("name", "") for t in d.get("tags", []))))
    img = pd.DataFrame(rows)
    ds = ds.rename(columns={"filestem": "filestem"})
    keep = ["filestem", "patient_id", "age", "gender", "initial_exam", "ao_classification", "cast",
            "diagnosis_uncertain", "osteopenia", "fracture_visible", "metal", "pixel_spacing", "device_manufacturer"]
    ds2 = ds[[c for c in keep if c in ds.columns]].rename(columns={"patient_id": "patient_id_csv"})
    img = img.merge(ds2, on="filestem", how="left", validate="one_to_one")
    mism = (img.patient_id_csv.astype("Int64") != img.patient_id.astype("Int64")).sum()
    rep.append(f"images={len(img)} dataset.csv rows={len(ds)} missing_in_csv={img.patient_id_csv.isna().sum()} pid_mismatch={mism}")
    for c in ["cast", "diagnosis_uncertain", "osteopenia", "fracture_visible", "metal", "initial_exam"]:
        if c in img.columns:
            img[c] = img[c].fillna(0).astype(int)
    img["n_lesion"] = img["n_bonelesion"]
    lesions = pd.DataFrame(les)
    lesions.insert(0, "lesion_id", [f"L{i:03d}" for i in range(len(lesions))])

    # YOLO label cross-check
    ydir = fs / "yolov5" / "labels"
    ious = []
    for _, r in lesions.iterrows():
        lf = ydir / f"{r.filestem}.txt"
        best = np.nan
        if lf.exists():
            boxes = [list(map(float, ln.split()[1:5])) for ln in lf.read_text().splitlines()
                     if ln.strip() and int(ln.split()[0]) == cls_idx]
            if boxes:
                best = max(box_iou((r.x0, r.y0, r.x1, r.y1), yolo_to_xyxy(*b, r.width, r.height)) for b in boxes)
        ious.append(best)
    lesions["yolo_iou"] = ious
    rep.append(f"lesions={len(lesions)} in images={lesions.filestem.nunique()} patients={lesions.patient_id.nunique()}")
    rep.append(f"yolo_iou<0.9: {int((lesions.yolo_iou < 0.9).sum())} ; nan: {int(lesions.yolo_iou.isna().sum())}")
    return img, lesions, rep
