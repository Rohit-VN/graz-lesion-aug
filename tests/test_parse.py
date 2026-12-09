import numpy as np
import pytest
from gla.data.parse import parse_filestem, polygon_bbox, polygon_area, scale_points, box_iou, yolo_to_xyxy


def test_filestem():
    d = parse_filestem("4229_0020600143_02_WRI-L1_F010")
    assert d["patient_id"] == 4229 and d["study"] == 2 and d["laterality"] == "L"
    assert d["projection"] == 1 and d["sex"] == "F" and d["age_code"] == 10
    with pytest.raises(ValueError):
        parse_filestem("4229_x_02_WRI-L1_F010")


def test_polygon_box_scaling():
    pts = np.array([[10, 20], [50, 20], [50, 60], [10, 60]], float)
    assert polygon_bbox(pts) == (10, 20, 50, 60)
    assert polygon_area(pts) == pytest.approx(1600)
    s = 1024 / 866
    b = polygon_bbox(scale_points(pts, s))
    assert b == pytest.approx(tuple(v * s for v in (10, 20, 50, 60)))
    assert polygon_area(scale_points(pts, s)) == pytest.approx(1600 * s * s)


def test_iou_yolo():
    W, H = 200, 100
    b = yolo_to_xyxy(0.5, 0.5, 0.2, 0.4, W, H)
    assert b == pytest.approx((80, 30, 120, 70))
    assert box_iou(b, b) == pytest.approx(1.0)
    assert box_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)
