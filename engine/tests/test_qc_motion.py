"""Motion gate: a still plate with a camera push must score ~0 subject motion; moving subjects must score high."""
import numpy as np
import cv2
from medvid import qc_motion as M


def _plate(seed=0, h=270, w=480):
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur((rng.random((h, w)) * 255).astype(np.uint8), (0, 0), 3)
    return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)


def _zoom(img, z, dx):
    h, w = img.shape
    M_ = cv2.getRotationMatrix2D((w / 2, h / 2), 0, z)
    M_[0, 2] += dx
    return cv2.warpAffine(img, M_, (w, h), borderMode=cv2.BORDER_REFLECT)


def test_camera_push_on_still_plate_has_no_subject_motion():
    p = _plate()
    r = M.residual_flow(_zoom(p, 1.00, 0), _zoom(p, 1.02, 3))
    m = M.window_metrics([r])
    assert m["subj"] < 0.35 and m["area"] < 0.08, m


def test_moving_subjects_score_well_above_camera_push():
    p = _plate()
    a, b = p.copy(), p.copy()
    rng = np.random.default_rng(1)
    for _ in range(25):  # 25 "cells" moving 4 px right
        x, y = int(rng.integers(30, 420)), int(rng.integers(30, 240))
        cv2.circle(a, (x, y), 9, 240, -1)
        cv2.circle(b, (x + 4, y), 9, 240, -1)
    m_move = M.window_metrics([M.residual_flow(_zoom(a, 1.0, 0), _zoom(b, 1.02, 3))])
    m_cam = M.window_metrics([M.residual_flow(_zoom(p, 1.0, 0), _zoom(p, 1.02, 3))])
    assert m_move["subj"] > 3 * max(m_cam["subj"], 0.05), (m_move, m_cam)


def test_gate_and_calibrate():
    rep = [{"id": "a", "subj": 2.0, "area": 0.3, "windows": [{"t": 0, "subj": 2.0, "area": 0.3}, {"t": 1, "subj": 0.01, "area": 0.0}]},
           {"id": "b", "subj": 3.0, "area": 0.4, "windows": [{"t": 0, "subj": 3.0, "area": 0.4}]}]
    thr = M.calibrate(rep, {"a", "b"})
    fails = M.gate(rep, {**thr, "win_subj": 0.5, "win_area": 0.05})
    assert any("a@1" in f for f in fails) and not any(f.startswith("b") for f in fails)
