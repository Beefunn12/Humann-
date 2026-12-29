"""Automatic MOTION GATE (hard rule, user 2026-12-29 22:40): every shot must show real subject motion for its whole
length, not a still plate with a camera move or labels.

Method (per shot, per 1-s window): sample frames at `fps` (default 10), downscale to `width` px, blur lightly (kills
film grain), dense Farneback optical flow between consecutive samples, fit the GLOBAL camera move as a partial
affine (rotation + uniform scale + translation) by RANSAC on a flow grid and subtract it. What is left is subject
motion. Metrics per window: `subj` = mean of the top-10% residual magnitudes (px per sample at `width`), `area` =
fraction of pixels whose residual exceeds 0.3 px. A window fails when `subj` < thr.subj or `area` < thr.area.
Thresholds come from calibration on v5's best shots (`calibrate`): 0.5 x their 20th-percentile window values."""
from __future__ import annotations
import json
import math
import numpy as np
import cv2


def _frames(path, t0, t1, fps, width):
    cap = cv2.VideoCapture(path)
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out, t = [], t0
    while t < t1 - 1e-6:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * vfps)))
        ok, fr = cap.read()
        if not ok:
            break
        h = int(round(fr.shape[0] * width / fr.shape[1]))
        g = cv2.cvtColor(cv2.resize(fr, (width, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        out.append((t, cv2.GaussianBlur(g, (5, 5), 1.2)))
        t += 1.0 / fps
    cap.release()
    return out


def residual_flow(a: np.ndarray, b: np.ndarray, step: int = 8) -> np.ndarray:
    """Optical flow a->b minus the best global partial affine (the camera). Returns |residual| per pixel."""
    fl = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 21, 3, 5, 1.1, 0)
    h, w = a.shape
    ys, xs = np.mgrid[step // 2:h:step, step // 2:w:step]
    src = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float32)
    dst = src + fl[ys.ravel(), xs.ravel()]
    M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=1.0, maxIters=2000)
    if M is None:
        M = np.array([[1, 0, 0], [0, 1, 0]], np.float32)
    Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
    cx = M[0, 0] * X + M[0, 1] * Y + M[0, 2] - X
    cy = M[1, 0] * X + M[1, 1] * Y + M[1, 2] - Y
    m = 12  # ignore borders (camera edge reveal, vignette)
    r = np.hypot(fl[..., 0] - cx, fl[..., 1] - cy)[m:-m, m:-m]
    return r


def window_metrics(res_list):
    if not res_list:
        return {"subj": 0.0, "area": 0.0}
    subj, area = [], []
    for r in res_list:
        v = np.sort(r.ravel())
        subj.append(float(v[int(len(v) * 0.9):].mean()))
        area.append(float((r > 0.3).mean()))
    return {"subj": round(float(np.mean(subj)), 4), "area": round(float(np.mean(area)), 4)}


def measure(path, shots, fps=10.0, width=480, win_s=1.0, skip_s=0.15):
    """shots: [{id, t0, t1}]. Cut frames are skipped (`skip_s` at both ends) so a cut is never counted as motion."""
    rep = []
    for sh in shots:
        fr = _frames(path, sh["t0"] + skip_s, sh["t1"] - skip_s, fps, width)
        res = [(fr[i][0], residual_flow(fr[i][1], fr[i + 1][1])) for i in range(len(fr) - 1)]
        wins, t = [], sh["t0"] + skip_s
        while t < sh["t1"] - skip_s - 0.25:
            sel = [r for (tt, r) in res if t <= tt < t + win_s]
            if sel:
                wins.append(dict(t=round(t, 2), **window_metrics(sel)))
            t += win_s
        rep.append({"id": sh["id"], "t0": sh["t0"], "t1": sh["t1"], **window_metrics([r for _, r in res]), "windows": wins})
    return rep


def gate(rep, thr):
    fails = []
    for s in rep:
        if s["id"] in thr.get("exempt", []):
            continue
        if s["subj"] < thr["subj"] or s["area"] < thr["area"]:
            fails.append(f"{s['id']}: shot subject motion subj={s['subj']} area={s['area']} < {thr['subj']}/{thr['area']}")
        for w in s["windows"]:
            if w["subj"] < thr["win_subj"] or w["area"] < thr["win_area"]:
                fails.append(f"{s['id']}@{w['t']}s: 1-s window subj={w['subj']} area={w['area']} < {thr['win_subj']}/{thr['win_area']}")
    return fails


def calibrate(rep, best_ids, factor=0.5, pct=20):
    sel = [s for s in rep if s["id"] in best_ids]
    W = [w for s in sel for w in s["windows"]]
    p = lambda k, L: float(np.percentile([x[k] for x in L], pct))
    return {"subj": round(factor * p("subj", sel), 4), "area": round(factor * p("area", sel), 4),
            "win_subj": round(factor * p("subj", W), 4), "win_area": round(factor * p("area", W), 4),
            "calibrated_on": sorted(best_ids), "factor": factor, "percentile": pct, "exempt": []}


def shots_from_video(v):
    out, t = [], 0.0
    for s in v.shots:
        out.append({"id": s.id, "t0": round(t, 4), "t1": round(t + s.duration_s, 4)})
        t += s.duration_s
    return out
