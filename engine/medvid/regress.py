"""Regression tests for elements the user liked (ported from Audit Part F, regress.py), usable on any mp4:
  balloon_thin_start : device-like pixels (bright, low saturation) in an ROI at the start vs at full inflation; < 0.45
  balloon_grows      : that fraction rises (> 3 points) with at most 2 drops larger than 1.5 points (smooth, even)
  heartbeat          : frame-to-frame motion repeats with a 0.6-1.2 s period (50-100 bpm), autocorrelation >= 0.5
CI renders tiny synthetic layers2d clips and runs these, so the v5 balloon + heartbeat can never silently regress."""
from __future__ import annotations
import json, sys
import cv2
import numpy as np


def read(path, t0, t1, w=480):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, t0 * 1000)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    out = []
    while True:
        ok, f = cap.read()
        if not ok or cap.get(cv2.CAP_PROP_POS_MSEC) > t1 * 1000 + 1:
            break
        out.append(cv2.resize(f, (w, w * 9 // 16)))
    return out, fps


def device_frac(img, roi):
    h, w = img.shape[:2]
    x0, y0, x1, y1 = roi
    c = img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    return 100.0 * ((hsv[..., 1] < 70) & (hsv[..., 2] > 120)).mean()


def balloon(path, s):
    F, fps = read(path, s["t0"], s["t1"])
    d = np.array([device_frac(f, s.get("roi", [0.30, 0.25, 0.75, 0.75])) for f in F])
    d = np.convolve(d, np.ones(3) / 3, mode="same")
    start, full = d[:3].mean(), d[-5:].mean()
    ratio = start / max(full, 1e-6)
    drops = int(np.sum(np.diff(d[2:-2]) < -1.5))
    return {"balloon_thin_start": {"start_pct": round(float(start), 2), "full_pct": round(float(full), 2),
                                   "ratio": round(float(ratio), 3), "pass_": bool(ratio < 0.45)},
            "balloon_grows": {"rise_pts": round(float(full - start), 2), "drops_over_1p5": drops,
                              "pass_": bool(full - start > 3 and drops <= 2)}}


def heart(path, s):
    F, fps = read(path, s["t0"], s["t1"])
    g = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in F]
    m = np.array([np.abs(g[i + 1] - g[i]).mean() for i in range(len(g) - 1)])
    x = m - m.mean()
    ac = np.correlate(x, x, "full")[len(x) - 1:]
    ac /= ac[0] + 1e-9
    lo, hi = int(fps * 0.6), int(fps * 1.2) + 1
    k = lo + int(np.argmax(ac[lo:hi]))
    return {"heartbeat": {"period_s": round(k / fps, 3), "bpm": round(60 * fps / k, 1), "autocorr": round(float(ac[k]), 3),
                          "pass_": bool(ac[k] >= 0.5)}}


def run(path, spec: dict) -> dict:
    out = {}
    if "balloon" in spec:
        out.update(balloon(path, spec["balloon"]))
    if "heart" in spec:
        out.update(heart(path, spec["heart"]))
    return out


if __name__ == "__main__":
    res = run(sys.argv[1], json.load(open(sys.argv[2])))
    print(json.dumps(res, indent=1))
    sys.exit(0 if all(v["pass_"] for v in res.values()) else 1)
