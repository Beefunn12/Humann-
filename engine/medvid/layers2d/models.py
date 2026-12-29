"""ONNX models used once per plate (never per frame): depth, saliency matte, inpainting.
All weights come from GitHub releases and are sha256-checked in the toolbox image (docker/toolbox/Dockerfile):
  depth   Depth Anything V2 Small   fabio-sim/Depth-Anything-ONNX v2.0.0      Apache-2.0
  matte   ISNet general-use, u2netp danielgatis/rembg v0.0.0 (xuebinqin/DIS)  Apache-2.0
  inpaint LaMa                      opencv/opencv_zoo inpainting_lama           Apache-2.0
Every function has a pure-OpenCV fallback so the engine still runs (lower quality) without the models."""
from __future__ import annotations
import os
from functools import lru_cache
import numpy as np
import cv2

MODELS = os.environ.get("MEDVID_MODELS", "/opt/models")
PATHS = {"depth": "depth/depth_anything_v2_vits.onnx", "matte": "matte/isnet-general-use.onnx",
         "matte_small": "matte/u2netp.onnx", "inpaint": "inpaint/inpainting_lama_2025jan.onnx"}
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def model_path(key: str) -> str | None:
    p = os.path.join(os.environ.get("MEDVID_MODELS", MODELS), PATHS[key])
    return p if os.path.exists(p) else None


@lru_cache(maxsize=4)
def session(key: str):
    p = model_path(key)
    if p is None:
        return None
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    ort.set_default_logger_severity(3)
    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, os.cpu_count() or 1)
    return ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])


def guided_filter(guide: np.ndarray, src: np.ndarray, r: int = 8, eps: float = 1e-3) -> np.ndarray:
    """Edge-aware smoothing (He et al.) with box filters, so parallax bends at real edges, not in noise."""
    g = guide.astype(np.float32)
    k = (2 * r + 1, 2 * r + 1)
    mg, ms = cv2.blur(g, k), cv2.blur(src, k)
    cov = cv2.blur(g * src, k) - mg * ms
    var = cv2.blur(g * g, k) - mg * mg
    a = cov / (var + eps)
    b = ms - a * mg
    return cv2.blur(a, k) * g + cv2.blur(b, k)


def depth_map(rgb: np.ndarray) -> np.ndarray:
    """Relative depth in [0,1], 1 = near, same size as rgb (uint8 RGB). Model: DA-V2 Small at 518 px."""
    h, w = rgb.shape[:2]
    s = session("depth")
    if s is None:  # fallback: blurred luminance + vertical ramp
        lum = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255, (0, 0), max(h, w) / 40)
        d = 0.5 * (lum - lum.min()) / (np.ptp(lum) + 1e-6) + 0.5 * np.linspace(0.2, 0.8, h, dtype=np.float32)[:, None]
        return np.clip(d, 0, 1).astype(np.float32)
    x = cv2.resize(rgb, (518, 518), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
    x = ((x - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
    d = s.run(None, {s.get_inputs()[0].name: x})[0].reshape(518, 518).astype(np.float32)
    d = cv2.resize(d, (w, h), interpolation=cv2.INTER_CUBIC)
    lo, hi = np.percentile(d, 1), np.percentile(d, 99)
    d = np.clip((d - lo) / (hi - lo + 1e-6), 0, 1)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    return np.clip(guided_filter(gray, d, r=max(4, w // 160)), 0, 1).astype(np.float32)


def matte(rgb: np.ndarray, roi=None, key: str = "matte") -> np.ndarray:
    """Soft alpha in [0,1] (full image size) of the salient object inside roi=(x0,y0,x1,y1) in pixels."""
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in (roi or (0, 0, w, h))]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    crop = rgb[y0:y1, x0:x1]
    alpha = np.zeros((h, w), np.float32)
    s = session(key) or session("matte_small")
    if s is None:  # fallback: GrabCut inside the box
        m = np.zeros(crop.shape[:2], np.uint8)
        bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        rect = (2, 2, crop.shape[1] - 4, crop.shape[0] - 4)
        cv2.grabCut(cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), m, rect, bg, fg, 5, cv2.GC_INIT_WITH_RECT)
        a = np.where((m == 1) | (m == 3), 1.0, 0.0).astype(np.float32)
        alpha[y0:y1, x0:x1] = cv2.GaussianBlur(a, (0, 0), 1.2)
        return alpha
    size = s.get_inputs()[0].shape[-1]
    size = size if isinstance(size, int) else 1024
    x = cv2.resize(crop, (size, size), interpolation=cv2.INTER_LANCZOS4).astype(np.float32)
    x = x / max(float(x.max()), 1e-6)
    std = np.ones(3, np.float32) if key == "matte" else STD  # ISNet (rembg 'dis') uses std 1
    x = ((x - MEAN) / std).transpose(2, 0, 1)[None].astype(np.float32)
    a = s.run(None, {s.get_inputs()[0].name: x})[0][0, 0].astype(np.float32)
    a = (a - a.min()) / (np.ptp(a) + 1e-6)
    alpha[y0:y1, x0:x1] = cv2.resize(a, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    return np.clip(alpha, 0, 1)


def inpaint(rgb: np.ndarray, mask: np.ndarray, grow: int = 9) -> np.ndarray:
    """Fill mask (>0.5 = hole) with plausible surroundings. LaMa runs at 512 px on a square crop around
    the hole (keeps detail); the result is pasted back with a feathered edge. Fallback: OpenCV Telea."""
    h, w = rgb.shape[:2]
    m = (mask > 0.5).astype(np.uint8)
    if not m.any():
        return rgb.copy()
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
    ys, xs = np.nonzero(m)
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    side = int(max(np.ptp(xs), np.ptp(ys)) * 2.2) + 32
    side = min(side, max(h, w))
    X0, Y0 = int(np.clip(cx - side / 2, 0, max(0, w - side))), int(np.clip(cy - side / 2, 0, max(0, h - side)))
    X1, Y1 = min(w, X0 + side), min(h, Y0 + side)
    crop, mc = rgb[Y0:Y1, X0:X1], m[Y0:Y1, X0:X1]
    s = session("inpaint")
    if s is None:
        filled = cv2.inpaint(cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), mc * 255, 7, cv2.INPAINT_TELEA)
        filled = cv2.cvtColor(filled, cv2.COLOR_BGR2RGB)
    else:
        img = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        mm = (cv2.resize(mc.astype(np.float32), (512, 512), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.float32)
        out = s.run(None, {"image": (img * (1 - mm[..., None])).transpose(2, 0, 1)[None].astype(np.float32),
                           "mask": mm[None, None]})[0][0].transpose(1, 2, 0)
        out = np.clip(out if out.max() > 1.5 else out * 255.0, 0, 255).astype(np.uint8)
        filled = cv2.resize(out, (X1 - X0, Y1 - Y0), interpolation=cv2.INTER_CUBIC)
    filled = harmonize(filled, crop, mc)
    feather = cv2.GaussianBlur(mc.astype(np.float32), (0, 0), max(2, grow / 2))[..., None]
    feather = np.maximum(feather, mc[..., None].astype(np.float32) * 0.999)
    res = rgb.copy()
    res[Y0:Y1, X0:X1] = (crop * (1 - feather) + filled * feather).astype(np.uint8)
    return res


def harmonize(filled: np.ndarray, src: np.ndarray, hole: np.ndarray, strength: float = 0.85) -> np.ndarray:
    """Pull the filled hole's colour statistics (Lab mean/std) toward the ring of real pixels around it.
    Inpainting models drift grey on large holes; this keeps the fill in the plate's palette."""
    band = cv2.dilate(hole, np.ones((41, 41), np.uint8)) - hole
    if band.sum() < 50 or hole.sum() < 10:
        return filled
    lf = cv2.cvtColor(filled, cv2.COLOR_RGB2LAB).astype(np.float32)
    ls = cv2.cvtColor(src, cv2.COLOR_RGB2LAB).astype(np.float32)
    hb, bb = hole > 0, band > 0
    out = lf.copy()
    for c in range(3):
        mu_h, sd_h = lf[..., c][hb].mean(), lf[..., c][hb].std() + 1e-3
        mu_b, sd_b = ls[..., c][bb].mean(), ls[..., c][bb].std() + 1e-3
        tgt = (lf[..., c] - mu_h) * (sd_b / sd_h) + mu_b
        out[..., c] = np.where(hb, lf[..., c] * (1 - strength) + tgt * strength, lf[..., c])
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def despill(rgba: np.ndarray) -> np.ndarray:
    """Remove green-screen spill and the 1-px fringe from a keyed sprite (uint8 RGBA)."""
    a = rgba.astype(np.float32)
    a[..., 1] = np.minimum(a[..., 1], np.maximum(a[..., 0], a[..., 2]) * 1.02)
    al = cv2.erode(a[..., 3], np.ones((3, 3), np.uint8))
    a[..., 3] = cv2.GaussianBlur(al, (3, 3), 0)
    return np.clip(a, 0, 255).astype(np.uint8)
