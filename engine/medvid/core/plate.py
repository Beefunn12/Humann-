"""Plates (photoreal images) and their depth maps. Linear-light float32 throughout."""
from __future__ import annotations
import os
import numpy as np
import cv2


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055).astype(np.float32)


def load_plate(path: str, size: tuple[int, int], overscan: float = 1.15) -> np.ndarray:
    """Load an image as linear RGB float32, cover-cropped to size*overscan (room for camera moves)."""
    w, h = int(size[0] * overscan), int(size[1] * overscan)
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    s = max(w / img.shape[1], h / img.shape[0])
    img = cv2.resize(img, (int(np.ceil(img.shape[1] * s)), int(np.ceil(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
    y0, x0 = (img.shape[0] - h) // 2, (img.shape[1] - w) // 2
    return srgb_to_linear(img[y0:y0 + h, x0:x0 + w].astype(np.float32) / 255.0)


def load_depth(path: str | None, plate: np.ndarray) -> np.ndarray:
    """Depth in [0,1], 1 = near. Uses a precomputed depth PNG if given, else a cheap heuristic
    (blurred luminance + vertical gradient). Real depth comes from Depth Anything V2 Small in a CI job."""
    h, w = plate.shape[:2]
    if path and os.path.exists(path):
        d = cv2.imread(path, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        return cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)
    lum = plate @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    lum = cv2.GaussianBlur(lum, (0, 0), max(h, w) / 40)
    grad = np.linspace(0.2, 0.8, h, dtype=np.float32)[:, None]
    d = 0.5 * (lum - lum.min()) / (np.ptp(lum) + 1e-6) + 0.5 * grad
    return np.clip(d, 0, 1)


def resolve_asset(shot, key: str, base_dir: str) -> str | None:
    rel = shot.assets.get(key)
    if not rel:
        return None
    if rel.startswith("procedural:"):
        return rel
    return os.path.join(base_dir, rel)


def get_plate(shot, key: str, base_dir: str, size, seed: int) -> np.ndarray:
    from .procedural import make_plate
    ref = resolve_asset(shot, key, base_dir)
    if ref is None or ref.startswith("procedural:"):
        kind = (ref or "procedural:tissue").split(":", 1)[1]
        w, h = int(size[0] * 1.15), int(size[1] * 1.15)
        return make_plate(kind, w, h, seed)
    return load_plate(ref, size)
