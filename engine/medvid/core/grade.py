"""Look: Khronos PBR Neutral tone map, optional .cube LUT (applied by ffmpeg lut3d at encode), seeded grain."""
import numpy as np
import cv2


@np.errstate(divide="ignore", invalid="ignore")
def pbr_neutral(c: np.ndarray) -> np.ndarray:
    """Khronos PBR Neutral tone mapper (reference implementation, linear in / linear out)."""
    start, desat = 0.8 - 0.04, 0.15
    x = c.min(axis=-1, keepdims=True)
    offset = np.where(x < 0.08, x - 6.25 * x * x, 0.04)
    c = c - offset
    peak = c.max(axis=-1, keepdims=True)
    d = 1.0 - start
    new_peak = 1.0 - d * d / (peak + d - start)
    scaled = c * (new_peak / np.maximum(peak, 1e-6))
    g = 1.0 - 1.0 / (desat * (peak - new_peak) + 1.0)
    mapped = scaled * (1 - g) + new_peak * g
    return np.where(peak < start, c, mapped).astype(np.float32)


def grain(img_srgb: np.ndarray, sigma_8bit: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = rng.normal(0, sigma_8bit / 255.0, img_srgb.shape[:2]).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), 0.6)
    return np.clip(img_srgb + n[..., None], 0, 1)


def saturate(lin: np.ndarray, amount: float) -> np.ndarray:
    lum = lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    return np.clip(lum[..., None] + (lin - lum[..., None]) * amount, 0, None)


def bloom(lin: np.ndarray, amount: float) -> np.ndarray:
    if amount <= 0:
        return lin
    hi = np.clip(lin - 0.7, 0, None)
    return lin + amount * cv2.GaussianBlur(hi, (0, 0), lin.shape[0] / 60)
