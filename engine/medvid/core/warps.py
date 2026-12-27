"""Geometric warps driven by ONE parameter each. They move real plate pixels; they never cross-fade images."""
import numpy as np
import cv2


def radial_warp(img: np.ndarray, center, radius_px: float, strength: float) -> np.ndarray:
    """Swell (strength>0) or shrink (<0) a round region. strength in [-1, 1] is the single driver."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = xx - center[0], yy - center[1]
    r = np.sqrt(dx * dx + dy * dy) + 1e-6
    rn = np.clip(r / radius_px, 0, 1)
    # source radius = r * (1 - s * falloff); falloff is 1 at centre, 0 at the edge -> continuous
    fall = (1 - rn ** 2) ** 2
    scale = 1 - 0.5 * strength * fall
    return cv2.remap(img, center[0] + dx * scale, center[1] + dy * scale, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def displace_warp(img: np.ndarray, center, radius_px: float, vec) -> np.ndarray:
    """Push the pixels around `center` by `vec` (pixels), smooth falloff. |vec| is the single driver."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((xx - center[0]) ** 2 + (yy - center[1]) ** 2) / (radius_px ** 2)
    fall = np.exp(-2.0 * r2).astype(np.float32)
    return cv2.remap(img, xx - vec[0] * fall, yy - vec[1] * fall, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
