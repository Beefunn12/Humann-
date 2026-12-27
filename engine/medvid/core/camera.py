"""Depth-parallax camera with constant-speed logarithmic push (zoom rate is constant in log space,
so the move never eases; it is already moving at the cut)."""
import numpy as np
import cv2


def zoom_at(u: float, amount_pct: float, move: str) -> float:
    z1 = 1.0 + amount_pct / 100.0
    if move == "push_in":
        return float(np.exp(np.log(z1) * u))
    if move == "pull_out":
        return float(np.exp(np.log(z1) * (1 - u)))
    return 1.0


def camera_maps(h: int, w: int, out_size, u: float, cam, depth: np.ndarray | None):
    """Return remap grids (map_x, map_y) sampling the overscanned plate (h, w) into out_size at shot progress u."""
    ow, oh = out_size
    z = zoom_at(u, cam.amount_pct, cam.move)
    base = min(w / ow, h / oh) / z
    px, py = cam.pan[0] * (u - 0.5), cam.pan[1] * (u - 0.5)
    xs = (np.arange(ow, dtype=np.float32) - ow / 2) * base
    ys = (np.arange(oh, dtype=np.float32) - oh / 2) * base
    mx, my = np.meshgrid(xs, ys)
    cx, cy = w / 2 + px * w, h / 2 + py * h
    if depth is not None and cam.parallax > 0:
        d = cv2.resize(depth, (ow, oh), interpolation=cv2.INTER_LINEAR) - 0.5
        # near pixels scale and pan more than far ones -> parallax
        k = 1.0 + cam.parallax * 0.08 * d * (z - 1.0) / max(cam.amount_pct / 100.0, 1e-3)
        mx = mx / k - cam.parallax * 0.02 * d * px * w
        my = my / k - cam.parallax * 0.02 * d * py * h
    return (mx + cx).astype(np.float32), (my + cy).astype(np.float32)


def apply_camera(img: np.ndarray, out_size, u: float, cam, depth=None) -> np.ndarray:
    h, w = img.shape[:2]
    mx, my = camera_maps(h, w, out_size, u, cam, depth)
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def project_point(pt_norm, plate_hw, out_size, u: float, cam):
    """Plate-normalised point -> output-normalised point under the camera (parallax ignored), so labels
    stay pinned to what they point at while the camera moves."""
    h, w = plate_hw
    ow, oh = out_size
    z = zoom_at(u, cam.amount_pct, cam.move)
    base = min(w / ow, h / oh) / z
    cx, cy = w / 2 + cam.pan[0] * (u - 0.5) * w, h / 2 + cam.pan[1] * (u - 0.5) * h
    x = (pt_norm[0] * w - cx) / base + ow / 2
    y = (pt_norm[1] * h - cy) / base + oh / 2
    return x / ow, y / oh
