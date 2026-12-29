"""Cutout layers: an RGBA sprite (premultiplied, linear light) placed by an affine transform each frame.
Shatter splits a layer into Voronoi fragments driven by one number (crack, then separate)."""
from __future__ import annotations
import numpy as np
import cv2


def to_premult_linear(rgba_u8: np.ndarray) -> np.ndarray:
    from ..core.plate import srgb_to_linear
    a = rgba_u8.astype(np.float32) / 255.0
    rgb = srgb_to_linear(a[..., :3])
    return np.dstack([rgb * a[..., 3:4], a[..., 3:4]]).astype(np.float32)


def trim(rgba: np.ndarray, pad: int = 4):
    """Crop to the alpha bounding box. Returns (sprite, (x0, y0)) offset of the crop in the source."""
    ys, xs = np.nonzero(rgba[..., 3] > 0.01)
    if len(xs) == 0:
        return rgba[:2, :2] * 0, (0, 0)
    x0, y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
    x1, y1 = min(rgba.shape[1], xs.max() + pad + 1), min(rgba.shape[0], ys.max() + pad + 1)
    return rgba[y0:y1, x0:x1].copy(), (x0, y0)


def place(sprite: np.ndarray, canvas_hw, cx: float, cy: float, scale: float = 1.0, rot_deg: float = 0.0,
          sx: float = 1.0, sy: float = 1.0):
    """Affine-warp `sprite` so its centre lands at (cx, cy) in a canvas of canvas_hw. Returns (patch, x0, y0)
    where patch is the warped RGBA covering only the destination bounding box (fast), or None if off-canvas."""
    H, W = canvas_hw
    h, w = sprite.shape[:2]
    if scale <= 1e-4:
        return None
    a = np.deg2rad(rot_deg)
    ca, sa = np.cos(a), np.sin(a)
    M = np.array([[ca * scale * sx, -sa * scale * sy, 0.0], [sa * scale * sx, ca * scale * sy, 0.0]])
    corners = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]]) @ M[:, :2].T
    x0 = int(np.floor(cx + corners[:, 0].min())) - 2
    y0 = int(np.floor(cy + corners[:, 1].min())) - 2
    x1 = int(np.ceil(cx + corners[:, 0].max())) + 2
    y1 = int(np.ceil(cy + corners[:, 1].max())) + 2
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if X0 >= X1 or Y0 >= Y1:
        return None
    # map sprite centre (w/2, h/2) to (cx - X0, cy - Y0)
    M[:, 2] = [cx - X0, cy - Y0]
    M[:, 2] -= M[:, :2] @ np.array([w / 2, h / 2])
    patch = cv2.warpAffine(sprite, M, (X1 - X0, Y1 - Y0), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    return patch, X0, Y0


def over(dst_rgb: np.ndarray, patch: np.ndarray, x0: int, y0: int, opacity: float = 1.0, mask=None):
    """Premultiplied 'over' of patch into dst (in place). Optional mask (canvas-size) multiplies alpha."""
    h, w = patch.shape[:2]
    p = patch
    if mask is not None:
        p = p * mask[y0:y0 + h, x0:x0 + w, None]
    if opacity < 0.999:
        p = p * opacity
    a = p[..., 3:4]
    region = dst_rgb[y0:y0 + h, x0:x0 + w]
    region *= (1 - a)
    region += p[..., :3]
    return p[..., 3]


class Shatter:
    """Voronoi fragments of one sprite. value(crack, apart) -> list of (fragment, dx, dy, rot)."""

    def __init__(self, sprite: np.ndarray, n: int = 12, seed: int = 0):
        rng = np.random.default_rng(seed)
        h, w = sprite.shape[:2]
        alpha = sprite[..., 3]
        ys, xs = np.nonzero(alpha > 0.3)
        idx = rng.choice(len(xs), size=min(n, len(xs)), replace=False)
        seeds = np.stack([xs[idx], ys[idx]], 1).astype(np.float32)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        # irregular cells: distance with a little noise so edges are not straight lines
        noise = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), max(2, w / 40)) * (w / 25)
        d = np.stack([(xx - sx) ** 2 + (yy - sy) ** 2 for sx, sy in seeds])
        lab = np.argmin(d + noise[None] * np.sqrt(d + 1), axis=0)
        edge = np.zeros((h, w), np.float32)
        edge[:, 1:] += lab[:, 1:] != lab[:, :-1]
        edge[1:, :] += lab[1:, :] != lab[:-1, :]
        lw = max(1, int(round(max(h, w) / 220)))  # crack width scales with the sprite
        e = cv2.dilate((edge > 0).astype(np.uint8), np.ones((2 * lw + 1, 2 * lw + 1), np.uint8)).astype(np.float32)
        self.crack_mask = np.clip(cv2.GaussianBlur(e, (0, 0), 0.6 * lw + 0.4) * 1.5, 0, 1) * (alpha > 0.2)
        c = np.array([w / 2, h / 2], np.float32)
        self.frags = []
        for i in range(len(seeds)):
            m = (lab == i).astype(np.float32)
            if (m * alpha).sum() < 4:
                continue
            fy, fx = np.nonzero(m * alpha > 0.05)
            fc = np.array([fx.mean(), fy.mean()], np.float32)
            frag = sprite * m[..., None]
            sub, (ox, oy) = trim(frag, pad=2)
            sub_c = np.array([ox + sub.shape[1] / 2, oy + sub.shape[0] / 2], np.float32)
            dirv = fc - c
            dirv = dirv / (np.linalg.norm(dirv) + 1e-6)
            self.frags.append({"img": sub, "off": sub_c - c, "dir": dirv, "speed": rng.uniform(0.6, 1.4),
                               "spin": rng.uniform(-1, 1), "drift": rng.uniform(-0.3, 0.3)})
        self.size = max(h, w)

    def cracked(self, sprite: np.ndarray, crack: float) -> np.ndarray:
        """Sprite with crack lines darkened (crack in [0,1]) before it separates."""
        if crack <= 0:
            return sprite
        k = (self.crack_mask * min(crack, 1.0))[..., None]
        out = sprite.copy()
        out[..., :3] *= (1 - 0.8 * k)
        # bright rim along each fracture, slightly offset (light catching the new faces)
        rim = np.roll(np.roll(k, -1, 0), -1, 1) - k
        out[..., :3] += np.clip(rim, 0, 1) * 0.35 * out[..., 3:4]
        return out

    def pieces(self, apart: float, spread: float = 1.2, spin_deg: float = 140.0):
        """Fragments with offsets (sprite px, before layer scale) for separation `apart` in [0,1]."""
        out = []
        for f in self.frags:
            k = apart * f["speed"]
            d = f["dir"] * (spread * self.size * 0.5 * k)
            perp = np.array([-f["dir"][1], f["dir"][0]]) * f["drift"] * self.size * 0.2 * k
            out.append((f["img"], float(f["off"][0] + d[0] + perp[0]), float(f["off"][1] + d[1] + perp[1]),
                        float(f["spin"] * spin_deg * k)))
        return out
