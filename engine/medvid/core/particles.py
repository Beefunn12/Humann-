"""Particle systems (cells, molecules, ions, bubbles). Sprites are shaded in code: round, lit, depth-blurred."""
from __future__ import annotations
import numpy as np
import cv2


def sprite(kind: str, size: int, color, seed: int = 0) -> np.ndarray:
    """RGBA float32 sprite. kinds: disc (biconcave cell), sphere, blob (irregular), ring."""
    s = max(int(size), 4)
    yy, xx = np.mgrid[-1:1:complex(s), -1:1:complex(s)].astype(np.float32)
    r = np.sqrt(xx ** 2 + yy ** 2)
    if kind == "blob":
        ang = np.arctan2(yy, xx)
        rng = np.random.default_rng(seed)
        wob = sum(rng.uniform(0.03, 0.08) * np.sin(k * ang + rng.uniform(0, 6.28)) for k in (2, 3, 5))
        r = r / (0.9 + wob)
    alpha = np.clip((1 - r) * s * 0.5, 0, 1)
    alpha[r > 0.999] = 0.0
    nz = np.sqrt(np.clip(1 - r ** 2, 0, 1))
    light = np.array([-0.45, -0.55, 0.70], np.float32)
    shade = np.clip(xx * light[0] + yy * light[1] + nz * light[2], 0, 1)
    if kind == "disc":  # biconcave dimple: darker centre, bright rim
        shade = shade * (0.55 + 0.45 * np.clip(np.abs(r - 0.15) * 1.6, 0, 1))
    if kind == "ring":
        alpha = alpha * np.clip(np.abs(r - 0.7) < 0.2, 0, 1)
    spec = np.clip(shade, 0, 1) ** 24 * 0.6
    rgb = np.array(color, np.float32)[None, None, :] * (0.25 + 0.85 * shade[..., None]) + spec[..., None]
    return np.dstack([rgb, alpha]).astype(np.float32)


def over(dst: np.ndarray, spr: np.ndarray, x: float, y: float, opacity: float = 1.0) -> None:
    """Alpha-composite spr (premult-free RGBA) onto dst at centre (x, y), in place, clipped."""
    h, w = dst.shape[:2]
    sh, sw = spr.shape[:2]
    x0, y0 = int(round(x - sw / 2)), int(round(y - sh / 2))
    ax0, ay0, ax1, ay1 = max(x0, 0), max(y0, 0), min(x0 + sw, w), min(y0 + sh, h)
    if ax0 >= ax1 or ay0 >= ay1:
        return
    s = spr[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0]
    a = s[..., 3:4] * opacity
    dst[ay0:ay1, ax0:ax1] = dst[ay0:ay1, ax0:ax1] * (1 - a) + s[..., :3] * a


class Field:
    """N particles with depth z in [0,1] (1 = near). Size, blur and speed scale with depth (parallax)."""

    def __init__(self, n: int, seed: int, w: int, h: int, kind="disc", color=(0.75, 0.05, 0.06),
                 size_frac=(0.04, 0.12), focus_z=0.55, velocity=(0.06, 0.0), tumble=True):
        rng = np.random.default_rng(seed)
        self.w, self.h, self.kind, self.color = w, h, kind, color
        self.x0, self.y0 = rng.random(n), rng.random(n)
        self.z = np.sort(rng.random(n))  # far first -> painter's order
        self.phase = rng.random(n) * 6.28
        self.size_frac, self.focus_z, self.vel, self.tumble = size_frac, focus_z, velocity, tumble
        self.seed = seed
        self._cache: dict = {}

    def _sprite(self, size: int, blur: int, squash: int, i: int):
        key = (size, blur, squash, i % 4)
        if key not in self._cache:
            sp = sprite(self.kind, size, self.color, self.seed + i % 4)
            if squash < 10:  # tumbling: elliptical squash, quantised
                sp = cv2.resize(sp, (size, max(4, size * squash // 10)), interpolation=cv2.INTER_AREA)
            if blur > 0:  # pad first so the blur never clips into a square edge
                pad = 3 * blur + 2
                sp = cv2.copyMakeBorder(sp, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
                sp = cv2.GaussianBlur(sp, (0, 0), blur)
            self._cache[key] = sp
        return self._cache[key]

    def draw(self, img: np.ndarray, t: float, speed_scale: float = 1.0, path=None) -> np.ndarray:
        """Draw at time t. If path(u, v) -> (x, y) is given, particles travel along it (u along, v across)."""
        h, w = img.shape[:2]
        lo, hi = self.size_frac
        for i in range(len(self.z)):
            z = self.z[i]
            par = 0.4 + 1.2 * z
            u = (self.x0[i] + self.vel[0] * par * t * speed_scale) % 1.0
            v = (self.y0[i] + self.vel[1] * par * t * speed_scale) % 1.0
            if path is not None:
                x, y = path(u, v)
            else:
                x, y = u * (w * 1.2) - 0.1 * w, v * (h * 1.2) - 0.1 * h
            size = int(h * (lo + (hi - lo) * z))
            blur = int(round(abs(z - self.focus_z) * 10))
            squash = 10 if not self.tumble else int(np.clip(6 + 4 * abs(np.sin(self.phase[i] + t * 1.3)), 3, 10))
            over(img, self._sprite(size, blur, squash, i), x, y)
        return img
