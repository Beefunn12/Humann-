"""Warps of the real plate pixels, each driven by ONE number per frame (rule D1: no morphs, no cross-fades).
Each warp adds a backward displacement (where to sample from) on a half-resolution grid; the sum is
upsampled and applied with one cv2.remap. Every warp is the identity at amount 0 and is clamped so the
mapping never folds (unit-tested)."""
from __future__ import annotations
import numpy as np
import cv2
from .geometry import Polyline


def _h(u):
    """Bump used across a tube: h(u) = u (1-u^2)^2 for |u|<1. h'(0)=1, min h' = -0.8, so |amount*W/R| < 1 keeps
    the warp monotonic (no folded pixels)."""
    a = np.clip(np.abs(u), 0, 1)
    return np.sign(u) * a * (1 - a * a) ** 2


class WarpField:
    def __init__(self, h: int, w: int, step: int = 2):
        self.h, self.w, self.step = h, w, step
        self.gh, self.gw = (h + step - 1) // step, (w + step - 1) // step
        yy, xx = np.mgrid[0:self.gh, 0:self.gw].astype(np.float32)
        self.X, self.Y = xx * step, yy * step
        bx, by = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        self.BX, self.BY = bx, by
        self._tubes: dict[str, tuple] = {}
        self.reset()

    def reset(self):
        self.dx = np.zeros((self.gh, self.gw), np.float32)
        self.dy = np.zeros((self.gh, self.gw), np.float32)
        self.light = np.zeros((self.gh, self.gw), np.float32)

    # ----- tube coordinates (cached per tube) -----
    def tube(self, name: str, pts):
        if name not in self._tubes:
            poly = Polyline(pts)
            self._tubes[name] = (poly, *poly.coords(self.gh, self.gw, self.step))
        return self._tubes[name]

    # ----- warps -----
    def radial(self, center, radius: float, amount: float):
        """Inflate (amount>0) or deflate (<0) a round region: balloon, pupil, cyst, airway, bloom."""
        if abs(amount) < 1e-6:
            return
        amount = float(np.clip(amount, -0.95, 0.95))
        ddx, ddy = self.X - center[0], self.Y - center[1]
        u = np.sqrt(ddx * ddx + ddy * ddy) / max(radius, 1e-3)
        fall = np.clip(1 - u * u, 0, 1) ** 2
        k = -amount * fall  # sample from closer to the centre -> region swells
        self.dx += ddx * k
        self.dy += ddy * k

    def tube_bulge(self, name: str, pts, s0: float, sigma: float, half_width: float, reach: float, amount: float):
        """Push a tube's walls out (amount>0, e.g. around a passing object) or squeeze them in (<0) at arc
        length s0, gaussian along the tube with `sigma`. `reach` = how far across the tube the push extends."""
        if abs(amount) < 1e-6:
            return
        poly, S, N, NX, NY = self.tube(name, pts)
        lim = 0.95 * reach / max(half_width, 1e-6)
        amount = float(np.clip(amount, -lim / 0.8, lim))
        g = np.exp(-0.5 * ((S - s0) / max(sigma, 1e-3)) ** 2)
        disp = -amount * half_width * g * _h(N / reach)  # move n_src toward the axis -> walls bulge out
        self.dx += disp * NX
        self.dy += disp * NY

    def peristalsis(self, name: str, pts, t: float, speed: float, wavelength: float, sigma: float, half_width: float,
                    reach: float, amount: float, phase: float = 0.0, s_max: float | None = None):
        """Travelling squeeze waves along a tube (gut, ureter, oesophagus): constrictions at s = speed*t + k*wavelength."""
        if abs(amount) < 1e-6:
            return
        poly = self.tube(name, pts)[0]
        L = poly.length if s_max is None else s_max
        s = (phase + speed * t) % max(wavelength, 1e-3)
        while s < L + 3 * sigma:
            self.tube_bulge(name, pts, s, sigma, half_width, reach, -abs(amount))
            s += wavelength

    def ripple(self, center, t: float, starts, speed: float, r0: float, width: float, amount: float, glow: float = 0.06):
        """Rings that travel from radius r0 toward the centre (speed>0) or outward (speed<0): shock/sound/pressure
        waves. Each ring displaces pixels radially and adds a faint bright crest (refraction look)."""
        ddx, ddy = self.X - center[0], self.Y - center[1]
        r = np.sqrt(ddx * ddx + ddy * ddy) + 1e-3
        for t0 in starts:
            if t < t0:
                continue
            R = r0 - speed * (t - t0)
            if R < -width or (speed < 0 and R > 3 * r0):
                continue
            x = (r - R) / max(width, 1e-3)
            env = np.exp(-x * x)
            fade = float(np.clip(R / (0.25 * r0), 0, 1)) if speed > 0 else 1.0
            # fade in while the ring is still near its start radius (it enters from beyond the frame edge),
            # so large early rings never drag border pixels into streaks
            fade *= float(np.clip((r0 - R) / (0.35 * r0), 0, 1)) if speed > 0 else 1.0
            d = amount * width * np.sin(np.pi * x) * env * fade
            self.dx += ddx / r * d
            self.dy += ddy / r * d
            self.light += glow * env * fade

    def pulse(self, center, radius: float, beat: float, amount: float):
        """Heartbeat swell: radial inflate scaled by a heartbeat value (lub-dub) in [0,1]."""
        self.radial(center, radius, amount * beat)

    def displace(self, center, radius: float, vec):
        r2 = ((self.X - center[0]) ** 2 + (self.Y - center[1]) ** 2) / max(radius, 1e-3) ** 2
        fall = np.exp(-2.0 * r2)
        self.dx -= vec[0] * fall
        self.dy -= vec[1] * fall

    # ----- apply -----
    def active(self) -> bool:
        return bool(np.any(self.dx) or np.any(self.dy))

    def maps(self):
        dx = cv2.resize(self.dx, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        dy = cv2.resize(self.dy, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        return self.BX + dx, self.BY + dy

    def apply(self, img: np.ndarray, maps=None) -> np.ndarray:
        if maps is None:
            if not self.active():
                return img
            maps = self.maps()
        return cv2.remap(img, maps[0], maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    def light_map(self):
        if not np.any(self.light):
            return None
        return cv2.resize(self.light, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
