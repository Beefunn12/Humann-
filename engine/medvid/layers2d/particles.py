"""Particle systems in closed form: each particle's state is a pure function of time t, so any frame renders
the same on any of the 20 machines with no simulation warm-up (shards start mid-shot).
  flow     : particles stream along a centreline inside a tube band (cells, urine, ions, food)
  converge : particles travel from a ring/edges onto a target as a driver goes 0->1 (crystals clumping,
             molecules binding, cells homing) and are absorbed on arrival
  burst    : debris thrown out from a point once a driver passes 0 (fragments, dust, spray)
Sprites: 'blob' (soft lit ball, colour), or any RGBA sprite (a layer, an asset)."""
from __future__ import annotations
import numpy as np
import cv2
from .geometry import Polyline
from .layers import place, over


def blob_sprite(size: int, color, seed: int = 0, gloss: float = 0.5) -> np.ndarray:
    s = max(int(size), 6)
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[-1:1:complex(s), -1:1:complex(s)].astype(np.float32)
    ang = np.arctan2(yy, xx)
    wob = sum(rng.uniform(0.02, 0.06) * np.sin(k * ang + rng.uniform(0, 6.28)) for k in (2, 3, 5))
    r = np.sqrt(xx ** 2 + yy ** 2) / (0.92 + wob)
    alpha = np.clip((1 - r) * s * 0.35, 0, 1)
    nz = np.sqrt(np.clip(1 - r ** 2, 0, 1))
    shade = np.clip(-0.45 * xx - 0.55 * yy + 0.7 * nz, 0, 1)
    spec = shade ** 30 * gloss
    rgb = np.array(color, np.float32)[None, None] * (0.3 + 0.8 * shade[..., None]) + spec[..., None]
    return np.dstack([rgb * alpha[..., None], alpha]).astype(np.float32)


class _Atlas:
    """Pre-scaled, pre-rotated copies of one sprite so per-frame cost is a lookup + paste."""

    def __init__(self, sprite: np.ndarray, base_px: float, n_rot: int = 16):
        self.src, self.base, self.n_rot = sprite, base_px, n_rot
        self.cache: dict = {}

    def get(self, px: float, rot_deg: float, blur: float = 0.0):
        q = max(4, int(round(px / 2)) * 2)
        r = int(round(rot_deg / (360 / self.n_rot))) % self.n_rot
        b = int(round(min(blur, 12)))
        key = (q, r, b)
        if key not in self.cache:
            h, w = self.src.shape[:2]
            k = q / max(h, w)
            spr = cv2.resize(self.src, (max(2, int(w * k)), max(2, int(h * k))), interpolation=cv2.INTER_AREA)
            if r:
                c = (spr.shape[1] / 2, spr.shape[0] / 2)
                M = cv2.getRotationMatrix2D(c, -r * 360 / self.n_rot, 1.0)
                spr = cv2.warpAffine(spr, M, (spr.shape[1], spr.shape[0]), flags=cv2.INTER_LINEAR,
                                     borderValue=(0, 0, 0, 0))
            if b:
                pad = 2 * b + 1
                spr = cv2.copyMakeBorder(spr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
                spr = cv2.GaussianBlur(spr, (0, 0), b * 0.8)
            self.cache[key] = spr
        return self.cache[key]


def _paste(dst, spr, cx, cy, opacity=1.0, mask=None):
    H, W = dst.shape[:2]
    h, w = spr.shape[:2]
    x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if X0 >= X1 or Y0 >= Y1:
        return
    over(dst, spr[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0], X0, Y0, opacity, mask)


class ParticleSystem:
    def __init__(self, spec: dict, sprite: np.ndarray, canvas_hw, seed: int, to_px):
        self.s, self.hw, self.to_px = spec, canvas_hw, to_px
        H = canvas_hw[0]
        self.size_px = float(spec.get("size", 0.02)) * H
        self.atlas = _Atlas(sprite, self.size_px)
        n = int(spec.get("count", 40))
        rng = np.random.default_rng(seed)
        self.n = n
        self.u0 = rng.random(n)                     # phase along path / start ordering
        self.lane = rng.uniform(-1, 1, n)           # across the band
        self.z = rng.uniform(*spec.get("depth", [0.3, 0.9]), n)  # 1 = near
        self.vs = rng.uniform(0.75, 1.25, n)
        self.sz = rng.uniform(0.7, 1.3, n)
        self.rot0 = rng.uniform(0, 360, n)
        self.spin = rng.uniform(-1, 1, n) * float(spec.get("spin_dps", 40))
        self.ang = rng.uniform(0, 2 * np.pi, n)
        self.rad = np.sqrt(rng.uniform(0, 1, n))
        self.delay = rng.uniform(0, float(spec.get("stagger", 0.5)), n)
        if spec.get("path"):
            self.poly = Polyline([to_px(p) for p in spec["path"]])
        self.focus = float(spec.get("focus", 0.7))
        self.dof = float(spec.get("dof", 6.0))

    def _sprite(self, i, px, rot):
        blur = self.dof * abs(self.z[i] - self.focus) * px / 60.0
        return self.atlas.get(px * (0.6 + 0.6 * self.z[i]), rot, blur)

    def draw(self, dst: np.ndarray, t: float, k: float, mask=None, depth=None, z_layer=None):
        kind = self.s.get("kind", "flow")
        H = self.hw[0]
        opac = float(self.s.get("opacity", 1.0))
        bright = 0.55 + 0.45 * self.z
        order = np.argsort(self.z)  # far first
        if kind == "flow":
            L = self.poly.length
            speed = float(self.s.get("speed", 0.15)) * L * k  # k = flow driver (1 = normal)
            half = float(self.s.get("half_width", 0.04)) * H
            for i in order:
                s = ((self.u0[i] * L + speed * self.vs[i] * t) % (L * 1.2)) - 0.1 * L
                p, d = self.poly.at(s)
                nrm = np.array([-d[1], d[0]])
                wob = 0.15 * np.sin(t * 1.7 + self.ang[i])
                q = p + nrm * half * np.clip(self.lane[i] + wob, -1, 1)
                spr = self._sprite(i, self.size_px * self.sz[i], self.rot0[i] + self.spin[i] * t)
                _paste(dst, spr * bright[i] if bright[i] < 0.999 else spr, q[0], q[1], opac, mask)
        elif kind == "converge":
            tgt = np.array(self.to_px(self.s.get("target", [0.5, 0.5])), np.float64)
            r0, r1 = [float(v) * H for v in self.s.get("from_radius", [0.25, 0.6])]
            for i in order:
                u = np.clip((k - self.delay[i]) / max(1e-3, 1 - float(self.s.get("stagger", 0.5))), 0, 1)
                if u >= 1:
                    continue  # absorbed
                e = u * u * (3 - 2 * u)
                start = tgt + (r0 + (r1 - r0) * self.rad[i]) * np.array([np.cos(self.ang[i]), np.sin(self.ang[i])])
                swirl = 0.6 * (1 - e)
                a = self.ang[i] + swirl * np.sign(self.lane[i])
                start = tgt + np.linalg.norm(start - tgt) * np.array([np.cos(a), np.sin(a)])
                q = start + (tgt - start) * e
                q = q + np.array([np.sin(t * 2.1 + self.ang[i]), np.cos(t * 1.7 + self.ang[i])]) * H * 0.004 * (1 - e)
                fade = float(np.clip((1 - u) / 0.12, 0, 1))  # waiting (u=0) = visible; absorbed as it arrives
                px = self.size_px * self.sz[i] * (1 - 0.5 * e)
                spr = self._sprite(i, px, self.rot0[i] + self.spin[i] * t)
                _paste(dst, spr * bright[i], q[0], q[1], opac * float(fade), mask)
        elif kind == "burst":
            if k <= 0:
                return
            c = np.array(self.to_px(self.s.get("center", [0.5, 0.5])), np.float64)
            reach = float(self.s.get("reach", 0.3)) * H
            for i in order:
                e = 1 - (1 - min(k, 1.0)) ** 2.2   # drag: fast then slowing
                rr = reach * self.vs[i] * (0.15 + 0.85 * self.rad[i]) * e
                q = c + rr * np.array([np.cos(self.ang[i]), np.sin(self.ang[i])])
                q[1] += float(self.s.get("gravity", 0.0)) * H * k * k
                fade = float(np.clip((1.0 - k) / 0.35, 0, 1)) if self.s.get("fade", True) else 1.0
                spr = self._sprite(i, self.size_px * self.sz[i], self.rot0[i] + self.spin[i] * t)
                _paste(dst, spr * bright[i], q[0], q[1], opac * fade, mask)
