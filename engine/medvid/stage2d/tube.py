"""Straight-axis tube model for cut-away / side views of any vessel, duct, pipe or channel.
Axis coordinates (plate px): s along the axis from `origin`, n across it (+n = axis rotated +90 deg).
Each wall is a profile n(s): a piecewise-linear base plus `pinches` that pull it towards a value with a cosine
bump (a narrowing, a stone, a plaque, a valve). An opening radius R (balloon, stent, any expander) pushes both
walls out over `open.len` around a centre, never past `base + margin`. The plate is warped so the walls move
(one geometric driver, no morph), cells/particles stay inside the lumen, and anything can be placed on the axis."""
from __future__ import annotations
import math
import random
import numpy as np
import cv2


def bumpf(x, c, w):
    d = (x - c) / w
    return np.where(np.abs(d) < 1, 0.5 * (1 + np.cos(np.pi * np.clip(d, -1, 1))), 0.0)


class Profile:
    def __init__(self, spec: dict):
        b = spec.get("base", [[0, 0]])
        self.knots = [(float(s), float(v)) for s, v in b]
        self.extrap = bool(spec.get("extrapolate", False))
        self.pinches = spec.get("pinches", [])
        self.pinch_f32 = bool(spec.get("pinch_f32", False))
        self.shift = spec.get("shift")          # profile written in plate px, then shifted to the axis
        # animated pinches: any of to/c/w/amt may be an expression; `rest_amt` = the state the plate shows
        self.animated = any(isinstance(p.get(k), str) for p in self.pinches for k in ("to", "c", "w", "amt"))
        self._cur = None
        self._rest = [self._num(p, None, rest=True) for p in self.pinches] if self.animated else None

    @staticmethod
    def _num(p, evf, rest=False):
        def g(k, d):
            v = p.get(k, d)
            if rest and k == "amt":
                v = p.get("rest_amt", 0.0 if isinstance(p.get("amt"), str) else p.get("amt", 1.0))
            if isinstance(v, str):
                v = evf(v) if evf else float(p.get("rest_" + k, 0.0))
            return float(v)
        return {"to": g("to", 0.0), "c": g("c", 0.0), "w": g("w", 1.0), "amt": g("amt", 1.0)}

    def bind(self, evf):
        """Evaluate animated pinches for the current frame (no-op for static profiles)."""
        if self.animated:
            self._cur = [self._num(p, evf) for p in self.pinches]

    def _apply(self, s, pins):
        v = self.raw_base(s)
        ss = np.asarray(s, np.float32) if self.pinch_f32 else s
        for p in pins:
            v = v + (p["to"] - v) * bumpf(ss, p["c"], p["w"]) * p.get("amt", 1.0)
        return v + self.shift if self.shift is not None else v

    def rest(self, s):
        """Walls as drawn on the plate (animated pinches at rest_amt)."""
        return self._apply(s, self._rest) if self.animated else self(s)

    def base(self, s):
        v = self.raw_base(s)
        return v + self.shift if self.shift is not None else v

    def raw_base(self, s):
        """Piecewise-linear base (float32, like the v5 maths). Clamped at the ends unless `extrapolate`."""
        s32 = np.asarray(s, np.float32)
        k = self.knots
        if len(k) == 1:
            return np.full(s32.shape, k[0][1], np.float32)
        v = k[0][1]
        last = len(k) - 1
        for i in range(1, len(k)):
            (s0, v0), (s1, v1) = k[i - 1], k[i]
            u = (s32 - s0) / (s1 - s0)
            if not self.extrap:
                u = np.clip(u, 0, 1)
            elif last > 1:
                u = np.clip(u, -np.inf if i == 1 else 0, np.inf if i == last else 1)
            v = v + (v1 - v0) * u
        return v

    def __call__(self, s):
        if self.animated:
            return self._apply(s, self._cur if self._cur is not None else self._rest)
        v = self.raw_base(s)
        ss = np.asarray(s, np.float32) if self.pinch_f32 else s
        for p in self.pinches:
            v = v + (p["to"] - v) * bumpf(ss, p["c"], p["w"])
        return v + self.shift if self.shift is not None else v


class Tube:
    def __init__(self, spec: dict, F: float):
        self.F = F
        self.P0 = np.array(spec["origin"], float)
        u = np.array(spec.get("axis", [1.0, 0.0]), float)
        self.U = u
        self.NV = np.array([-u[1], u[0]])
        self.ang = math.degrees(math.atan2(u[1], u[0]))
        self.top, self.bot = Profile(spec["top"]), Profile(spec["bottom"])
        o = spec.get("open", {})
        self.open_len = float(o.get("len", 400))
        self.taper = float(o.get("taper", 45))
        self.pad = float(o.get("pad", 3))
        self.m_top, self.m_bot = float(o.get("margin_top", 4)), float(o.get("margin_bottom", 3))
        self.outer = float(spec.get("warp_outer", 150))
        m = spec.get("mask", {})
        self.mask_inset, self.mask_soft = float(m.get("inset", 1)), float(m.get("soft", 4))
        self.mask_s = m.get("s_range")
        self.mask_s_soft = float(m.get("s_soft", 10))
        self._grid = None
        self.animated = self.top.animated or self.bot.animated

    def bind(self, evf):
        self.top.bind(evf)
        self.bot.bind(evf)

    # ---- geometry ----
    def span(self, s, sc, L):
        return np.clip((L / 2 + self.taper - np.abs(s - sc)) / self.taper, 0, 1) ** 1.0

    def edges(self, s, R, sc):
        """Current lumen walls (top < 0 < bottom) with opening radius R centred at sc."""
        Rk = (R + self.pad) * self.span(s, sc, self.open_len) if R > 0 else 0 * s
        return (np.minimum(self.top(s), np.maximum(-Rk, self.top.base(s) + self.m_top)),
                np.maximum(self.bot(s), np.minimum(Rk, self.bot.base(s) - self.m_bot)))

    def to_xy(self, s, n):
        F, P0, U, NV = self.F, self.P0, self.U, self.NV
        return ((P0[0] + s * U[0] + n * NV[0]) * F, (P0[1] + s * U[1] + n * NV[1]) * F)

    def centre(self, s):
        t, b = self.top(np.array([s])), self.bot(np.array([s]))
        return float(((t + b) / 2)[0])

    def grid(self, CW, CH):
        if self._grid is None or self._grid[0] != (CW, CH):
            yy, xx = np.mgrid[0:CH, 0:CW].astype(np.float32)
            px, py = xx / self.F - self.P0[0], yy / self.F - self.P0[1]
            self._grid = ((CW, CH), px * self.U[0] + py * self.U[1], px * self.NV[0] + py * self.NV[1])
        return self._grid[1], self._grid[2]

    # ---- plate warp + lumen mask ----
    def warp(self, img: np.ndarray, R, sc):
        """Push the walls out to the opened lumen; tissue within `warp_outer` px is compressed, not torn."""
        if R <= 0 and not self.animated:
            return img
        CH, CW = img.shape[:2]
        S, N = self.grid(CW, CH)
        ntk, nbk = self.edges(S, R, sc)
        n0t, n0b = self.top.rest(S), self.bot.rest(S)   # == top/bot for static tubes
        OT = -self.outer
        top = np.where(N < ntk, OT + (N - OT) * (n0t - OT) / np.maximum(ntk - OT, 1e-3), N * n0t / np.minimum(ntk, -1e-3))
        bot = np.where(N > nbk, -OT + (N + OT) * (n0b + OT) / np.minimum(nbk + OT, -1e-3), N * n0b / np.maximum(nbk, 1e-3))
        N0 = np.where(N < 0, np.where(N > OT, top, N), np.where(N < -OT, bot, N))
        F, P0, U, NV = self.F, self.P0, self.U, self.NV
        mx = (P0[0] + S * U[0] + N0 * NV[0]) * F
        my = (P0[1] + S * U[1] + N0 * NV[1]) * F
        return cv2.remap(img, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    def mask(self, CW, CH, R, sc):
        S, N = self.grid(CW, CH)
        ntk, nbk = self.edges(S, R, sc)
        i, k = self.mask_inset, self.mask_soft
        m = np.clip((N - ntk - i) / k, 0, 1) * np.clip((nbk - i - N) / k, 0, 1)
        if self.mask_s:
            a, b = self.mask_s
            q = self.mask_s_soft
            m = m * np.clip((S - a) / q, 0, 1) * np.clip((b - S) / q, 0, 1)
        return m.astype(np.float32)


class TubeCells:
    """1-D flow of cells/particles along a tube: lanes, speed ~ 1/width (faster in a narrowing), queueing when
    the passable width ahead is too small, a device occupying the centre blocks/forces cells around it,
    wrap-around respawn. Deterministic from `seed`; the whole shot is simulated once (shard-order independent)."""

    def __init__(self, tube: Tube, n=70, seed=1, r=13.0, smax=1260, smin=-160, slen=1180, ride_len=None):
        rng = random.Random(seed)
        self.rw = random.Random(seed)  # respawn stream (separate, seeded identically)
        self.tube, self.r, self.smax, self.smin, self.slen = tube, r, smax, smin, slen
        self.ride_len = ride_len if ride_len is not None else tube.open_len
        self.c = [dict(s=rng.uniform(smin, smax), f=rng.uniform(0.05, 0.95), d=rng.random(), rot=rng.randrange(24),
                       ph=rng.uniform(0, 6.3), sp=rng.uniform(0.85, 1.15), sz=rng.uniform(0.85, 1.15)) for _ in range(n)]

    def step(self, flow, R, sc, dev_len, dev_on):
        E = self.tube.edges
        r = self.r
        cs = sorted(self.c, key=lambda c: -c["s"])
        for i, c in enumerate(cs):
            t, b = E(np.array([c["s"]]), R if dev_on else 0, sc)
            w = float((b - t)[0])
            narrow = max(0.0, min(1.0, (90 - w / 2) / 70))
            c["f"] += (0.5 - c["f"]) * 0.06 * narrow
            v = 3.2 * c["sp"] * flow * min(3.0, 180.0 / max(w, 40))
            ns = c["s"] + v
            t2, b2 = E(np.array([ns + r]), R if dev_on else 0, sc)
            w2 = float((b2 - t2)[0])
            if dev_on and abs(ns - sc) < dev_len / 2 + r:
                w2 = w2 - 2 * max(R, 16)
            if w2 < 2 * r * 0.75:
                ns = c["s"]
            for o in cs[:i]:
                if o["s"] > c["s"] and abs(o["f"] - c["f"]) * max(w, 40) < 2 * r * 0.9:
                    ns = min(ns, o["s"] - 2 * r * 0.8)
            c["s"] = max(c["s"], ns) if ns >= c["s"] else c["s"]
            c["ph"] += 0.05 * flow
            if c["s"] > self.smax:
                c["s"] -= (self.smax - self.smin)
                c["f"] = self.rw.uniform(0.05, 0.95)

    def draw(self, layer, R, sc, near: bool, dev_on, sprite_fn, paste):
        E, X, F = self.tube.edges, self.tube.to_xy, self.tube.F
        for c in self.c:
            if (c["d"] < 0.5) != near:
                continue
            s = c["s"]
            if s < -20 or s > self.slen + 30:
                continue
            t, b = E(np.array([s]), R if dev_on else 0, sc)
            t, b = float(t[0]), float(b[0])
            r = self.r * c["sz"]
            if dev_on and abs(s - sc) < self.ride_len / 2 + r and R > 0:
                if c["f"] < 0.5:
                    lo, hi = t + r * 1.05, -R - r * 0.9
                else:
                    lo, hi = R + r * 0.9, b - r * 1.05
                fr = (c["f"] * 2) % 1.0
            else:
                lo, hi = t + r * 1.05, b - r * 1.05
                fr = c["f"]
            n = (lo + hi) / 2 if hi < lo else lo + (hi - lo) * fr
            x, y = X(s, n)
            sz = 2 * r * F * (0.9 + 0.2 * c["d"])
            br = 0.72 + 0.28 * c["d"]
            paste(layer, sprite_fn(sz, c["rot"] + int(c["ph"] * 2), c["ph"], br), x, y)


class TunnelCells:
    """Point-of-view flight down a lumen: cells at depth z, perspective size/brightness, near-camera blur,
    respawn far away. The lumen radius at each depth comes from a function frac(z)."""

    def __init__(self, n=48, seed=3):
        rng = random.Random(seed)
        self.rw = random.Random(seed)
        self.c = [dict(a=rng.uniform(0, 6.283), r=rng.uniform(0.1, 1.0), z=rng.uniform(0.3, 7), rot=rng.randrange(24),
                       ph=rng.uniform(0, 6)) for _ in range(n)]

    def step(self, speed):
        for c in self.c:
            c["z"] -= speed
            c["ph"] += 0.03
            if c["z"] < 0.25:
                c["z"] += 6.8
                c["a"] = self.rw.uniform(0, 6.283)
                c["r"] = self.rw.uniform(0.1, 1.0)

    def draw(self, canvas, vp, R0, frac, cell, F, sprite_fn, paste):
        for c in sorted(self.c, key=lambda c: -c["z"]):
            rr = c["r"] * frac(c["z"])
            x = vp[0] + math.cos(c["a"]) * rr * R0 / c["z"]
            y = vp[1] + math.sin(c["a"]) * rr * R0 * 0.95 / c["z"]
            size = cell * F / c["z"]
            if size > 1100:
                continue
            br = max(0.25, min(1.0, 0.3 + 0.85 / (c["z"] ** 0.7)))
            bl = 0 if c["z"] > 0.9 else (0.9 - c["z"]) * 28
            paste(canvas, sprite_fn(size, c["rot"], c["ph"], br, bl), x, y)
