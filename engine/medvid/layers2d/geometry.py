"""Paths and tube coordinates. A tube is any elongated thing on a plate (vessel, nerve, duct, gut, airway,
root, cable): a centreline polyline plus a half-width. Every pixel gets (s, n): arc length along the line and
signed distance across it, which is what lets one driver bulge, squeeze or clip any tube on any plate."""
from __future__ import annotations
import numpy as np


class Polyline:
    def __init__(self, pts):
        self.p = np.asarray(pts, np.float64)
        if len(self.p) < 2:
            raise ValueError("a path needs at least 2 points")
        seg = np.diff(self.p, axis=0)
        self.seglen = np.linalg.norm(seg, axis=1)
        self.cum = np.concatenate([[0.0], np.cumsum(self.seglen)])
        self.length = float(self.cum[-1])
        self.dir = seg / np.maximum(self.seglen[:, None], 1e-9)

    def at(self, s: float):
        """Point and unit tangent at arc length s (extrapolates straight beyond both ends)."""
        i = int(np.clip(np.searchsorted(self.cum, s) - 1, 0, len(self.seglen) - 1))
        d = self.dir[i]
        return self.p[i] + d * (s - self.cum[i]), d

    def at_frac(self, u: float):
        return self.at(u * self.length)

    def coords(self, h: int, w: int, step: float = 1.0):
        """(s, n, nx, ny) arrays over an h x w grid of pixel centres scaled by `step`.
        n > 0 on the left of the travel direction (image coords: y down). End segments extend to infinity,
        so a tube that leaves the frame keeps valid coordinates out to the edge."""
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64) * step
        best = np.full((h, w), np.inf)
        S = np.zeros((h, w)); N = np.zeros((h, w)); NX = np.zeros((h, w)); NY = np.zeros((h, w))
        last = len(self.seglen) - 1
        for i in range(len(self.seglen)):
            a, d = self.p[i], self.dir[i]
            rx, ry = xx - a[0], yy - a[1]
            t = rx * d[0] + ry * d[1]
            lo = -np.inf if i == 0 else 0.0
            hi = np.inf if i == last else self.seglen[i]
            tc = np.clip(t, lo, hi)
            px, py = rx - tc * d[0], ry - tc * d[1]
            dist = np.hypot(px, py)
            upd = dist < best
            nrm = (-d[1], d[0])  # left normal in y-down coords
            sgn = np.sign(px * nrm[0] + py * nrm[1])
            best = np.where(upd, dist, best)
            S = np.where(upd, self.cum[i] + tc, S)
            N = np.where(upd, sgn * dist, N)
            NX = np.where(upd, nrm[0], NX)
            NY = np.where(upd, nrm[1], NY)
        return S.astype(np.float32), N.astype(np.float32), NX.astype(np.float32), NY.astype(np.float32)


def smoothstep(e0, e1, x):
    u = np.clip((np.asarray(x, np.float32) - e0) / (e1 - e0 + 1e-9), 0, 1)
    return u * u * (3 - 2 * u)


def heartbeat(t: float, bpm: float = 72.0) -> float:
    """Double pulse (lub-dub) in [0, ~1]: the v5 heartbeat the user liked."""
    ph = (t * bpm / 60.0) % 1.0
    return float(np.exp(-((ph - 0.05) / 0.04) ** 2) + 0.6 * np.exp(-((ph - 0.22) / 0.05) ** 2))
