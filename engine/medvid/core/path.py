"""Polyline paths in normalised coords: arc-length parametrised, with normals, for flows and signals."""
import numpy as np


class Path:
    def __init__(self, pts, w: int, h: int, width_frac: float = 0.2, samples: int = 400):
        p = np.array(pts, np.float64) * [w, h]
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
        s = np.concatenate([[0], np.cumsum(seg)])
        u = np.linspace(0, s[-1], samples)
        self.xy = np.stack([np.interp(u, s, p[:, 0]), np.interp(u, s, p[:, 1])], 1)
        tan = np.gradient(self.xy, axis=0)
        tan /= np.linalg.norm(tan, axis=1, keepdims=True) + 1e-9
        self.normal = np.stack([-tan[:, 1], tan[:, 0]], 1)
        self.length, self.half_width = s[-1], width_frac * h / 2
        self.n = samples

    def at(self, u: float):
        i = int(np.clip(u, 0, 1) * (self.n - 1))
        return self.xy[i], self.normal[i]

    def point(self, u: float, v: float, width_scale: float = 1.0):
        """u in [0,1] along the path (may extend past the ends), v in [0,1] across it."""
        uu = u * 1.2 - 0.1  # start/finish off-frame so particles enter from the edge
        c, nrm = self.at(uu)
        if uu < 0 or uu > 1:
            c = c + (self.xy[-1] - self.xy[-2] if uu > 1 else self.xy[0] - self.xy[1]) * abs(uu - np.clip(uu, 0, 1)) * self.n
        off = (v - 0.5) * 2 * self.half_width * 0.8 * width_scale
        return c[0] + nrm[0] * off, c[1] + nrm[1] * off
