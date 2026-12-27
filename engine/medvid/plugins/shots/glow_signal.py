"""glow_signal: a travelling glow along a path (nerve impulse, electrical signal, drug spreading, light in
fibre). Driver `progress` 0..1 puts the pulse head on the path; a fading trail follows. Additive light."""
import numpy as np
import cv2
from pydantic import BaseModel
from .plate_push import PlatePush
from ...core.path import Path


class GlowSignal(PlatePush):
    name = "glow_signal"

    class Params(BaseModel):
        procedural: str = "nerve"
        path: list[tuple[float, float]] = [(0.0, 0.6), (0.3, 0.5), (0.6, 0.55), (1.0, 0.4)]
        color: tuple[float, float, float] = (0.4, 0.8, 1.6)   # linear, may exceed 1 (bloom)
        radius_frac: float = 0.03
        trail: float = 0.25                                    # trail length as fraction of the path
        jump_nodes: list[float] = []                           # if set, the pulse hops between these u values
        hop_fraction: float = 0.25                             # share of each hop spent travelling

    def setup(self):
        super().setup()
        h, w = self.plate.shape[:2]
        self.path = Path(self.p.path, w, h, 0.05)
        self.yy, self.xx = np.mgrid[0:h:4, 0:w:4].astype(np.float32)  # quarter-res glow, upsampled

    def frame(self, t):
        pr = self.driver("progress", t, (t / max(self.shot.duration_s, 1e-3)))
        if self.p.jump_nodes:  # saltatory: dwell at a node, then a fast hop to the next
            nodes = sorted(self.p.jump_nodes)
            k = min(int(pr * len(nodes)), len(nodes) - 1)
            f = pr * len(nodes) - k
            a, b = nodes[k], nodes[min(k + 1, len(nodes) - 1)]
            hop = np.clip((f - (1 - self.p.hop_fraction)) / self.p.hop_fraction, 0, 1)
            pr = a + (b - a) * hop
        h, w = self.plate.shape[:2]
        g = np.zeros(self.xx.shape, np.float32)
        r = self.p.radius_frac * h
        for k in range(12):
            u = pr - self.p.trail * k / 11
            if u < 0 or u > 1:
                continue
            (x, y), _ = self.path.at(u)
            g += (1 - k / 12) ** 2 * np.exp(-((self.xx - x) ** 2 + (self.yy - y) ** 2) / (2 * r * r))
        g = cv2.resize(g, (w, h), interpolation=cv2.INTER_LINEAR)
        self.truth.append({"t": round(t, 3), "progress": pr})
        return self.plate + g[..., None] * np.array(self.p.color, np.float32)
