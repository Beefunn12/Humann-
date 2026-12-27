"""cutaway_reveal: an outer layer (skin, shell, wall, casing) slides away along one axis to reveal the
inner plate (muscle, bone, lens, circuit). One driver `reveal` 0..1. The outer layer is moved, not faded."""
import numpy as np
import cv2
from pydantic import BaseModel
from ..base import ShotPlugin
from ...core.plate import get_plate, load_depth


class CutawayReveal(ShotPlugin):
    name = "cutaway_reveal"

    class Params(BaseModel):
        outer_procedural: str = "tissue"
        inner_procedural: str = "bone"
        direction: tuple[float, float] = (1.0, 0.0)  # slide direction of the outer layer
        edge_feather: float = 0.02
        rim: float = 0.35                              # bright cut edge (wet rim light)

    def setup(self):
        self.shot.assets.setdefault("outer", f"procedural:{self.p.outer_procedural}")
        self.shot.assets.setdefault("inner", f"procedural:{self.p.inner_procedural}")
        self.outer = get_plate(self.shot, "outer", self.base_dir, self.size, self.seed)
        self.inner = get_plate(self.shot, "inner", self.base_dir, self.size, self.seed + 1)
        self._depth = load_depth(None, self.inner)

    def depth(self):
        return self._depth

    def frame(self, t):
        r = self.driver("reveal", t, 0.0)
        h, w = self.outer.shape[:2]
        d = np.array(self.p.direction, np.float32)
        d /= np.linalg.norm(d) + 1e-9
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        proj = (xx / w - 0.5) * d[0] + (yy / h - 0.5) * d[1]          # -0.5..0.5 along the slide axis
        edge = 0.5 - r * 1.1                                            # cut edge moves across the frame
        f = max(self.p.edge_feather, 1e-3)
        m = np.clip((proj - edge) / f, 0, 1)[..., None]                 # 1 where the outer layer remains
        shift = r * 0.08
        M = np.float32([[1, 0, d[0] * shift * w], [0, 1, d[1] * shift * h]])
        outer = cv2.warpAffine(self.outer, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        shadow = 1 - 0.45 * np.clip(1 - np.abs(proj - edge - 0.03) / 0.05, 0, 1)[..., None] * (1 - m)
        rim = self.p.rim * np.clip(1 - np.abs(proj - edge) / (2 * f), 0, 1)[..., None]
        self.truth.append({"t": round(t, 3), "reveal": r, "edge": float(edge)})
        return self.inner * shadow * (1 - m) + outer * m + rim
