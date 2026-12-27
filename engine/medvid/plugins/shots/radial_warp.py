"""radial_warp: one driver swells or shrinks a round region of the real plate (lens, pupil, airway, cyst,
balloon, tumour). Pixels move; nothing cross-fades."""
from pydantic import BaseModel
from .plate_push import PlatePush
from ...core.warps import radial_warp


class RadialWarp(PlatePush):
    name = "radial_warp"

    class Params(BaseModel):
        procedural: str = "eye"
        center: tuple[float, float] = (0.5, 0.5)
        radius_frac: float = 0.3   # of plate height

    def frame(self, t):
        s = self.driver("strength", t, 0.0)
        h, w = self.plate.shape[:2]
        self.truth.append({"t": round(t, 3), "strength": s})
        return radial_warp(self.plate, (self.p.center[0] * w, self.p.center[1] * h), self.p.radius_frac * h, s)
