"""tube_flow: particles flowing along ANY tube (vessel, airway, gut, nerve, ureter) traced on the plate.
The `narrow` driver (0..1) squeezes the flow at `narrow_at`, and particles speed up there (continuity)."""
import numpy as np
import cv2
from pydantic import BaseModel
from .plate_push import PlatePush
from ...core.particles import Field
from ...core.path import Path


class TubeFlow(PlatePush):
    name = "tube_flow"

    class Params(BaseModel):
        procedural: str = "tissue"
        path: list[tuple[float, float]] = [(-0.05, 0.55), (0.35, 0.45), (0.7, 0.55), (1.05, 0.48)]
        width_frac: float = 0.28
        draw_tube: bool = True                # shaded tube for test plates; off when the plate shows the tube
        tube_color: tuple[float, float, float] = (0.55, 0.12, 0.12)
        kind: str = "disc"
        color: tuple[float, float, float] = (0.75, 0.05, 0.06)
        count: int = 45
        size_frac: tuple[float, float] = (0.035, 0.09)
        speed: float = 0.12
        narrow_at: float = 0.55

    def setup(self):
        super().setup()
        h, w = self.plate.shape[:2]
        self.path = Path(self.p.path, w, h, self.p.width_frac)
        if self.p.draw_tube:
            self.plate = self._tube(self.plate)
        self.field = Field(self.p.count, self.seed, w, h, self.p.kind, self.p.color, self.p.size_frac,
                           0.6, (self.p.speed, 0.0))

    def _tube(self, img):
        h, w = img.shape[:2]
        mask = np.zeros((h, w), np.float32)
        pts = self.path.xy.astype(np.int32)
        cv2.polylines(mask, [pts], False, 1.0, int(self.path.half_width * 2), cv2.LINE_AA)
        dist = cv2.distanceTransform((mask > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
        r = np.clip(dist / (self.path.half_width + 1e-6), 0, 1)
        shade = np.sqrt(np.clip(r * (2 - r), 0, 1))  # round cross-section
        col = np.array(self.p.tube_color, np.float32)
        tube = col * (0.25 + 0.9 * shade[..., None]) + (shade ** 30)[..., None] * 0.25
        m = cv2.GaussianBlur(mask, (0, 0), 2)[..., None]
        return img * (1 - 0.85 * m) + tube * 0.85 * m

    def frame(self, t):
        narrow = self.driver("narrow", t, 0.0)

        def path_fn(u, v):
            k = np.exp(-((u * 1.2 - 0.1 - self.p.narrow_at) ** 2) / 0.006)
            return self.path.point(u, v, 1.0 - 0.7 * narrow * k)

        img = self.field.draw(self.plate.copy(), t, self.driver("speed", t, 1.0), path=path_fn)
        self.truth.append({"t": round(t, 3), "narrow": narrow})
        return img
