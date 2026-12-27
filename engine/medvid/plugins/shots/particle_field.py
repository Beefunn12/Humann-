"""particle_field: cells / molecules / virus / ions drifting in depth, with depth-of-field. Any topic."""
import cv2
from pydantic import BaseModel
from .plate_push import PlatePush
from ...core.particles import Field


class ParticleField(PlatePush):
    name = "particle_field"

    class Params(BaseModel):
        procedural: str = "tissue"
        kind: str = "disc"                    # disc | sphere | blob | ring
        color: tuple[float, float, float] = (0.75, 0.05, 0.06)
        count: int = 40
        size_frac: tuple[float, float] = (0.05, 0.16)
        velocity: tuple[float, float] = (0.05, 0.01)
        focus_z: float = 0.55
        background_blur: float = 6.0

    def setup(self):
        super().setup()
        if self.p.background_blur > 0:
            self.plate = cv2.GaussianBlur(self.plate, (0, 0), self.p.background_blur)
        h, w = self.plate.shape[:2]
        self.field = Field(self.p.count, self.seed, w, h, self.p.kind, self.p.color, self.p.size_frac,
                           self.p.focus_z, self.p.velocity)

    def frame(self, t):
        speed = self.driver("speed", t, 1.0)
        img = self.field.draw(self.plate.copy(), t, speed)
        self.truth.append({"t": round(t, 3), "speed": speed, "n": len(self.field.z)})
        return img
