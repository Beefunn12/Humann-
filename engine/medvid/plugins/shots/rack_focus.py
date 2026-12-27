"""rack_focus: macro shot whose focus plane moves through depth (driver `focus`, 0 = far, 1 = near)."""
import numpy as np
import cv2
from pydantic import BaseModel
from .plate_push import PlatePush


class RackFocus(PlatePush):
    name = "rack_focus"

    class Params(BaseModel):
        procedural: str = "lab"
        max_blur_frac: float = 0.012
        levels: int = 5

    def setup(self):
        super().setup()
        h = self.plate.shape[0]
        self.stack = [self.plate] + [cv2.GaussianBlur(self.plate, (0, 0), h * self.p.max_blur_frac * k / (self.p.levels - 1))
                                     for k in range(1, self.p.levels)]

    def frame(self, t):
        f = self.driver("focus", t, 0.5)
        coc = np.clip(np.abs(self._depth - f) * 2, 0, 1) * (self.p.levels - 1)
        lo = np.floor(coc).astype(np.int32)
        a = (coc - lo)[..., None]
        out = np.zeros_like(self.plate)
        for k in range(self.p.levels):
            hi_k = np.minimum(k + 1, self.p.levels - 1)
            m_lo = (lo == k)[..., None]
            if m_lo.any():
                out += m_lo * (self.stack[k] * (1 - a) + self.stack[hi_k] * a)
        self.truth.append({"t": round(t, 3), "focus": f})
        return out
