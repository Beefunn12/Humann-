"""device_insert: a rigid object (needle, probe, scope, implant, pill, drop) moves along ONE axis and
enters from the frame edge. `progress` 0..1 drives the tip position. Device art: RGBA asset or a shaded rod."""
import numpy as np
import cv2
from pydantic import BaseModel
from .plate_push import PlatePush
from ...core.particles import over


class DeviceInsert(PlatePush):
    name = "device_insert"

    class Params(BaseModel):
        procedural: str = "tissue"
        start: tuple[float, float] = (-0.1, 0.35)   # off-frame
        end: tuple[float, float] = (0.55, 0.5)      # tip position at progress = 1
        thickness_frac: float = 0.035
        length_frac: float = 1.2                    # rod length vs frame width
        color: tuple[float, float, float] = (0.75, 0.78, 0.82)
        tip: str = "bevel"                          # bevel | round

    def setup(self):
        super().setup()
        h, w = self.plate.shape[:2]
        self.w, self.h = w, h
        art = self.shot.assets.get("device")
        self.sprite = self._load_art(art) if art and not art.startswith("procedural:") else self._rod()

    def _load_art(self, rel):
        import os
        img = cv2.imread(os.path.join(self.base_dir, rel), cv2.IMREAD_UNCHANGED).astype(np.float32) / 255.0
        img[..., :3] = img[..., 2::-1][..., :3] ** 2.2
        return img

    def _rod(self):
        L, T = int(self.p.length_frac * self.w), max(6, int(self.p.thickness_frac * self.h))
        y = np.linspace(-1, 1, T, dtype=np.float32)[:, None]
        shade = np.sqrt(np.clip(1 - y ** 2, 0, 1))
        spec = np.clip(1 - np.abs(y + 0.45) / 0.18, 0, 1) ** 2
        rgb = np.array(self.p.color, np.float32) * (0.15 + 0.85 * shade[..., None]) + spec[..., None] * 0.9
        rgb = np.repeat(rgb, L, axis=1)
        a = np.ones((T, L), np.float32)
        x = np.arange(L, dtype=np.float32)[None, :]
        tipw = T * (2.5 if self.p.tip == "bevel" else 0.6)
        prof = np.clip((L - x) / tipw, 0, 1)                       # taper at the tip (right end)
        a *= (np.abs(y) <= prof).astype(np.float32)
        return np.dstack([rgb, cv2.GaussianBlur(a, (0, 0), 0.8)])

    def frame(self, t):
        pr = self.driver("progress", t, min(t / max(self.shot.duration_s * 0.8, 1e-3), 1.0))
        s, e = np.array(self.p.start) * [self.w, self.h], np.array(self.p.end) * [self.w, self.h]
        tip = s + (e - s) * pr
        ang = np.degrees(np.arctan2(e[1] - s[1], e[0] - s[0]))
        sp = self.sprite
        L = sp.shape[1]
        pad = int(np.hypot(*sp.shape[:2])) + 2
        canvas = np.zeros((pad, pad, 4), np.float32)
        y0, x0 = (pad - sp.shape[0]) // 2, (pad - L) // 2
        canvas[y0:y0 + sp.shape[0], x0:x0 + L] = sp
        M = cv2.getRotationMatrix2D((pad / 2, pad / 2), -ang, 1.0)
        rot = cv2.warpAffine(canvas, M, (pad, pad), flags=cv2.INTER_LINEAR)
        c = tip - np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))]) * (L / 2)  # sprite centre
        img = self.plate.copy()
        sh = rot.copy()
        sh[..., :3] = 0
        sh[..., 3] = cv2.GaussianBlur(sh[..., 3], (0, 0), self.h / 80) * 0.45       # contact shadow
        over(img, sh, c[0] + self.h * 0.012, c[1] + self.h * 0.02)
        over(img, rot, c[0], c[1])
        self.truth.append({"t": round(t, 3), "progress": pr, "tip": [float(tip[0]), float(tip[1])]})
        return img
