"""card: stat / chapter card. Big typed number or title over a blurred plate. Any topic."""
import numpy as np
import cv2
from PIL import Image, ImageDraw
from pydantic import BaseModel
from .plate_push import PlatePush
from ...core.labels import font


class Card(PlatePush):
    name = "card"

    class Params(BaseModel):
        procedural: str = "lab"
        title: str = "37 TRILLION"
        subtitle: str = "cells in your body"
        type_cps: float = 18.0
        dim: float = 0.35

    def setup(self):
        super().setup()
        self.plate = cv2.GaussianBlur(self.plate, (0, 0), self.plate.shape[0] / 50) * self.p.dim

    def frame(self, t):
        h, w = self.plate.shape[:2]
        n = int(t * self.p.type_cps)
        im = Image.new("L", (w, h), 0)
        d = ImageDraw.Draw(im)
        f1, f2 = font(h // 6), font(h // 16)
        title, sub = self.p.title[:n], self.p.subtitle[: max(0, n - len(self.p.title))]
        bb = d.textbbox((0, 0), self.p.title, font=f1)
        d.text(((w - (bb[2] - bb[0])) / 2, h * 0.36), title, font=f1, fill=255)
        bb2 = d.textbbox((0, 0), self.p.subtitle, font=f2)
        d.text(((w - (bb2[2] - bb2[0])) / 2, h * 0.58), sub, font=f2, fill=200)
        a = np.asarray(im, np.float32)[..., None] / 255.0
        return self.plate * (1 - a) + 0.85 * a
