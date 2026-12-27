"""Typewriter labels with a leader line, drawn with Pillow + Squada One (OFL)."""
from __future__ import annotations
import os
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "fonts", "SquadaOne-Regular.ttf")


@lru_cache(maxsize=8)
def font(px: int):
    return ImageFont.truetype(FONT, px)


def draw_label(img_srgb: np.ndarray, text: str, target, anchor, progress: float, cps_chars: int | None = None) -> np.ndarray:
    """progress in [0,1]: first 30% draws the leader, the rest types the text (uppercase)."""
    if progress <= 0 or not text:
        return img_srgb
    h, w = img_srgb.shape[:2]
    im = Image.fromarray((np.clip(img_srgb, 0, 1) * 255).astype(np.uint8))
    dr = ImageDraw.Draw(im)
    tx, ty = target[0] * w, target[1] * h
    ax, ay = anchor[0] * w, anchor[1] * h
    lp = min(progress / 0.3, 1.0)
    lw = max(2, h // 360)
    dr.ellipse([tx - 3 * lw, ty - 3 * lw, tx + 3 * lw, ty + 3 * lw], fill=(255, 255, 255))
    dr.line([tx, ty, tx + (ax - tx) * lp, ty + (ay - ty) * lp], fill=(255, 255, 255), width=lw)
    if progress > 0.3:
        txt = text.upper()
        n = cps_chars if cps_chars is not None else int(np.ceil(len(txt) * min((progress - 0.3) / 0.5, 1.0)))
        f = font(max(18, h // 18))
        sub = txt[:n]
        bbox = dr.textbbox((0, 0), txt, font=f)
        pad = h // 90
        x = ax if ax >= tx else ax - (bbox[2] - bbox[0])
        y = ay - (bbox[3] - bbox[1]) - pad
        dr.text((x + 2, y + 2), sub, font=f, fill=(0, 0, 0))
        dr.text((x, y), sub, font=f, fill=(255, 255, 255))
    return np.asarray(im).astype(np.float32) / 255.0


def spotlight(img_srgb: np.ndarray, center, radius: float, amount: float) -> np.ndarray:
    h, w = img_srgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.sqrt((xx / w - center[0]) ** 2 * (w / h) ** 2 + (yy / h - center[1]) ** 2)
    m = np.clip((r - radius) / (radius * 0.6), 0, 1)
    return img_srgb * (1 - 0.6 * amount * m[..., None])
