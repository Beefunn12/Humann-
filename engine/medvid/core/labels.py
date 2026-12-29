"""Typewriter labels with a leader line (taste guide): the leader grows from the object in 0.25 s, then
yellow condensed caps (Squada One, OFL) with a soft glow type on at 28 characters/s. Prep starts each label
on its spoken word."""
from __future__ import annotations
import os
from functools import lru_cache
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

FONT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "fonts", "SquadaOne-Regular.ttf")
YELLOW = (246, 238, 94)
LEADER_S = 0.25
CPS = 28.0


@lru_cache(maxsize=8)
def font(px: int):
    return ImageFont.truetype(FONT, px)


def draw_label(img_srgb: np.ndarray, text: str, target, anchor, since: float, cps: float = CPS) -> np.ndarray:
    """since = seconds since the label started (negative = not yet)."""
    if since <= 0 or not text:
        return img_srgb
    h, w = img_srgb.shape[:2]
    txt = text.upper()
    lp = min(since / LEADER_S, 1.0)
    lp = 1 - (1 - lp) ** 3
    n = int(np.clip(np.ceil((since - LEADER_S) * cps), 0, len(txt))) if since > LEADER_S else 0
    tx, ty = target[0] * w, target[1] * h
    ax, ay = anchor[0] * w, anchor[1] * h
    lw = max(2, h // 300)
    f = font(max(18, int(h / 15)))
    lay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dr = ImageDraw.Draw(lay)
    dr.line([tx, ty, tx + (ax - tx) * lp, ty + (ay - ty) * lp], fill=(255, 255, 255, 235), width=lw)
    dr.ellipse([tx - 2.5 * lw, ty - 2.5 * lw, tx + 2.5 * lw, ty + 2.5 * lw], fill=(255, 255, 255, 240))
    glow = None
    if n > 0:
        bbox = dr.textbbox((0, 0), txt, font=f)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        pad = h // 90
        x = ax + pad if ax >= tx else ax - tw - pad
        y = ay - th / 2 - bbox[1]
        sub = txt[:n]
        g = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ImageDraw.Draw(g).text((x, y), sub, font=f, fill=YELLOW + (255,))
        glow = cv2.GaussianBlur(np.asarray(g).astype(np.float32) / 255.0, (0, 0), h / 120)
        dr.text((x + 2, y + 3), sub, font=f, fill=(40, 25, 0, 150))
        dr.text((x, y), sub, font=f, fill=YELLOW + (255,))
    out = np.clip(img_srgb, 0, 1).astype(np.float32)
    if glow is not None:
        out = out + glow[..., :3] * glow[..., 3:4] * 0.9
    L = np.asarray(lay).astype(np.float32) / 255.0
    out = out * (1 - L[..., 3:4]) + L[..., :3] * L[..., 3:4]
    return np.clip(out, 0, 1)


def spotlight(img_srgb: np.ndarray, center, radius: float, amount: float) -> np.ndarray:
    h, w = img_srgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.sqrt((xx / w - center[0]) ** 2 * (w / h) ** 2 + (yy / h - center[1]) ** 2)
    m = np.clip((r - radius) / (radius * 0.6), 0, 1)
    return img_srgb * (1 - 0.6 * amount * m[..., None])
