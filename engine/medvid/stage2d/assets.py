"""stage2d assets: plates (two-step LANCZOS to a base size, then canvas scale), sprites with prep ops
(despill, bbox, circle, ring alpha, crop, thumbnail, from-plate crops), rotation atlases for cells,
procedural blob and molecule sprites, and fonts. Everything is cached per process."""
from __future__ import annotations
import os
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFilter, ImageFont


def despill(im: Image.Image) -> Image.Image:
    """Kill green-screen spill and choke the matte edge by one pixel (soft)."""
    a = np.asarray(im).astype(np.float32)
    a[..., 1] = np.minimum(a[..., 1], np.maximum(a[..., 0], a[..., 2]) * 1.02)
    al = a[..., 3]
    al = cv2.erode(al, np.ones((3, 3), np.uint8))
    a[..., 3] = cv2.GaussianBlur(al, (3, 3), 0)
    return Image.fromarray(a.clip(0, 255).astype(np.uint8), "RGBA")


def circ(im: Image.Image, cx, cy, r) -> Image.Image:
    """Circular cut-out (soft 2 px edge), cropped to the circle's box."""
    m = Image.new("L", im.size, 0)
    ImageDraw.Draw(m).ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
    m = m.filter(ImageFilter.GaussianBlur(2))
    out = im.copy()
    out.putalpha(Image.fromarray(np.minimum(np.asarray(im.split()[3]), np.asarray(m))))
    return out.crop((int(cx - r), int(cy - r), int(cx + r), int(cy + r)))


def ring_alpha(im: Image.Image, cx, cy, r0, soft) -> Image.Image:
    """Make the inside of a ring transparent (alpha ramps from r0 to r0+soft)."""
    a = np.asarray(im).copy()
    yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    a[..., 3] = (a[..., 3] * np.clip((rr - r0) / soft, 0, 1)).astype(np.uint8)
    return Image.fromarray(a, "RGBA")


def soft_blob(size, col, seed) -> Image.Image:
    """Soft noisy puff (dye, smoke, fluid)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size - 0.5
    r = np.sqrt(xx * xx + yy * yy)
    noise = cv2.GaussianBlur(rng.random((size, size)).astype(np.float32), (0, 0), size / 10)
    noise = (noise - noise.min()) / (np.ptp(noise) + 1e-6)
    a = np.clip(1 - r * 2.1, 0, 1) ** 1.4 * (0.55 + 0.45 * noise)
    img = np.zeros((size, size, 4), np.uint8)
    img[..., 0], img[..., 1], img[..., 2] = col
    img[..., 3] = (a * 255).astype(np.uint8)
    return Image.fromarray(img, "RGBA")


def molecule(sz, body=(120, 185, 255), bond=(210, 230, 255)) -> Image.Image:
    """Small ball-and-stick molecule icon (drugs, ions, generic chemistry)."""
    im = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    c = sz / 2
    r = sz * 0.16
    for (ox, oy) in ((0, 0), (0.28, -0.12), (-0.2, -0.22), (0.05, 0.3)):
        x, y = c + ox * sz, c + oy * sz
        d.line([(c, c), (x, y)], fill=tuple(bond) + (220,), width=max(1, sz // 18))
    for (ox, oy, rr) in ((0, 0, 1.0), (0.28, -0.12, 0.8), (-0.2, -0.22, 0.8), (0.05, 0.3, 0.7)):
        x, y = c + ox * sz, c + oy * sz
        q = r * rr
        d.ellipse([x - q, y - q, x + q, y + q], fill=tuple(body) + (255,))
        d.ellipse([x - q * 0.5 - q * 0.2, y - q * 0.6, x - q * 0.1, y - q * 0.1], fill=(235, 245, 255, 220))
    return im


class Assets:
    """Per-shot view on a process-wide cache. `files` maps names to paths (shot.assets)."""
    _plates: dict = {}
    _sprites: dict = {}
    _fonts: dict = {}

    def __init__(self, base_dir: str, files: dict, base_size=(1376, 768), scale=1.5):
        self.base, self.files, self.base_size, self.F = base_dir, files, tuple(base_size), scale

    def path(self, name: str) -> str:
        return os.path.join(self.base, self.files.get(name, name))

    def plate(self, name: str) -> Image.Image:
        """RGB plate: LANCZOS to base_size, then LANCZOS to base_size * scale (the canvas)."""
        key = (self.path(name), self.base_size, self.F)
        if key not in self._plates:
            im = Image.open(key[0]).convert("RGB").resize(self.base_size, Image.LANCZOS)
            self._plates[key] = im.resize((int(self.base_size[0] * self.F), int(self.base_size[1] * self.F)),
                                          Image.LANCZOS)
        return self._plates[key]

    def sprite(self, name: str, spec: dict | None) -> Image.Image:
        key = (self.base, name, repr(spec), self.F)
        if key in self._sprites:
            return self._sprites[key]
        spec = spec or {}
        if spec.get("molecule"):
            im = molecule(int(spec["molecule"]), spec.get("body", (120, 185, 255)), spec.get("bond", (210, 230, 255)))
        elif spec.get("blob"):
            im = soft_blob(int(spec["blob"]), tuple(spec.get("color", (245, 248, 255))), int(spec.get("seed", 0)))
        elif spec.get("from_plate"):
            im = self.plate(spec["from_plate"])
        else:
            im = Image.open(self.path(spec.get("file", name))).convert("RGBA")
        for op in spec.get("ops", []):
            k, v = (op, None) if isinstance(op, str) else next(iter(op.items()))
            if k == "despill":
                im = despill(im)
            elif k == "bbox":
                im = im.crop(im.getbbox())
            elif k == "crop":  # [x0, y0, x1, y1]; numbers in canvas px may be given as expressions of F
                im = im.crop(tuple(int(_num(x, self.F)) for x in v))
            elif k == "rgba":
                im = im.convert("RGBA")
            elif k == "circle":  # [cx, cy, r] (strings may use w, h, F)
                env = {"w": im.width, "h": im.height, "F": self.F}
                im = circ(im, *[_num(x, self.F, env) for x in v])
            elif k == "ring_alpha":  # [cx, cy, r0, soft]
                im = ring_alpha(im, *v)
            elif k == "thumb":
                im = im.copy()
                im.thumbnail((int(v), int(v)))
            else:
                raise ValueError(f"unknown sprite op {k}")
        self._sprites[key] = im
        return im

    def atlas(self, name: str, spec: dict, n: int = 24, thumb: int = 200) -> list:
        """n rotations (360/n deg apart) of a thumbnail: cheap per-particle orientation."""
        key = ("atlas", self.base, name, repr(spec), n, thumb)
        if key not in self._sprites:
            b0 = self.sprite(name, spec).copy()
            b0.thumbnail((thumb, thumb))
            self._sprites[key] = [b0.rotate(i * 360 / n, resample=Image.BICUBIC, expand=True) for i in range(n)]
        return self._sprites[key]

    def font(self, spec: dict):
        key = (self.base, repr(spec))
        if key not in self._fonts:
            f = ImageFont.truetype(self.path(spec["file"]), int(spec.get("size", 58)))
            if spec.get("wght"):
                f.set_variation_by_axes([spec["wght"]])
            self._fonts[key] = f
        return self._fonts[key]


def _num(x, F, env=None):
    if isinstance(x, (int, float)):
        return x
    from .expr import ev
    return ev(x, {"F": F, **(env or {})})
