"""stage2d shot type: the v5 method (photoreal plate + driven cut-out elements, sRGB Pillow compositing, 2-D camera,
v5 grade) as generic data. See medvid/stage2d/stage.py for the element catalogue. Nothing here knows a topic."""
from __future__ import annotations
from typing import Any
import numpy as np
from pydantic import BaseModel, ConfigDict
from ..base import ShotPlugin
from ...stage2d.assets import Assets
from ...stage2d.stage import Stage


class Params(BaseModel):
    model_config = ConfigDict(extra="forbid")
    canvas: dict[str, Any] = {}          # base_size [w, h] plates are first resized to, scale F (canvas = base * F)
    sprites: dict[str, Any] = {}         # name -> {file | from_plate | blob | molecule, ops: [...]}
    atlases: dict[str, Any] = {}         # name -> {sprite, n, thumb}: rotation atlas for particles/cells
    tubes: dict[str, Any] = {}           # straight-axis tubes (walls, pinches, opening, mask)
    sims: dict[str, Any] = {}            # tube_cells / tunnel simulations (whole shot, deterministic)
    vars: dict[str, Any] = {}            # named expressions, evaluated in order each frame
    base: dict[str, Any]                 # plate | tube_warp | radial_open | plate_reveal | geodesic_reveal | band_warp
    elements: list[dict[str, Any]] = []  # canvas-space elements, drawn in order
    camera: dict[str, Any] = {}          # cx, cy, zoom, rot (expressions; canvas px)
    post: list[dict[str, Any]] = []      # screen-space elements after the camera
    grade: dict[str, Any] = {}           # per-shot grade overrides (e.g. sat)
    sentence: str | None = None


class Stage2D(ShotPlugin):
    name = "stage2d"
    version = "0.1.0"
    Params = Params
    camera_after = False
    srgb_out = True

    def setup(self):
        p = self.p
        cv = p.canvas or {}
        self.assets = Assets(self.base_dir, self.shot.assets, tuple(cv.get("base_size", (1376, 768))), float(cv.get("scale", 1.5)))
        s = self.shot
        self.clock = {"start_s": s.start_s or 0.0, "phase_s": s.phase_s or 0.0,
                      "span_s": s.span_s or s.duration_s, "frame0": s.frame0 or 0}
        self.look = {}
        self._stage = None

    def stage(self):
        if self._stage is None:
            self._stage = Stage(self.p.model_dump(), self.assets, self.size, self.fps, self.clock, self.look)
        return self._stage

    def frame_u8(self, k: int) -> np.ndarray:
        img = self.stage().frame(k)
        self.truth.append({"k": k})
        return img

    def frame(self, t: float) -> np.ndarray:  # linear float for callers that expect it (stills, tests)
        from ...core.plate import srgb_to_linear
        return srgb_to_linear(self.frame_u8(int(round(t * self.fps))).astype(np.float32) / 255.0)
