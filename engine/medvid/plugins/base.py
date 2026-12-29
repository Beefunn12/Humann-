"""Base class for shot plugins. A plugin returns a LINEAR-light frame for shot-local time t.
Camera, overlays, tone map, grain and encoding are applied by the engine, identically for every plugin."""
from __future__ import annotations
from typing import ClassVar
import numpy as np
from pydantic import BaseModel
from ..cas import seed_for


class ShotPlugin:
    name: ClassVar[str] = "base"
    version: ClassVar[str] = "0.1.0"
    Params: ClassVar[type[BaseModel]] = BaseModel
    camera_after: ClassVar[bool] = True  # engine applies the camera to the frame this plugin returns

    def __init__(self, shot, size: tuple[int, int], fps: int, base_dir: str = "."):
        self.shot, self.size, self.fps, self.base_dir = shot, size, fps, base_dir
        self.p = self.Params.model_validate(shot.params)
        self.seed = seed_for(shot.id)
        self.truth: list[dict] = []  # per-frame log of what was drawn (driver values, positions)
        self.setup()

    def setup(self) -> None: ...

    def driver(self, key: str, t: float, default: float = 0.0) -> float:
        from ..drivers import value
        d = self.shot.drivers.get(key)
        if d is None:
            return default
        if d.u0 is not None or d.u1 is not None:  # fractions of the shot (unresolved yaml, e.g. local stills)
            dur = self.shot.duration_s
            d = d.model_copy(update={"t0": (d.u0 if d.u0 is not None else d.t0 / dur) * dur,
                                     "t1": (d.u1 if d.u1 is not None else d.t1 / dur) * dur, "u0": None, "u1": None})
        return value(d, t)

    def frame(self, t: float) -> np.ndarray:  # linear RGB float32, overscanned or output size
        raise NotImplementedError

    def depth(self):
        return None
