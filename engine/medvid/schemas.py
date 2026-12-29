"""Pydantic schemas. Topic-agnostic: a shot names a plugin + params; plugins validate their own params."""
from __future__ import annotations
from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator


class Driver(BaseModel):
    """One numeric driver for one shape change (no image morphs, ever)."""
    curve: Literal["linear", "smoothstep", "ease_out", "hold"] = "smoothstep"
    start: float = 0.0  # value before t0
    end: float = 1.0    # value after t1
    t0: float = 0.0     # seconds, shot-local
    t1: float = 1.0
    # Optional timing that the prep step resolves into t0/t1 once the voice-over is measured:
    u0: float | None = None   # start as a fraction of the shot duration
    u1: float | None = None   # end as a fraction of the shot duration
    w0: str | None = None     # start on this spoken word of the shot's sentence (t1 = t0 + span)
    span: float | None = None # seconds, used with w0


class Camera(BaseModel):
    move: Literal["static", "push_in", "pull_out", "pan"] = "push_in"
    amount_pct: float = Field(10.0, ge=0, le=60)   # total zoom over the shot, constant log speed
    pan: tuple[float, float] = (0.0, 0.0)          # fraction of width/height over the shot
    parallax: float = Field(0.6, ge=0, le=2)       # depth parallax strength


class Overlay(BaseModel):
    type: Literal["label", "spotlight"] = "label"
    text: str = ""
    target: tuple[float, float] = (0.5, 0.5)   # normalised x,y of what the label points at
    anchor: tuple[float, float] = (0.7, 0.2)   # normalised x,y of the text box
    at: float = 0.3                             # seconds into the shot
    at_word: str | None = None                  # prep sets `at` to when this word is spoken in the shot
    target_layer: str | None = None             # layers2d: the leader follows this moving layer
    radius: float = 0.2                         # spotlight radius (fraction of height)


class Shot(BaseModel):
    id: str
    type: str
    duration_s: float = Field(..., gt=0, le=30)
    sentence: str | None = None   # VO sentence id this shot illustrates; prep sets duration_s from the voice
    assets: dict[str, str] = {}
    params: dict[str, Any] = {}
    drivers: dict[str, Driver] = {}
    camera: Camera = Camera()
    overlays: list[Overlay] = []
    grade: dict[str, Any] = {}
    # exact cut clock (set by prep): cut time, sub-frame offset of the first frame, cut-to-cut span, first video frame
    start_s: float | None = None
    phase_s: float | None = None
    span_s: float | None = None
    frame0: int | None = None

    @field_validator("id")
    @classmethod
    def _id_ok(cls, v: str) -> str:
        if not v.replace("_", "").replace("-", "").isalnum():
            raise ValueError("shot id must be alphanumeric/-/_")
        return v


class Target(BaseModel):
    fps: int = 30
    res: tuple[int, int] = (1920, 1080)
    loudness_lufs: float = -16.0
    true_peak_db: float = -1.5
    crf: int = 20            # final/chunk x264 quality (v5 used 20)


class Video(BaseModel):
    schema_: str = Field("medvid.video/1", alias="schema")
    slug: str
    title: str = ""
    topic_area: str = "science"
    target: Target = Target()
    shots: list[Shot]
    look: dict[str, Any] = {}
    gates: dict[str, Any] = {}   # e.g. {motion: strict}: hard animation rules in lint + QC motion gate

    @field_validator("shots")
    @classmethod
    def _unique(cls, v: list[Shot]) -> list[Shot]:
        ids = [s.id for s in v]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate shot ids")
        return v


def load_video(path: str) -> Video:
    import yaml
    with open(path) as f:
        return Video.model_validate(yaml.safe_load(f))
