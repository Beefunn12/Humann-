"""Lint a video: schema, known plugins, plugin params, overlay timing, no long event-free holds."""
from __future__ import annotations
from . import registry


def lint(video) -> list[str]:
    errs: list[str] = []
    for s in video.shots:
        try:
            cls = registry.get(s.type)
        except KeyError as e:
            errs.append(f"{s.id}: {e}")
            continue
        try:
            cls.Params.model_validate(s.params)
        except Exception as e:  # pydantic ValidationError
            errs.append(f"{s.id}: bad params: {e}".splitlines()[0])
        for d in s.drivers.values():
            if d.t1 > s.duration_s + 1e-6:
                errs.append(f"{s.id}: driver ends after the shot ({d.t1} > {s.duration_s})")
        for o in s.overlays:
            if o.at >= s.duration_s:
                errs.append(f"{s.id}: overlay '{o.text}' starts after the shot ends")
        if s.duration_s > 5 and not s.drivers and not s.overlays and s.camera.move == "static":
            errs.append(f"{s.id}: >5 s with no event, driver or camera move (rule E2)")
    return errs
