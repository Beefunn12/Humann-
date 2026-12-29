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
        if s.type == "layers2d":  # HARD RULE 2026-12-29: a still plate + camera push is NOT animation
            pr = s.params or {}
            moving = bool(pr.get("particles")) or any(
                isinstance(w.get("amount"), str) or w.get("type") in ("peristalsis", "pulse", "ripple")
                for w in pr.get("warps", []))
            for L in pr.get("layers", []):
                m = L.get("motion", {})
                if any(isinstance(m.get(k), str) for k in ("along", "scale", "rot")) or m.get("spin_dps") or \
                        m.get("pulse_amp") or m.get("wobble") or L.get("shatter"):
                    moving = True
            if not moving:
                errs.append(f"{s.id}: layers2d shot has no moving subject (needs a driven layer, warp or particles)")
            for name in [v for L in pr.get("layers", []) for v in (L.get("motion", {}) or {}).values() if isinstance(v, str)]:
                if name not in s.drivers and not str(name).startswith(("layer:",)) and name not in pr.get("tubes", {}):
                    errs.append(f"{s.id}: driver '{name}' is used but not defined")
        if s.type == "stage2d":  # same HARD RULE: something must move besides the camera
            pr = s.params or {}
            cam = " ".join(str(v) for v in (pr.get("camera") or {}).values())
            moving = bool(pr.get("elements")) or bool(pr.get("post")) or (pr.get("base") or {}).get("type", "plate") != "plate" \
                or "heartbeat" in cam
            if not moving:
                errs.append(f"{s.id}: stage2d shot has no moving subject (needs an element, a driven base or a pulse)")
        if s.duration_s > 5 and not s.drivers and not s.overlays and s.camera.move == "static":
            errs.append(f"{s.id}: >5 s with no event, driver or camera move (rule E2)")
    return errs
