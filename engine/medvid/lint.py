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
        if s.type == "stage2d" and (video.gates or {}).get("motion") == "strict":
            errs += strict_motion(s)
        if s.duration_s > 5 and not s.drivers and not s.overlays and s.camera.move == "static":
            errs.append(f"{s.id}: >5 s with no event, driver or camera move (rule E2)")
    return errs


# ---------------- strict animation gate (user HARD RULE 2026-12-29 22:40) ----------------
# A stage2d shot must have >= 2 MOVING layers (labels, counters, spot, edge flash and a camera move do not count)
# and an event at least every 3 s (element start/visibility changes, label onsets, audio cues, animated pinches).
_MOVERS = {"cells", "tunnel", "tube_sprite", "tube_line", "drift", "flyby", "jet", "emit_pixels", "tube_fill",
           "path_stroke", "molecules"}
_MOVING_BASES = {"plate_reveal", "geodesic_reveal", "radial_open", "band_warp"}
_EVENT_KEYS = ("t0", "t_start", "visible", "at_word", "start")


def _is_expr(x):
    return isinstance(x, str) and any(k in x for k in ("lt", "gt", "T", "heartbeat"))


def _walk(els):
    for e in els or []:
        yield e
        yield from _walk(e.get("children") or e.get("elements"))


def strict_motion(s):
    pr = s.params or {}
    els = list(_walk(pr.get("elements"))) + list(_walk(pr.get("post")))
    movers = []
    for e in els:
        t = e.get("type")
        if t == "sprite" and not any(_is_expr(e.get(k)) for k in ("topleft", "center", "x", "y", "s", "scale", "radius")):
            continue
        if t in _MOVERS or (t == "sprite"):
            movers.append(t)
    b = pr.get("base") or {}
    if b.get("type") in _MOVING_BASES or (b.get("type") == "tube_warp" and _is_expr(b.get("R"))):
        movers.append("base:" + b.get("type"))
    for tb in (pr.get("tubes") or {}).values():
        for side in ("top", "bottom"):
            if any(isinstance(p.get(k), str) for p in (tb.get(side) or {}).get("pinches", []) for k in ("to", "c", "w", "amt")):
                movers.append("pinch")
    errs = []
    if len(movers) < 2:
        errs.append(f"{s.id}: strict motion: only {len(movers)} moving layer(s) {movers}; need >= 2 (camera/labels/tint don't count)")
    ev = sum(1 for e in els for k in _EVENT_KEYS if k in e) + len(pr.get("cues") or []) + movers.count("pinch")
    need = max(1, int(s.duration_s // 3))
    if ev < need:
        errs.append(f"{s.id}: strict motion: {ev} event(s) in {s.duration_s:.1f} s; need >= {need} (one every 3 s)")
    for c in pr.get("cues") or []:
        if str(c.get("kind", "")).startswith("whoosh"):
            errs.append(f"{s.id}: whoosh cues are banned (no whooshes on cuts)")
    return errs
