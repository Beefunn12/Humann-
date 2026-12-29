"""Plugin registry. Shot types are discovered through the `medvid.shots` entry point group, so an
out-of-tree package can add a shot type without touching the engine."""
from __future__ import annotations
from importlib import metadata, import_module

BUILTIN = {
    "plate_push": "medvid.plugins.shots.plate_push:PlatePush",
    "particle_field": "medvid.plugins.shots.particle_field:ParticleField",
    "tube_flow": "medvid.plugins.shots.tube_flow:TubeFlow",
    "cutaway_reveal": "medvid.plugins.shots.cutaway_reveal:CutawayReveal",
    "device_insert": "medvid.plugins.shots.device_insert:DeviceInsert",
    "rack_focus": "medvid.plugins.shots.rack_focus:RackFocus",
    "radial_warp": "medvid.plugins.shots.radial_warp:RadialWarp",
    "glow_signal": "medvid.plugins.shots.glow_signal:GlowSignal",
    "card": "medvid.plugins.shots.card:Card",
    "scene3d": "medvid.plugins.shots.scene3d:Scene3DShot",
    "layers2d": "medvid.plugins.shots.layers2d:Layers2D",
    "stage2d": "medvid.plugins.shots.stage2d:Stage2D",
}


def _load(spec: str):
    mod, _, attr = spec.partition(":")
    return getattr(import_module(mod), attr)


def available() -> dict[str, str]:
    found = dict(BUILTIN)
    try:
        for ep in metadata.entry_points(group="medvid.shots"):
            found[ep.name] = ep.value
    except Exception:  # pragma: no cover
        pass
    return found


def get(name: str):
    specs = available()
    if name not in specs:
        raise KeyError(f"unknown shot type '{name}'. Available: {sorted(specs)}")
    return _load(specs[name])
