# Humann- · medvid

**medvid** is an open-source, data-driven 2.5D explainer-video engine for science, medicine and the
human body. A video is a folder of YAML; shot types are plugins; rendering is deterministic, so the
same YAML always gives the same frames and it can be split across many machines.

```
videos/<slug>/video.yaml   ->  medvid lint | plan | render | join | qc   ->  <slug>.mp4
```

## Why
Explainers on very different topics (how a nerve signal travels, how a bone heals, what cataract
surgery does) reuse the same visual building blocks: a photoreal plate with a depth-parallax camera,
particles in depth, flow along a tube, a layer cut away, a tool sliding in, a focus pull, a swelling
region, a travelling glow, labels and cards. medvid makes each block a tested, topic-agnostic module.

## Built-in shot types (`medvid.shots` entry points)
| type | renders | driver (one number per shape change) |
|---|---|---|
| `plate_push` | any plate + depth parallax, constant-speed log push | camera |
| `particle_field` | cells, molecules, ions, bubbles in depth with DOF | `speed` |
| `tube_flow` | particles along any tube (vessel, airway, gut, nerve) | `narrow`, `speed` |
| `cutaway_reveal` | outer layer slides away to reveal the inner one | `reveal` |
| `device_insert` | rigid tool entering along one axis from the frame edge | `progress` |
| `rack_focus` | focus plane moving through depth | `focus` |
| `radial_warp` | region swells or shrinks (lens, pupil, airway, cyst) | `strength` |
| `glow_signal` | pulse of light travelling along a path | `progress` |
| `card` | typed stat / chapter card | — |

Overlays: `label` (typewriter + leader line, Squada One, OFL) and `spotlight`.
Look: linear light → saturation → bloom → Khronos PBR Neutral → sRGB → seeded grain.
Rules baked in: no image cross-fades or morphs (shapes change only through warps driven by one
parameter), seeds derived from shot ids, camera already moving at the cut.

Add a shot type from another package:
```toml
[project.entry-points."medvid.shots"]
my_shot = "my_pkg.shots:MyShot"   # subclass medvid.plugins.base.ShotPlugin
```

## Quick start
```bash
pip install -e engine[dev]
medvid lint videos/canary/video.yaml
medvid still videos/canary/video.yaml --shot c03_tube --t 0.8 --out tube.png
medvid plan videos/canary/video.yaml --shards 20 --out build/plan.json
pytest -q engine/tests
```

## GitHub Actions
- `ci.yml`: lint + unit + golden-frame tests.
- `render.yml` (manual): plan → up to 20 parallel shards (dynamic matrix) → audio (Kokoro TTS +
  procedural foley + code music bed + two-pass loudnorm to −16 LUFS) → join (`-c copy`, frame-count
  check) → auto-QC (blackdetect, freezedetect, scene cuts, EBU R128, optional VMAF) → prerelease.
- `bench.yml` (manual): runner setup time, per-frame cost of each module at 1080p, Mitsuba 3 vs
  LuxCore + OIDN for a test object, Kokoro speed.

## Licences
Engine: MIT. Font: Squada One (SIL OFL 1.1). Kokoro-82M weights Apache-2.0, fetched at run time from
the kokoro-onnx GitHub release and checked by SHA-256. FFmpeg: BtbN gpl static build, downloaded at
run time (not redistributed here). Procedural test plates are generated in code; the repository
contains no third-party video, frames or transcripts.

## Layered plates (`layers2d`, the "v5 method")
Photoreal plates and cutout sprites in, a finished video out. Every moving thing is driven by ONE number per frame:
plate warps (inflate, bulge/squeeze a tube, travelling squeeze waves, shock rings, heartbeat), layers sliding along
paths / growing / spinning / shattering, and closed-form particle systems (flow, converge, burst). `medvid prep`
runs once on GitHub: Kokoro voice with word timings (shot lengths and labels lock to words), Depth Anything V2 Small
depth per plate, ISNet matte to split a subject out of a plate, LaMa inpainting behind it, sprite clean-up.
Models are GitHub-hosted and sha256-pinned in `ghcr.io/beefunn12/humann-toolbox:v2` (see docker/toolbox/Dockerfile).
Example: `videos/kidney-stone/video.yaml`. Regression goldens for the liked v5 tricks (thin balloon inflating evenly,
heartbeat) run in CI (`engine/tests/test_layers2d.py`, `medvid/regress.py`).
