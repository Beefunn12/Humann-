"""Plan: split shots into frame chunks, bin-pack into <= N shards, emit a GitHub Actions matrix.
Chunks are keyed by content hash so unchanged shots can be skipped (cache hit)."""
from __future__ import annotations
import json
from .cas import shot_key

COST = {"card": 0.3, "plate_push": 0.6, "radial_warp": 1.0, "rack_focus": 1.2, "cutaway_reveal": 1.2,
        "glow_signal": 1.0, "device_insert": 1.0, "particle_field": 1.5, "tube_flow": 1.5, "scene3d": 80.0}


def chunks(video, chunk_frames: int = 90):
    fps = video.target.fps
    out = []
    for order, s in enumerate(video.shots):
        n = int(round(s.duration_s * fps))
        for f0 in range(0, n, chunk_frames):
            f1 = min(f0 + chunk_frames, n)
            out.append({"order": order, "shot": s.id, "f0": f0, "f1": f1,
                        "cost": (f1 - f0) * COST.get(s.type, 1.0), "name": f"{order:03d}_{s.id}_{f0:05d}.mp4"})
    return out


def make_plan(video, max_shards: int = 20, chunk_frames: int = 90, base_dir: str = ".", skip_keys=()):
    keys = {s.id: shot_key(s, video.target, base_dir) for s in video.shots}
    todo = [c for c in chunks(video, chunk_frames) if keys[c["shot"]] not in set(skip_keys)]
    n = max(1, min(max_shards, len(todo)))
    bins = [{"shard": i, "tasks": [], "cost": 0.0} for i in range(n)]
    for c in sorted(todo, key=lambda c: -c["cost"]):  # longest-processing-time first
        b = min(bins, key=lambda b: b["cost"])
        b["tasks"].append(c)
        b["cost"] += c["cost"]
    matrix = {"include": [{"shard": b["shard"], "tasks": ",".join(f'{t["shot"]}:{t["f0"]}:{t["f1"]}:{t["name"]}'
                                                                  for t in b["tasks"])} for b in bins if b["tasks"]]}
    return {"keys": keys, "chunks": chunks(video, chunk_frames), "matrix": matrix}


def dump(plan: dict, path: str):
    with open(path, "w") as f:
        json.dump(plan, f, indent=1)
