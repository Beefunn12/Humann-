"""Plan: split shots into frame chunks, bin-pack into <= N shards, emit a GitHub Actions matrix.
Chunks are keyed by content hash so unchanged shots can be skipped (cache hit)."""
from __future__ import annotations
import json
from .cas import shot_key

COST = {"card": 0.3, "plate_push": 0.6, "radial_warp": 1.0, "rack_focus": 1.2, "cutaway_reveal": 1.2,
        "glow_signal": 1.0, "device_insert": 1.0, "particle_field": 1.5, "tube_flow": 1.5, "scene3d": 80.0, "layers2d": 1.0, "stage2d": 1.0}


def shards_per_shot(video, max_shards: int) -> dict:
    """Split max_shards over the shots in proportion to their frame counts (largest remainder), >= 1 each."""
    fps = video.target.fps
    n = {s.id: int(round(s.duration_s * fps)) for s in video.shots}
    tot = sum(n.values())
    k = {i: max(1, int(max_shards * v / tot)) for i, v in n.items()}
    rem = sorted(n, key=lambda i: -(max_shards * n[i] / tot - int(max_shards * n[i] / tot)))
    j = 0
    while sum(k.values()) < max_shards and rem:
        k[rem[j % len(rem)]] += 1
        j += 1
    return {i: -(-n[i] // k[i]) for i in n}  # chunk size per shot


def chunks(video, chunk_frames: int = 90, per_shot: dict | None = None):
    fps = video.target.fps
    out = []
    for order, s in enumerate(video.shots):
        n = int(round(s.duration_s * fps))
        cf = (per_shot or {}).get(s.id, chunk_frames)
        for f0 in range(0, n, cf):
            f1 = min(f0 + cf, n)
            out.append({"order": order, "shot": s.id, "f0": f0, "f1": f1,
                        "cost": (f1 - f0) * COST.get(s.type, 1.0), "name": f"{order:03d}_{s.id}_{f0:05d}.mp4"})
    return out


def auto_chunk(video, max_shards: int) -> int:
    """Frames per chunk so the work spreads over all shards (rule: every render uses all 20 machines)."""
    import math
    fps = video.target.fps
    total = sum(int(round(s.duration_s * fps)) for s in video.shots)
    c = max(1, math.ceil(total / max_shards))
    while c > 1 and len(chunks(video, c)) < max_shards:  # shot boundaries make extra chunks; shrink until >= shards
        c -= 1
    return c


def make_plan(video, max_shards: int = 20, chunk_frames: int = 90, base_dir: str = ".", skip_keys=()):
    per_shot = None
    if chunk_frames <= 0:
        per_shot = shards_per_shot(video, max_shards) if len(video.shots) <= max_shards else None
        chunk_frames = auto_chunk(video, max_shards)
    keys = {s.id: shot_key(s, video.target, base_dir) for s in video.shots}
    allc = chunks(video, chunk_frames, per_shot)
    todo = [c for c in allc if keys[c["shot"]] not in set(skip_keys)]
    n = max(1, min(max_shards, len(todo)))
    bins = [{"shard": i, "tasks": [], "cost": 0.0} for i in range(n)]
    for c in sorted(todo, key=lambda c: -c["cost"]):  # longest-processing-time first
        b = min(bins, key=lambda b: b["cost"])
        b["tasks"].append(c)
        b["cost"] += c["cost"]
    matrix = {"include": [{"shard": b["shard"], "tasks": ",".join(f'{t["shot"]}:{t["f0"]}:{t["f1"]}:{t["name"]}'
                                                                  for t in b["tasks"])} for b in bins if b["tasks"]]}
    return {"keys": keys, "chunk_frames": per_shot or chunk_frames, "chunks": allc, "matrix": matrix}


def dump(plan: dict, path: str):
    with open(path, "w") as f:
        json.dump(plan, f, indent=1)
