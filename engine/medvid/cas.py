"""Content-addressed cache keys: a shot re-renders only when something that affects its pixels changed."""
import hashlib, json, os
from . import __version__


def file_hash(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def shot_key(shot, target, base_dir: str = ".", env: str = "") -> str:
    payload = {"engine": __version__, "shot": shot.model_dump(mode="json"),
               "target": target.model_dump(mode="json"), "env": env, "assets": {}}
    for k, rel in sorted(shot.assets.items()):
        p = os.path.join(base_dir, rel)
        payload["assets"][k] = file_hash(p) if os.path.exists(p) else f"missing:{rel}"
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:20]


def seed_for(shot_id: str, salt: str = "") -> int:
    """Deterministic seed derived from the shot id."""
    return int(hashlib.sha256(f"{shot_id}:{salt}".encode()).hexdigest()[:8], 16)
