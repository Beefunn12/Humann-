"""Golden-frame tests: every built-in module renders the canary still deterministically, and its frame
statistics stay within tolerance of the committed golden values (tolerant across CPU architectures)."""
import json, os
import numpy as np
import pytest
from medvid.schemas import load_video
from medvid.render import render_still

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CANARY = os.path.join(ROOT, "videos", "canary", "video.yaml")
GOLD = os.path.join(os.path.dirname(__file__), "golden", "canary_stats.json")
V = load_video(CANARY)


def stats(img):
    small = img[::8, ::8]
    return [float(small.mean()), float(small.std()), *[float(c) for c in small.reshape(-1, 3).mean(0)]]


@pytest.mark.parametrize("shot", [s.id for s in V.shots])
def test_golden(shot):
    a = render_still(V, shot, 0.8, os.path.dirname(CANARY), scale=0.25)
    b = render_still(V, shot, 0.8, os.path.dirname(CANARY), scale=0.25)
    assert np.array_equal(a, b), "render must be deterministic"
    assert np.isfinite(a).all() and a.min() >= 0 and a.max() <= 1
    if os.environ.get("MEDVID_UPDATE_GOLDEN"):
        g = json.load(open(GOLD)) if os.path.exists(GOLD) else {}
        g[shot] = stats(a)
        json.dump(g, open(GOLD, "w"), indent=1)
        return
    g = json.load(open(GOLD))
    assert np.allclose(stats(a), g[shot], atol=0.02), f"{shot} drifted from golden"
