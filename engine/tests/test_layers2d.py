"""layers2d: unit tests (warps, paths, shatter, particles, prep timing) + golden + regression clips.
Synthetic plates only (built here, deterministic), so CI needs no generated art and no models."""
import json, os
import cv2
import numpy as np
import pytest
from medvid.layers2d.geometry import Polyline, heartbeat
from medvid.layers2d.warps import WarpField
from medvid.layers2d.layers import Shatter, place
from medvid.layers2d.particles import ParticleSystem, blob_sprite
from medvid.prep import resolve
from medvid.schemas import Video
from medvid.render import render_still, render_shot
from medvid import regress

GOLD = os.path.join(os.path.dirname(__file__), "golden", "layers2d_stats.json")


def tissue(h=270, w=480, seed=0):
    rng = np.random.default_rng(seed)
    n = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), 6)
    n = (n - n.min()) / np.ptp(n)
    img = np.dstack([0.55 + 0.35 * n, 0.12 + 0.12 * n, 0.15 + 0.1 * n])
    return (img * 255).astype(np.uint8)


def test_polyline_length_and_points():
    p = Polyline([(0, 0), (30, 40), (30, 100)])
    assert abs(p.length - 110) < 1e-9
    (x, y), d = p.at(50)
    assert abs(x - 30) < 1e-9 and abs(y - 40) < 1e-9 or abs(y - 40 - 0) < 1e-6
    assert np.allclose(p.at(-10)[0], (-6, -8))  # extrapolates


def test_warps_identity_at_zero():
    wf = WarpField(60, 80)
    wf.radial((40, 30), 20, 0.0)
    wf.tube_bulge("t", [(0, 30), (80, 30)], 40, 8, 6, 14, 0.0)
    assert not wf.active()


@pytest.mark.parametrize("amount", [0.9, -1.2])
def test_tube_bulge_never_folds(amount):
    wf = WarpField(120, 160, step=1)
    wf.tube_bulge("t", [(0, 60), (160, 60)], 80, 15, 10, 25, amount)
    mx, my = wf.maps()
    col = my[:, 80]
    assert np.all(np.diff(col) > -1e-4), "sample positions across the tube must stay ordered"


def test_radial_inflate_moves_outward():
    img = np.zeros((101, 101), np.float32)
    img[48:53, 48:53] = 1
    wf = WarpField(101, 101, step=1)
    wf.radial((50, 50), 40, 0.8)
    out = wf.apply(img)
    assert (out > 0.5).sum() > 4 * (img > 0.5).sum()


def test_shatter_conserves_alpha():
    spr = np.zeros((80, 80, 4), np.float32)
    cv2.circle(spr, (40, 40), 30, (0.5, 0.3, 0.1, 1.0), -1)
    sh = Shatter(spr, n=9, seed=3)
    tot = sum(f["img"][..., 3].sum() for f in sh.frags)
    assert abs(tot - spr[..., 3].sum()) / spr[..., 3].sum() < 0.02
    p0, p1 = sh.pieces(0.0), sh.pieces(1.0)
    d0 = np.mean([np.hypot(dx, dy) for _, dx, dy, _ in p0])
    d1 = np.mean([np.hypot(dx, dy) for _, dx, dy, _ in p1])
    assert d1 > d0 + 10


def test_place_offcanvas_is_none():
    spr = np.ones((10, 10, 4), np.float32)
    assert place(spr, (50, 50), -100, -100) is None
    patch, x0, y0 = place(spr, (50, 50), 25, 25, 2.0, 30)
    assert patch.shape[0] > 20 and x0 >= 0


def test_converge_absorbs_everything():
    dst = np.zeros((200, 300, 3), np.float32)
    ps = ParticleSystem({"kind": "converge", "count": 20, "size": 0.05, "target": [0.5, 0.5]},
                        blob_sprite(32, (1, 1, 1)), (200, 300), 1, lambda q: (q[0] * 300, q[1] * 200))
    ps.draw(dst, 1.0, 1.0)
    assert dst.max() == 0
    ps.draw(dst, 0.0, 0.0)
    assert dst.max() > 0


def test_heartbeat_period():
    v = np.array([heartbeat(t, 60) for t in np.arange(0, 3, 0.01)])
    assert abs(v[5] - v[105]) < 1e-6 and v.max() > 0.9


def test_resolve_durations_and_words():
    raw = {"schema": "medvid.video/1", "slug": "x", "shots": [
        {"id": "a", "type": "layers2d", "sentence": "v1", "duration_s": 1, "drivers": {"k": {"u0": 0.5, "u1": 1.0}},
         "overlays": [{"type": "label", "text": "T", "at_word": "tube"}]},
        {"id": "b", "type": "layers2d", "sentence": "v2", "duration_s": 1}],
        "audio": {"sfx": [{"kind": "click", "shot": "b", "word": "go"}]}}
    vo = {"sentences": [{"id": "v1", "text": "the tube", "start": 0.1, "end": 1.0,
                         "words": [{"w": "the", "start": 0.1, "end": 0.3}, {"w": "tube", "start": 0.4, "end": 1.0}]},
                        {"id": "v2", "text": "go", "start": 1.5, "end": 2.0, "words": [{"w": "go", "start": 1.5, "end": 2.0}]}]}
    r = resolve(raw, vo, cut_lead=0.25, tail_s=1.0)
    a, b = r["shots"]
    assert abs(a["duration_s"] - 1.25) < 1e-6 and abs(b["duration_s"] - (3.0 - 1.25)) < 1e-6
    assert abs(a["overlays"][0]["at"] - 0.35) < 1e-6
    assert a["drivers"]["k"]["t0"] == pytest.approx(0.625)
    assert r["audio"]["sfx"][0]["t"] == pytest.approx(1.5)
    Video.model_validate(r)


# ---------- synthetic clips: golden stats + regression of the v5 balloon and heartbeat ----------
def _video(tmp, shots):
    os.makedirs(os.path.join(tmp, "plates"), exist_ok=True)
    pl = tissue()
    cv2.ellipse(pl, (240, 135), (70, 7), 0, 0, 360, (215, 215, 220), -1)  # thin pale capsule (balloon)
    cv2.imwrite(os.path.join(tmp, "plates", "p.png"), cv2.cvtColor(pl, cv2.COLOR_RGB2BGR))
    spr = np.zeros((60, 60, 4), np.uint8)
    cv2.circle(spr, (30, 30), 24, (200, 160, 60, 255), -1)
    cv2.imwrite(os.path.join(tmp, "plates", "s.png"), cv2.cvtColor(spr, cv2.COLOR_RGBA2BGRA))
    return Video.model_validate({"schema": "medvid.video/1", "slug": "l2d", "target": {"fps": 30, "res": [480, 270]},
                                 "look": {"grain_sigma": 0}, "shots": shots})


SHOTS = [
    {"id": "inflate", "type": "layers2d", "duration_s": 2.0, "assets": {"plate": "plates/p.png"},
     "params": {"warps": [{"type": "radial", "center": [0.5, 0.5], "radius": 0.45, "amount": "infl"}]},
     "drivers": {"infl": {"curve": "smoothstep", "start": 0.0, "end": 0.85, "t0": 0.1, "t1": 1.8}},
     "camera": {"move": "static"}},
    {"id": "beat", "type": "layers2d", "duration_s": 4.0, "assets": {"plate": "plates/p.png"},
     "params": {"warps": [{"type": "pulse", "center": [0.5, 0.5], "radius": 0.6, "amount": 0.08, "bpm": 72}]},
     "camera": {"move": "static"}},
    {"id": "travel", "type": "layers2d", "duration_s": 2.0, "assets": {"plate": "plates/p.png"},
     "params": {"tubes": {"t": {"path": [[0, 0.5], [1, 0.5]], "half_width": 0.1, "window": [0.1, 0.9]}},
                "layers": [{"id": "s", "src": {"sprite": "plates/s.png", "height": 0.15}, "clip": "t",
                            "motion": {"tube": "t", "along": "go", "spin_dps": 30},
                            "shatter": {"n": 6, "crack": "c", "apart": "a"}}],
                "warps": [{"type": "bulge", "tube": "t", "follow": "s", "amount": 0.4}],
                "particles": [{"id": "f", "kind": "flow", "tube": "t", "count": 10, "size": 0.02, "clip": "t"}]},
     "drivers": {"go": {"start": 0.0, "end": 1.0, "t0": 0, "t1": 2}, "c": {"u0": 0.5, "u1": 0.7},
                 "a": {"u0": 0.7, "u1": 1.0}}},
]


def test_golden_and_deterministic(tmp_path):
    v = _video(str(tmp_path), SHOTS)
    stats = {}
    for s in v.shots:
        a = render_still(v, s.id, 1.5, str(tmp_path), 1.0)
        b = render_still(v, s.id, 1.5, str(tmp_path), 1.0)
        assert np.array_equal(a, b) and np.isfinite(a).all()
        small = a[::4, ::4]
        stats[s.id] = [float(small.mean()), float(small.std())]
    if os.environ.get("MEDVID_UPDATE_GOLDEN") or not os.path.exists(GOLD):
        json.dump(stats, open(GOLD, "w"), indent=1)
        return
    g = json.load(open(GOLD))
    for k, v2 in stats.items():
        assert np.allclose(v2, g[k], atol=0.02), f"{k} drifted from golden"


def test_regression_balloon_and_heartbeat(tmp_path):
    v = _video(str(tmp_path), SHOTS)
    pb, ph = str(tmp_path / "inflate.mp4"), str(tmp_path / "beat.mp4")
    render_shot(v, "inflate", pb, base_dir=str(tmp_path))
    render_shot(v, "beat", ph, base_dir=str(tmp_path))
    rb = regress.run(pb, {"balloon": {"t0": 0.0, "t1": 1.95, "roi": [0.3, 0.25, 0.7, 0.75]}})
    rh = regress.run(ph, {"heart": {"t0": 0.0, "t1": 3.9}})
    assert rb["balloon_thin_start"]["pass_"], rb
    assert rb["balloon_grows"]["pass_"], rb
    assert rh["heartbeat"]["pass_"], rh
