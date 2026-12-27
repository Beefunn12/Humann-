import numpy as np
from medvid.schemas import Driver, Video
from medvid.drivers import value
from medvid.core.camera import zoom_at
from medvid.core.warps import radial_warp, displace_warp
from medvid.core.grade import pbr_neutral
from medvid.cas import seed_for, shot_key
from medvid.plan import make_plan
from medvid import registry

V = {"schema": "medvid.video/1", "slug": "t", "target": {"fps": 10, "res": [64, 36]},
     "shots": [{"id": "a", "type": "plate_push", "duration_s": 2.0}, {"id": "b", "type": "card", "duration_s": 1.0}]}


def test_driver_endpoints():
    d = Driver(curve="smoothstep", start=0.2, end=1.0, t0=1, t1=2)
    assert value(d, 0) == 0.2 and value(d, 3) == 1.0 and 0.2 < value(d, 1.5) < 1.0


def test_log_push_constant_rate():
    z = [np.log(zoom_at(u, 20, "push_in")) for u in np.linspace(0, 1, 11)]
    assert np.allclose(np.diff(z), np.diff(z)[0])  # constant speed in log space, no easing


def test_warps_identity_at_zero():
    img = np.random.default_rng(0).random((40, 60, 3)).astype(np.float32)
    assert np.allclose(radial_warp(img, (30, 20), 15, 0.0), img, atol=1e-5)
    assert np.allclose(displace_warp(img, (30, 20), 15, (0, 0)), img, atol=1e-5)


def test_pbr_neutral_bounds():
    x = np.linspace(0, 4, 300, dtype=np.float32)[:, None].repeat(3, 1)
    y = pbr_neutral(x)
    assert y.max() <= 1.0 + 1e-5 and np.all(np.diff(y[:, 0]) >= -1e-6)


def test_seed_and_key_deterministic():
    v = Video.model_validate(V)
    assert seed_for("a") == seed_for("a") != seed_for("b")
    assert shot_key(v.shots[0], v.target) == shot_key(v.shots[0], v.target)


def test_plan_covers_all_frames_once():
    v = Video.model_validate(V)
    p = make_plan(v, max_shards=20, chunk_frames=7)
    frames = sum(int(t.split(":")[2]) - int(t.split(":")[1]) for m in p["matrix"]["include"] for t in m["tasks"].split(","))
    assert frames == 30 and len(p["matrix"]["include"]) <= 20


def test_all_builtin_plugins_load():
    for name in registry.BUILTIN:
        assert registry.get(name).name == name
