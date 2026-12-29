"""stage2d: generic v5-method elements. Synthetic assets only (built here), so CI needs no generated art.
Covers the expression language, the VO-segment timeline, the tube model (walls, opening, containment, queueing),
deterministic simulations (shard-order independence), geodesic reveal, and two rendered regression clips:
a balloon on a tube (balloon_thin_start + balloon_grows) and a heartbeat-driven tint + zoom (heartbeat)."""
import os
import cv2
import numpy as np
import pytest
import yaml
from medvid.stage2d.expr import ev, eval_vars, compile_expr
from medvid.stage2d.tube import Tube, TubeCells, TunnelCells
from medvid.prep import segment_timeline, resolve
from medvid.schemas import Video
from medvid.render import render_shot
from medvid import regress, registry

TUBE = {"origin": [20, 135], "axis": [1, 0],
        "top": {"base": [[0, -60]], "pinches": [{"c": 220, "w": 90, "to": -12}]},
        "bottom": {"base": [[0, 60]], "pinches": [{"c": 220, "w": 90, "to": 12}]},
        "open": {"len": 200, "taper": 30}, "warp_outer": 80, "mask": {"inset": 1, "soft": 3}}


def test_expr_values_and_vars():
    e = eval_vars({"pre": "lt < 0.5", "R": "0 if pre else lerp(16, 72, eio((lt - 0.5) / 2.1))"}, {"lt": 2.6, "T": 5})
    assert e["pre"] is False and abs(e["R"] - 72) < 1e-9
    assert ev("heartbeat(0.05 * 60 / 72)", {}) > 0.99
    assert ev(["1 + 1", 3], {}) == [2, 3]


@pytest.mark.parametrize("bad", ["__import__('os')", "(1).real", "open('x')", "[1, 2]", "'a'"])
def test_expr_rejects_code(bad):
    with pytest.raises(Exception):
        ev(bad, {})


def test_segment_timeline_frame_exact():
    durs = [1.0, 2.0, 1.5]
    tl = segment_timeline({"durs": durs, "texts": ["a,", "b.", "c."], "lead_in_s": 0.45}, 3, 30)
    assert sum(tl["count"]) == tl["frames"] == int(tl["end"] * 30)
    assert tl["first"][0] == 0 and tl["first"][1] == tl["count"][0] and tl["first"][2] == tl["count"][0] + tl["count"][1]
    assert abs(tl["starts"][1] - (0.45 + 1.0 + 0.10)) < 1e-9          # shorter gap after a comma
    assert abs(tl["cuts"][1] - (tl["starts"][1] - 2 / 30)) < 1e-9      # picture leads the word by 2 frames


def test_tube_opening_and_limits():
    tb = Tube(TUBE, 1.0)
    s = np.array([220.0])
    t0, b0 = tb.edges(s, 0, 220)
    t1, b1 = tb.edges(s, 40, 220)
    assert t0[0] > -13 and b0[0] < 13                    # narrowing
    assert t1[0] < t0[0] and b1[0] > b0[0]               # opened by R
    t2, b2 = tb.edges(s, 500, 220)
    assert t2[0] >= -60 + 4 - 1e-6 and b2[0] <= 60 - 3 + 1e-6  # never past the wall base (+margin)


def test_tube_cells_contained_and_queue_in_narrowing():
    tb = Tube(TUBE, 1.0)
    sim = TubeCells(tb, n=40, seed=3, r=8, smax=500, smin=-60, slen=440)
    for _ in range(200):
        sim.step(1.0, 0, 220, 0, False)
    pos = []
    sim.draw(None, 0, 220, False, False, lambda *a: None, lambda lay, s, x, y: pos.append((x, y)))
    sim.draw(None, 0, 220, True, False, lambda *a: None, lambda lay, s, x, y: pos.append((x, y)))
    assert pos
    for x, y in pos:
        t, b = tb.edges(np.array([x - 20]), 0, 220)
        assert t[0] - 1e-6 <= y - 135 <= b[0] + 1e-6        # inside the lumen
    sim2 = TubeCells(tb, n=40, seed=3, r=8, smax=500, smin=-60, slen=440)
    for _ in range(200):
        sim2.step(1.0, 0, 220, 0, False)
    assert [c["s"] for c in sim.c] == [c["s"] for c in sim2.c]  # deterministic


def test_tunnel_deterministic():
    a, b = TunnelCells(20, 5), TunnelCells(20, 5)
    for _ in range(50):
        a.step(0.05)
        b.step(0.05)
    assert [c["z"] for c in a.c] == [c["z"] for c in b.c]


# ---------------- rendered clips (synthetic plate + sprite) ----------------
def _assets(tmp):
    rng = np.random.default_rng(0)
    n = cv2.GaussianBlur(rng.random((270, 480)).astype(np.float32), (0, 0), 5)
    n = (n - n.min()) / np.ptp(n)
    tissue = np.dstack([0.15 + 0.1 * n, 0.12 + 0.1 * n, 0.55 + 0.35 * n])  # BGR: red tissue
    cv2.imwrite(os.path.join(tmp, "plate.png"), (tissue * 255).astype(np.uint8))
    spr = np.zeros((110, 460, 4), np.uint8)
    cv2.ellipse(spr, (230, 55), (220, 50), 0, 0, 360, (215, 212, 208, 255), -1)  # pale balloon
    cv2.imwrite(os.path.join(tmp, "balloon.png"), spr)
    cell = np.zeros((40, 40, 4), np.uint8)
    cv2.circle(cell, (20, 20), 18, (40, 30, 200, 255), -1)
    cv2.imwrite(os.path.join(tmp, "cell.png"), cell)


def _video(tmp, shot_params, dur=3.0):
    v = {"schema": "medvid.video/1", "slug": "t", "target": {"fps": 30, "res": [480, 270]},
         "look": {"stage_grade": {"grain": 0.5}},
         "shots": [{"id": "a", "type": "stage2d", "duration_s": dur,
                    "assets": {"plate": "plate.png", "balloon": "balloon.png", "cell": "cell.png"},
                    "params": {"canvas": {"base_size": [480, 270], "scale": 1.0}, **shot_params}}]}
    p = os.path.join(tmp, "video.yaml")
    yaml.safe_dump(v, open(p, "w"))
    res = resolve(yaml.safe_load(open(p)), None, base_dir=tmp)
    return Video.model_validate(res)


def test_balloon_thin_start_and_grows(tmp_path):
    tmp = str(tmp_path)
    _assets(tmp)
    v = _video(tmp, {
        "sprites": {"balloon": {"file": "balloon"}, "cell": {"file": "cell"}},
        "atlases": {"cells": {"sprite": "cell", "n": 8, "thumb": 40}},
        "tubes": {"t": TUBE},
        "sims": {"c": {"kind": "tube_cells", "tube": "t", "n": 20, "seed": 2, "r": 7, "smax": 480, "smin": -60, "slen": 440,
                       "R": "R", "sc": 220, "dev_len": 200, "dev_on": "R > 0", "warmup": 50}},
        "vars": {"R": "lerp(3, 55, eio((lt - 0.3) / 2.2))"},
        "base": {"type": "tube_warp", "plate": "plate", "tube": "t", "R": "R", "sc": 220},
        "elements": [
            {"type": "group", "mask": {"tube": "t", "R": "R", "sc": 220},
             "children": [{"type": "cells", "sim": "c", "near": False, "R": "R", "sc": 220, "dev_on": "R > 0"}]},
            {"type": "group", "children": [
                {"type": "tube_sprite", "tube": "t", "sprite": "balloon", "s": 220, "n": 0, "len": 190, "body_len": 460,
                 "height": "2*R", "body_h": 100, "min_body": 2, "alpha": 0.9}]}],
        "camera": {"cx": "CW/2", "cy": "CH/2", "zoom": 1.0}})
    out = os.path.join(tmp, "b.mp4")
    render_shot(v, "a", out, base_dir=tmp)
    r = regress.run(out, {"balloon": {"t0": 0.0, "t1": 2.95, "roi": [0.2, 0.2, 0.8, 0.8]}})
    assert r["balloon_thin_start"]["pass_"], r
    assert r["balloon_grows"]["pass_"], r


def test_heartbeat_tint_and_zoom(tmp_path):
    tmp = str(tmp_path)
    _assets(tmp)
    v = _video(tmp, {
        "base": {"type": "plate", "plate": "plate"},
        "elements": [{"type": "region_tint", "center": [240, 135], "radii": [180, 110],
                      "amount": "0.3 + 0.6 * heartbeat(gt)", "tint": [80, 28, 92]}],
        "camera": {"cx": "CW/2", "cy": "CH/2", "zoom": "1.02 * (1 + 0.01 * heartbeat(gt))"}}, dur=5.0)
    out = os.path.join(tmp, "h.mp4")
    render_shot(v, "a", out, base_dir=tmp)
    r = regress.run(out, {"heart": {"t0": 0.0, "t1": 4.9}})
    assert r["heartbeat"]["pass_"], r


def test_shard_order_independent(tmp_path):
    """A frame rendered by a fresh process-like plugin equals the same frame rendered after others (sims)."""
    tmp = str(tmp_path)
    _assets(tmp)
    params = {"sprites": {"cell": {"file": "cell"}}, "atlases": {"cells": {"sprite": "cell", "n": 8, "thumb": 40}},
              "sims": {"tn": {"kind": "tunnel", "n": 30, "seed": 4, "speed": 0.05}},
              "base": {"type": "plate", "plate": "plate"},
              "elements": [{"type": "tunnel", "sim": "tn", "vp": [240, 135], "R0": 200, "cell": 30, "frac": 0.8}],
              "camera": {"cx": "CW/2", "cy": "CH/2", "zoom": 1.0}}
    v = _video(tmp, params, dur=1.0)
    cls = registry.get("stage2d")
    p1 = cls(v.shots[0], (480, 270), 30, tmp)
    p1.look = dict(v.look)
    a = [p1.frame_u8(k) for k in (5, 20)]
    p2 = cls(v.shots[0], (480, 270), 30, tmp)
    p2.look = dict(v.look)
    b = p2.frame_u8(20)
    assert np.array_equal(a[1], b)


# ---- animated pinches (generic: clot/stenosis growth, valve closing) ----
def _pinch_tube(amt):
    from medvid.stage2d.tube import Tube
    return Tube({"origin": [0, 100], "axis": [1, 0],
                 "top": {"base": [[0, -60]]},
                 "bottom": {"base": [[0, 60]], "pinches": [{"c": 200, "w": 80, "to": 10, "amt": amt, "rest_amt": 0.0}]},
                 "mask": {"inset": 0, "soft": 1}}, 1.0)


def test_animated_pinch_static_equivalence_and_narrowing():
    import numpy as np
    from medvid.stage2d.tube import Tube
    static = Tube({"origin": [0, 100], "axis": [1, 0], "top": {"base": [[0, -60]]},
                   "bottom": {"base": [[0, 60]], "pinches": [{"c": 200, "w": 80, "to": 10}]}}, 1.0)
    assert not static.animated
    t = _pinch_tube("a")
    assert t.animated
    s = np.array([200.0])
    t.bind(lambda x: 0.0)
    assert abs(float(t.bot(s)[0]) - 60) < 1e-4          # amt 0 = open vein
    t.bind(lambda x: 1.0)
    assert abs(float(t.bot(s)[0]) - float(static.bot(s)[0])) < 1e-4   # amt 1 = static pinch
    t.bind(lambda x: 0.5)
    assert 10 < float(t.bot(s)[0]) < 60
    m0 = _pinch_tube("a"); m0.bind(lambda x: 0.0)
    m1 = _pinch_tube("a"); m1.bind(lambda x: 1.0)
    a0 = m0.mask(400, 200, 0, 0)[:, 200].sum()
    a1 = m1.mask(400, 200, 0, 0)[:, 200].sum()
    assert a1 < a0 - 30                                  # lumen at the pinch got narrower


def test_animated_pinch_warp_identity_at_rest_and_moves_wall():
    import numpy as np
    t = _pinch_tube("a")
    img = (np.random.default_rng(0).random((200, 400, 3)) * 255).astype(np.uint8)
    t.bind(lambda x: 0.0)
    assert np.abs(t.warp(img, 0, 0).astype(int) - img).max() <= 1    # rest state = plate untouched
    t.bind(lambda x: 1.0)
    out = t.warp(img, 0, 0)
    assert np.abs(out.astype(int) - img)[:, 200].mean() > 5         # wall pulled in at the pinch
    assert np.abs(out.astype(int) - img)[:, 10].max() <= 1          # far from the pinch nothing moves


def test_cells_stay_inside_animated_lumen():
    import numpy as np
    from medvid.stage2d.tube import TubeCells
    t = _pinch_tube("a")
    sim = TubeCells(t, n=40, seed=2, r=6, smax=400, smin=-20, slen=400)
    for k in range(200):
        t.bind(lambda x, k=k: min(1.0, k / 100))
        sim.step(1.0, 0, 0, 100, False)
    for c in sim.c:
        tt, bb = t.edges(np.array([c["s"]]), 0, 0)
        assert bb[0] - tt[0] > 0
