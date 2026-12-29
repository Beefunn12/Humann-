"""Data-driven v5 sound design: cues from shot events, auto label ticks/heartbeat, no whooshes, loudness target."""
import json
import shutil
import subprocess
import numpy as np
import pytest
from medvid.audio import sound


def _resolved():
    return {"target": {"loudness_lufs": -16.0, "true_peak_db": -1.0}, "audio": {"sound": {"seed": 1}},
            "shots": [{"id": "a", "start_s": 0.0, "span_s": 4.0, "duration_s": 4.0,
                       "params": {"cues": [{"kind": "slide", "at": 0.5, "until": 2.0}, {"kind": "thump", "at": 2.5}],
                                  "elements": [{"type": "label", "text": "CLOT", "t0": 1.0}]}},
                      {"id": "b", "start_s": 4.0, "span_s": 4.0, "duration_s": 4.0,
                       "params": {"base": {"R": "3*heartbeat(gt)"}}}]}


def test_collect_cues_auto():
    c = sound.collect_cues(_resolved())
    kinds = [x["kind"] for x in c]
    assert kinds.count("ticks") == 1 and kinds.count("beat") == 1 and "slide" in kinds
    tick = next(x for x in c if x["kind"] == "ticks")
    assert tick["n"] == 4 and abs(tick["at"] - 1.0) < 1e-9
    beat = next(x for x in c if x["kind"] == "beat")
    assert beat["at"] == 4.0 and beat["until"] == 8.0


def test_whoosh_rejected():
    d = sound.Desk(1.0)
    with pytest.raises(ValueError):
        d.cue("whoosh", 0.2)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg needed")
def test_render_hits_loudness(tmp_path):
    pytest.importorskip("soundfile")
    out = tmp_path / "mix.wav"
    r = sound.render(_resolved(), str(tmp_path), str(out), 8.0)
    p = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(out), "-af", "ebur128=peak=true", "-f", "null", "-"],
                       capture_output=True, text=True).stderr
    I = float(p.rsplit("I:", 1)[1].split("LUFS")[0])
    tp = float(p.rsplit("Peak:", 1)[1].split("dBFS")[0])
    assert abs(I + 16) < 1.0 and tp <= -0.9, (I, tp)
    assert r["cues"] >= 4
