"""Mix: VO + foley events + bed (fixed -15 dB under VO, no ducking), then two-pass ffmpeg loudnorm to
-16 LUFS / TP -1.5. Writes a 48 kHz stereo wav."""
from __future__ import annotations
import json, os, subprocess, tempfile
import numpy as np
from . import foley, bed

SR = 48000


def _read(path):
    import soundfile as sf
    y, sr = sf.read(path, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(1)
    if sr != SR:
        idx = np.arange(0, len(y), sr / SR)
        y = np.interp(idx, np.arange(len(y)), y).astype(np.float32)
    return y


def rms_db(y):
    return 20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-9)


def loudnorm(inp: str, out: str, I=-16.0, TP=-1.5, LRA=11.0) -> dict:
    f1 = f"loudnorm=I={I}:TP={TP}:LRA={LRA}:print_format=json"
    p = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", inp, "-af", f1, "-f", "null", "-"], capture_output=True, text=True)
    js = json.loads(p.stderr[p.stderr.rindex("{"):p.stderr.rindex("}") + 1])
    f2 = (f"loudnorm=I={I}:TP={TP}:LRA={LRA}:measured_I={js['input_i']}:measured_TP={js['input_tp']}:"
          f"measured_LRA={js['input_lra']}:measured_thresh={js['input_thresh']}:offset={js['target_offset']}:linear=true")
    subprocess.check_call(["ffmpeg", "-y", "-loglevel", "error", "-i", inp, "-af", f2, "-ar", str(SR), "-ac", "2", out])
    return js


def mix(duration_s: float, out_wav: str, vo_wav: str | None = None, events=(), bed_db_under=15.0, seed=0) -> dict:
    import soundfile as sf
    n = int(duration_s * SR)
    vo = np.zeros(n, np.float32)
    if vo_wav and os.path.exists(vo_wav):
        y = _read(vo_wav)[:n]
        vo[:len(y)] = y
    fx = np.zeros(n, np.float32)
    for e in events:  # {"kind": "bubble", "t": 1.2, "gain_db": -12}
        s = foley.KINDS[e["kind"]](f'{e["kind"]}{e["t"]}')
        a = int(e["t"] * SR)
        s = s[: max(0, n - a)] * 10 ** (e.get("gain_db", -12) / 20)
        fx[a:a + len(s)] += s
    b = bed.pad(duration_s, seed=seed)[:n]
    ref = rms_db(vo[vo != 0]) if np.any(vo) else -20.0
    b *= 10 ** ((ref - bed_db_under - rms_db(b)) / 20)
    y = vo + fx + b
    y /= max(1.0, np.abs(y).max() / 0.9)
    with tempfile.TemporaryDirectory() as td:
        raw = os.path.join(td, "raw.wav")
        sf.write(raw, y, SR)
        js = loudnorm(raw, out_wav)
    return {"duration": duration_s, "measured": js}
