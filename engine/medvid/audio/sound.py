"""Data-driven sound design (generic port of the v5 stent soundtrack, audio5.py) so the WHOLE soundtrack is made on
GitHub from video.yaml: a warm pad + piano-arp music bed with a short reverb, foley cues cued from shot events
(`params.cues` in shot time, or `at_word`), automatic label typing ticks and heartbeat thumps, Kokoro VO, ducking,
and a two-pass loudnorm to the target (default -16 LUFS, TP <= -1). By rule there are NO whooshes on cuts.

video.yaml:
  audio:
    vo: [...]                      # sentences -> Kokoro am_michael on GitHub (prep)
    sound: {music_gain: 0.5, sfx_gain: 0.75, duck_db: 4, auto: {label_ticks: true, heartbeat: true}, seed: 1}
  shot params.cues: [{kind: slide|inflate|click|puff|puffs|ticks|thump|beat|hiss|rush|shimmer|crack, at: 0.4,
                      until: 2.0, n: 8, rate: 26, gain: 0.07, every: 0.14}]
"""
from __future__ import annotations
import json
import os
import numpy as np

SR = 44100
KINDS = ("slide", "inflate", "click", "puff", "puffs", "ticks", "thump", "beat", "hiss", "rush", "shimmer", "crack")


class Desk:
    def __init__(self, dur: float, seed: int = 1):
        self.dur, self.N = dur, int(SR * dur)
        self.tt = np.arange(self.N) / SR
        rng = np.random.default_rng(seed)
        self.noise = rng.standard_normal(self.N)
        self.wh = self.band(250, 2200)
        self.low, self.hiss, self.mid = self.band(40, 380), self.band(2500, 9000), self.band(600, 3000)
        self.puffn = self.band(120, 900)
        self.sfx = np.zeros(self.N)

    def band(self, lo, hi, x=None):
        x = self.noise if x is None else x
        X = np.fft.rfft(x)
        fr = np.fft.rfftfreq(len(x), 1 / SR)
        X[(fr < lo) | (fr > hi)] = 0
        return np.fft.irfft(X, len(x))

    def env(self, start, a, sus, r):
        e = np.zeros(self.N)
        seg = np.concatenate([np.linspace(0, 1, max(1, int(a * SR))), np.ones(max(0, int(sus * SR))),
                              np.linspace(1, 0, max(1, int(r * SR)))])
        i0 = max(0, int(start * SR))
        i1 = min(self.N, i0 + len(seg))
        if i1 > i0:
            e[i0:i1] = seg[:i1 - i0]
        return e

    def hit(self, at, dur):
        i0 = max(0, int(at * SR))
        i1 = min(self.N, i0 + int(dur * SR))
        return i0, i1, np.arange(max(0, i1 - i0)) / SR

    # ---- music bed (v5: Am-F-C-G pad, sub, piano arps every 0.55 s, 4-tap reverb, long fades) ----
    def music(self, chord_len=4.4, chords=((57, 60, 64, 69), (53, 57, 60, 65), (48, 52, 55, 60), (55, 59, 62, 67))):
        nt = lambda m: 440 * 2 ** ((m - 69) / 12)
        mus, tt = np.zeros(self.N), self.tt
        for ci in range(int(self.dur / chord_len) + 1):
            ch, st = chords[ci % len(chords)], ci * chord_len
            e = self.env(max(0, st - 0.5), 1.0, chord_len - 0.5, 1.2)
            idx = e > 0
            for m in ch:
                f = nt(m - 12)
                mus[idx] += 0.045 * e[idx] * (np.sin(2 * np.pi * f * tt[idx]) + 0.5 * np.sin(2 * np.pi * f * 1.004 * tt[idx] + 1)
                                              + 0.2 * np.sin(4 * np.pi * f * tt[idx]))
            f = nt(ch[0] - 24)
            mus[idx] += 0.05 * e[idx] * np.sin(2 * np.pi * f * tt[idx])
            for k, m in enumerate([ch[0], ch[2], ch[1], ch[3], ch[2], ch[1], ch[3], ch[2]]):
                i0, i1, x = self.hit(st + k * 0.55, 1.6)
                if i1 <= i0:
                    continue
                f = nt(m + 12)
                mus[i0:i1] += 0.05 * np.exp(-x * 3.2) * (np.sin(2 * np.pi * f * x) + 0.3 * np.sin(4 * np.pi * f * x)) * np.minimum(1, x * 200)
        rev = mus.copy()
        for dly, g in ((0.113, 0.35), (0.271, 0.28), (0.397, 0.22), (0.53, 0.16)):
            d = int(dly * SR)
            rev[d:] += g * mus[:-d]
        return rev * self.env(0, 1.2, self.dur - 3.4, 2.2)

    # ---- foley (v5 laws) ----
    def cue(self, kind, at, until=None, n=8, rate=26.0, gain=None, every=0.14):
        until = at + 1.0 if until is None else until
        span = max(0.05, until - at)
        g = gain
        if kind == "slide":
            self.sfx += (g or 0.07) * self.hiss * self.env(at, 0.2, max(0, span - 0.4), 0.2)
        elif kind == "inflate":
            e = self.env(at, span * 0.9, 0, span * 0.1 + 0.2)
            self.sfx += (g or 0.22) * self.low * e + 0.05 * self.hiss * e
            self.sfx += 0.08 * np.sin(2 * np.pi * (60 + 60 * np.clip((self.tt - at) / span, 0, 1)) * self.tt) * e
        elif kind == "click":
            for o, gg in ((0, g or 0.45), (0.11, (g or 0.45) * 0.6)):
                i0, i1, x = self.hit(at + o, 0.25)
                self.sfx[i0:i1] += gg * np.exp(-x * 38) * (np.sin(2 * np.pi * 2500 * x) + 0.6 * np.sin(2 * np.pi * 3700 * x)
                                                           + 0.3 * np.sin(2 * np.pi * 5200 * x))
        elif kind == "puff":
            self.sfx += (g or 0.18) * self.puffn * self.env(at, 0.04, 0.05, 0.35)
        elif kind == "puffs":
            k = at
            while k < until:
                self.sfx += (g or 0.1) * self.puffn * self.env(k, 0.04, 0.05, 0.35)
                k += every
        elif kind == "ticks":
            for k in range(int(n)):
                i0, i1, x = self.hit(at + k / rate, 0.03)
                self.sfx[i0:i1] += (g or 0.06) * np.exp(-x * 300) * np.sin(2 * np.pi * 4200 * x)
        elif kind == "thump":
            i0, i1, x = self.hit(at, 0.45)
            self.sfx[i0:i1] += (g or 0.4) * np.exp(-x * 9) * np.sin(2 * np.pi * (70 - 25 * x) * x)
        elif kind == "crack":   # soft low tear: thump + short filtered noise burst (no high whoosh)
            self.cue("thump", at, gain=(g or 0.35))
            self.sfx += 0.6 * (g or 0.35) * self.puffn * self.env(at, 0.01, 0.03, 0.18)
        elif kind == "beat":
            k = at
            bpm = rate if rate and rate > 30 else 72
            while k < until:
                for o, gg in ((0, 1.0), (0.24, 0.65)):
                    i0, i1, x = self.hit(k + o, 0.3)
                    self.sfx[i0:i1] += (g or 0.35) * gg * np.exp(-x * 16) * np.sin(2 * np.pi * (55 - 15 * x) * x)
                k += 60 / bpm
        elif kind == "hiss":
            self.sfx += (g or 0.12) * self.hiss * self.env(at, 0.05, max(0, span - 0.35), 0.3)
        elif kind == "rush":     # flowing blood / liquid (band noise swell inside the shot, never on a cut)
            self.sfx += (g or 0.1) * self.wh * self.env(at, 0.3, max(0, span - 0.6), 0.3)
        elif kind == "shimmer":
            self.sfx += (g or 0.04) * self.hiss * self.env(at, 0.5, max(0, span - 1.0), 0.5)
        else:
            raise ValueError(f"unknown cue kind {kind!r} (whooshes are banned)")


def _walk(els):
    for e in els or []:
        yield e
        yield from _walk(e.get("children") or e.get("elements"))


def collect_cues(resolved: dict) -> list[dict]:
    """Absolute-time cues: explicit shot cues + automatic label ticks + heartbeat thumps."""
    snd = (resolved.get("audio") or {}).get("sound") or {}
    auto = snd.get("auto") or {}
    out = []
    for s in resolved["shots"]:
        st = float(s.get("start_s") or 0.0)
        T = float(s.get("span_s") or s["duration_s"])
        pr = s.get("params") or {}
        for c in pr.get("cues") or []:
            c = dict(c)
            c["at"] = st + float(c.get("at", 0.0))
            if c.get("until") is not None:
                c["until"] = st + float(c["until"])
            out.append(c)
        if auto.get("label_ticks", True):
            for e in _walk((pr.get("elements") or []) + (pr.get("post") or [])):
                if e.get("type") == "label" and isinstance(e.get("t0", 0), (int, float)):
                    out.append({"kind": "ticks", "at": st + float(e.get("t0", 0)), "n": len(str(e.get("text", ""))),
                                "rate": float(auto.get("tick_rate", 28)), "gain": 0.05})
        blob = json.dumps(pr)
        if auto.get("heartbeat", True) and "heartbeat(" in blob:
            out.append({"kind": "beat", "at": st, "until": st + T, "gain": float(auto.get("beat_gain", 0.3))})
    return out


def render(resolved: dict, base_dir: str, out_wav: str, duration_s: float) -> dict:
    import soundfile as sf
    import tempfile
    from .mix import loudnorm, _read
    snd = (resolved.get("audio") or {}).get("sound") or {}
    d = Desk(duration_s, int(snd.get("seed", 1)))
    mus = d.music()
    cues = collect_cues(resolved)
    for c in cues:
        d.cue(c["kind"], c["at"], c.get("until"), c.get("n", 8), c.get("rate", 26.0), c.get("gain"), c.get("every", 0.14))
    bed = float(snd.get("music_gain", 0.5)) * mus + float(snd.get("sfx_gain", 0.75)) * d.sfx
    bed /= max(1e-6, np.abs(bed).max() / 0.6)
    vo = np.zeros(d.N)
    vw = (resolved.get("audio") or {}).get("vo_wav")
    if vw and os.path.exists(os.path.join(base_dir, vw)):
        y = _read(os.path.join(base_dir, vw))
        if y.ndim > 1:
            y = y.mean(1)
        vo[:min(d.N, len(y))] = y[:d.N]
        vo /= max(1e-6, np.abs(vo).max() / 0.9)
        # duck the bed while the voice speaks (smoothed envelope), v5 kept the bed ~4 dB under speech
        k = int(0.05 * SR)
        envv = np.convolve(np.abs(vo), np.ones(k) / k, "same")
        act = np.clip(envv / (envv.max() * 0.08 + 1e-9), 0, 1)
        act = np.convolve(act, np.ones(int(0.3 * SR)) / int(0.3 * SR), "same")
        bed *= 10 ** (-float(snd.get("duck_db", 4.0)) * act / 20)
    y = float(snd.get("vo_gain", 1.0)) * vo + float(snd.get("bed_gain", 0.55)) * bed
    y /= max(1.0, np.abs(y).max() / 0.95)
    tgt = resolved.get("target") or {}
    with tempfile.TemporaryDirectory() as td:
        raw = os.path.join(td, "raw.wav")
        sf.write(raw, y.astype(np.float32), SR)
        js = loudnorm(raw, out_wav, I=float(tgt.get("loudness_lufs", -16.0)), TP=min(-1.0, float(tgt.get("true_peak_db", -1.5))))
    return {"duration": duration_s, "cues": len(cues), "measured_in": js.get("input_i"), "kinds": sorted({c["kind"] for c in cues})}
