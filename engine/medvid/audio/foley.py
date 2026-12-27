"""Procedural foley in code (no samples, no licences): wet pulse, bubble, soft click, typing, low thump.
Seeded so the same event id always sounds the same. Mono float32 at 48 kHz. No whooshes (channel rule)."""
import hashlib
import numpy as np

SR = 48000


def _rng(key: str):
    return np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:8], 16))


def _env(n, a=0.005, d=0.2):
    t = np.arange(n) / SR
    return np.minimum(t / a, 1.0) * np.exp(-t / d)


def wet_pulse(key="p", dur=0.35):
    n = int(dur * SR); r = _rng(key); t = np.arange(n) / SR
    f = 70 + 40 * np.exp(-t * 12)
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) * _env(n, 0.01, 0.12)
    noise = np.convolve(r.normal(0, 1, n), np.ones(40) / 40, "same") * _env(n, 0.002, 0.05) * 0.3
    return (y + noise).astype(np.float32)


def bubble(key="b", dur=0.12):
    n = int(dur * SR); r = _rng(key); t = np.arange(n) / SR
    f0 = r.uniform(500, 1200)
    return (np.sin(2 * np.pi * f0 * t * (1 + 2.5 * t)) * _env(n, 0.002, 0.03)).astype(np.float32)


def click(key="c", dur=0.03):
    n = int(dur * SR); r = _rng(key)
    return (r.normal(0, 1, n) * _env(n, 0.0005, 0.004)).astype(np.float32)


def typing(n_chars: int, cps=28.0, key="t"):
    gap = int(SR / cps); out = np.zeros(gap * n_chars + SR // 10, np.float32)
    for i in range(n_chars):
        c = click(f"{key}{i}") * 0.5
        out[i * gap:i * gap + len(c)] += c
    return out


def thump(key="th", dur=0.5):
    n = int(dur * SR); t = np.arange(n) / SR
    return (np.sin(2 * np.pi * (45 + 30 * np.exp(-t * 20)) * t) * _env(n, 0.004, 0.15)).astype(np.float32)


KINDS = {"wet_pulse": wet_pulse, "bubble": bubble, "click": click, "thump": thump}
