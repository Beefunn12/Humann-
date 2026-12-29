"""Procedural, tileable surface detail made in code (no image files): tangent-space normal maps for
organic surfaces. Patterns: lamellae (wrapped layers, e.g. myelin, tendon sheaths), pebble (membrane with
embedded proteins), fibers (muscle, collagen), cells (epithelium / cobblestone), pores (bone, skin)."""
from __future__ import annotations
import numpy as np

_CACHE: dict = {}


def periodic_noise(n, freq, seed, falloff=2.0):
    """Band-limited periodic noise via FFT (tiles seamlessly). freq ~ features per tile."""
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(n) * n
    kx, ky = np.meshgrid(k, k)
    r = np.sqrt(kx ** 2 + ky ** 2)
    amp = np.exp(-((r - freq) / (0.5 * freq + 1e-6)) ** 2) + 0.35 * np.exp(-(r / (freq + 1e-6)) ** falloff)
    amp[0, 0] = 0
    ph = rng.uniform(0, 2 * np.pi, (n, n))
    f = np.real(np.fft.ifft2(amp * np.exp(1j * ph)))
    return (f - f.mean()) / (f.std() + 1e-9)


def height(pattern: str, n: int = 512, seed: int = 0) -> np.ndarray:
    y, x = np.mgrid[0:n, 0:n] / n  # x along u (length), y along v (around)
    if pattern == "lamellae":
        warp = 0.6 * periodic_noise(n, 3, seed)
        rings = np.sin(2 * np.pi * (14 * x + 1 * y) + warp)           # gently spiralling wraps
        h = 0.55 * np.abs(rings) ** 0.6 + 0.35 * periodic_noise(n, 10, seed + 1) + 0.25 * periodic_noise(n, 40, seed + 2)
    elif pattern == "pebble":
        h = 0.7 * np.maximum(periodic_noise(n, 18, seed), 0) ** 1.5 + 0.3 * periodic_noise(n, 6, seed + 1) \
            + 0.2 * periodic_noise(n, 60, seed + 2)
    elif pattern == "fibers":
        warp = 0.8 * periodic_noise(n, 2, seed)
        h = 0.7 * np.sin(2 * np.pi * 30 * y + warp) + 0.3 * periodic_noise(n, 24, seed + 1)
    elif pattern == "cells":
        a, b = periodic_noise(n, 9, seed), periodic_noise(n, 9, seed + 7)
        h = -np.abs(a) - 0.5 * np.abs(b) + 0.2 * periodic_noise(n, 50, seed + 3)
    else:  # pores / generic
        h = -np.maximum(-periodic_noise(n, 22, seed) - 1.2, 0) * 2 + 0.3 * periodic_noise(n, 8, seed + 1)
    return h.astype(np.float32)


def normal_map(pattern: str, strength: float = 1.0, n: int = 512, seed: int = 0):
    """RGB tangent-space normal map in [0,1] (z up), periodic in both directions."""
    key = (pattern, round(strength, 4), n, seed)
    if key in _CACHE:
        return _CACHE[key]
    h = height(pattern, n, seed)
    dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5
    dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 0.5
    k = strength * n / 64.0
    nrm = np.stack([-dx * k, -dy * k, np.ones_like(h)], -1)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    out = np.ascontiguousarray((nrm * 0.5 + 0.5).astype(np.float32))
    _CACHE[key] = out
    return out
