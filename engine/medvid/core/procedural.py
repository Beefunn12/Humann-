"""Procedural TEST plates (for tests, benchmarks and canaries only; real videos use generated photoreal plates)."""
import numpy as np
import cv2

PALETTES = {
    "tissue": ((0.55, 0.08, 0.10), (0.95, 0.45, 0.40)),
    "nerve": ((0.10, 0.06, 0.18), (0.85, 0.70, 0.55)),
    "bone": ((0.35, 0.30, 0.25), (0.95, 0.92, 0.85)),
    "lab": ((0.05, 0.10, 0.18), (0.50, 0.75, 0.90)),
    "eye": ((0.05, 0.12, 0.25), (0.70, 0.85, 0.95)),
}


def make_plate(kind: str, w: int, h: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    lo, hi = PALETTES.get(kind, PALETTES["tissue"])
    n = np.zeros((h, w), np.float32)
    for octave in range(5):  # value noise fbm
        s = 2 ** octave * 4
        g = rng.random((s + 1, int(s * w / h) + 1)).astype(np.float32)
        n += cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC) / (2 ** octave)
    n = (n - n.min()) / (np.ptp(n) + 1e-6)
    yy = np.linspace(-1, 1, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1, 1, w, dtype=np.float32)[None, :]
    vign = np.clip(1.1 - 0.5 * (xx ** 2 + yy ** 2), 0, 1)
    t = (0.65 * n + 0.35 * vign)[..., None]
    img = np.array(lo, np.float32) * (1 - t) + np.array(hi, np.float32) * t
    return (img ** 2.2).astype(np.float32)  # treat palette as sRGB-ish -> linear
