"""Music bed generated in code: slow additive-synth pad over a chord loop. No samples, no Content ID."""
import numpy as np

SR = 48000
CHORDS = [[57, 60, 64], [53, 57, 60], [48, 52, 55], [55, 59, 62]]  # Am F C G (MIDI)


def midi_hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def pad(duration_s: float, bpm: float = 70, seed: int = 0) -> np.ndarray:
    n = int(duration_s * SR); t = np.arange(n) / SR
    bar = 4 * 60 / bpm
    y = np.zeros(n, np.float32)
    for i in range(int(np.ceil(duration_s / bar))):
        a, b = int(i * bar * SR), min(int((i + 1) * bar * SR) + SR, n)
        if a >= n:
            break
        tt = t[a:b] - t[a]
        env = np.minimum(tt / 1.2, 1) * np.minimum(np.maximum((tt[-1] - tt) / 1.0, 0), 1)
        for m in CHORDS[i % len(CHORDS)]:
            f = midi_hz(m)
            for h, amp in ((1, 1.0), (2, 0.35), (3, 0.12)):
                y[a:b] += (amp * np.sin(2 * np.pi * f * h * tt + seed) * env * 0.08).astype(np.float32)
    lfo = 0.85 + 0.15 * np.sin(2 * np.pi * t / 7.0)
    return (y * lfo).astype(np.float32)
