"""Signals: something travelling along a curve (nerve impulse, peristaltic wave, pressure pulse, dye front).
mode 'saltatory' hops node to node (nodes come from a segmented sheath); 'continuous' glides at a speed.
Everything is a pure function of time, so every machine computes the same state for the same frame."""
from __future__ import annotations
import numpy as np


def gauss(x, w):
    return np.exp(-0.5 * (np.asarray(x) / w) ** 2)


class Signal:
    def __init__(self, spec: dict, nodes=None):
        self.spec = spec
        self.mode = spec.get("mode", "saltatory" if nodes is not None else "continuous")
        self.t0 = float(spec.get("t0", 0.5))
        self.hop = float(spec.get("hop_s", 1.0))
        self.travel = float(spec.get("travel_frac", 0.45)) * self.hop
        self.tau = float(spec.get("decay_s", 0.45))
        self.node_w = float(spec.get("node_width", 0.18))
        self.pw = float(spec.get("packet_width", 0.35))
        self.speed = float(spec.get("speed", 2.5))
        self.start_s = float(spec.get("start_s", 0.0))
        self.wake = float(spec.get("wake", 0.12))
        self.nodes = np.asarray(nodes if nodes is not None else [], np.float64)
        if self.mode == "saltatory":
            self.k0 = int(np.searchsorted(self.nodes, self.start_s))

    def arrival(self, k):
        return self.t0 + (k - self.k0) * self.hop if k >= self.k0 else np.inf

    def node_act(self, k, t):
        x = t - self.arrival(k)
        if not np.isfinite(x) or x < 0:
            return 0.0
        rise = min(x / 0.06, 1.0)
        return float(rise * (0.82 * np.exp(-x / self.tau) + 0.18 * np.exp(-x / 2.5)))

    def packet(self, t):
        """(arc-length position, intensity) of the travelling packet, or (None, 0)."""
        if self.mode == "continuous":
            if t < self.t0:
                return None, 0.0
            return self.start_s + (t - self.t0) * self.speed, 1.0
        for k in range(self.k0, len(self.nodes) - 1):
            ta = self.arrival(k + 1)
            if ta - self.travel <= t < ta:
                p = (t - (ta - self.travel)) / self.travel
                e = p * p * (3 - 2 * p)
                inten = np.sin(np.pi * min(p * 1.15, 1.0)) ** 0.7
                # floor fades in over the first 15% of the hop: starting at 0.35 made the glow pop on in one frame
                floor = 0.35 * min(p / 0.15, 1.0)
                return self.nodes[k] + (self.nodes[k + 1] - self.nodes[k]) * e, float(floor + 0.65 * inten)
        return None, 0.0

    def profile(self, s, t):
        """Glow intensity along arc length s at time t (node flares + packet + faint depolarised wake)."""
        s = np.asarray(s, np.float64)
        out = np.zeros_like(s)
        if self.mode == "saltatory":
            for k in range(self.k0, len(self.nodes)):
                a = self.node_act(k, t)
                if a > 1e-4:
                    out += a * gauss(s - self.nodes[k], self.node_w)
        ps, pi = self.packet(t)
        if ps is not None:
            out += pi * gauss(s - ps, self.pw)
            behind = (s < ps) & (s > ps - 3 * self.hop * self.speed)
            out += self.wake * pi * behind * np.exp(-(ps - s) / 1.5)
        return out

    def focus_s(self, t):
        """Arc length the camera should care about now: the packet, else the newest fired node."""
        ps, _ = self.packet(t)
        if ps is not None:
            return ps
        if self.mode == "saltatory":
            fired = [k for k in range(self.k0, len(self.nodes)) if self.arrival(k) <= t]
            return self.nodes[fired[-1]] if fired else self.nodes[min(self.k0, len(self.nodes) - 1)]
        return self.start_s

    def events(self, t_end):
        """Times of node firings inside [0, t_end] (for sound design)."""
        if self.mode != "saltatory":
            return []
        return [round(self.arrival(k), 3) for k in range(self.k0, len(self.nodes)) if self.arrival(k) <= t_end]
