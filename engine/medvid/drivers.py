"""Driver evaluation: value of a single shape parameter at shot-local time t."""
import numpy as np
from .schemas import Driver


def ease(curve: str, u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    if curve == "linear":
        return u
    if curve == "smoothstep":
        return u * u * (3 - 2 * u)
    if curve == "ease_out":
        return 1 - (1 - u) ** 3
    return 0.0  # hold


def value(d: Driver, t: float) -> float:
    if d.t1 <= d.t0:
        return d.end if t >= d.t0 else d.start
    return d.start + (d.end - d.start) * ease(d.curve, (t - d.t0) / (d.t1 - d.t0))
