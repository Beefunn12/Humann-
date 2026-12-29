"""Geometry: vectorised noise, smooth centre-line curves with parallel-transport frames, tube / blob / torus
meshes with per-vertex displacement, and a binary PLY writer (positions, normals, uv) for Mitsuba."""
from __future__ import annotations
import numpy as np

M1, M2, M3 = np.uint64(0x9E3779B97F4A7C15), np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB)


def _hash(ix, iy, iz, seed):
    with np.errstate(over="ignore"):
        return _hash_(ix, iy, iz, seed)


def _hash_(ix, iy, iz, seed):
    h = (ix.astype(np.int64).view(np.uint64) * np.uint64(73856093)
         ^ iy.astype(np.int64).view(np.uint64) * np.uint64(19349663)
         ^ iz.astype(np.int64).view(np.uint64) * np.uint64(83492791)
         ^ np.uint64(seed) * M1)
    h = (h ^ (h >> np.uint64(30))) * M2
    h = (h ^ (h >> np.uint64(27))) * M3
    h = h ^ (h >> np.uint64(31))
    return (h >> np.uint64(40)).astype(np.float64) / float(1 << 23) - 1.0


def vnoise(p: np.ndarray, seed: int = 0) -> np.ndarray:
    """Smooth value noise in [-1, 1] at arbitrary 3D points p (..., 3)."""
    p = np.asarray(p, np.float64)
    i = np.floor(p)
    f = p - i
    u = f * f * f * (f * (f * 6 - 15) + 10)
    i = i.astype(np.int64)
    out = 0.0
    for dx in (0, 1):
        wx = u[..., 0] if dx else 1 - u[..., 0]
        for dy in (0, 1):
            wy = u[..., 1] if dy else 1 - u[..., 1]
            for dz in (0, 1):
                wz = u[..., 2] if dz else 1 - u[..., 2]
                out = out + wx * wy * wz * _hash(i[..., 0] + dx, i[..., 1] + dy, i[..., 2] + dz, seed)
    return out


def fbm(p, seed=0, octaves=3, lac=2.03, gain=0.5):
    p = np.asarray(p, np.float64)
    tot, amp, norm = 0.0, 1.0, 0.0
    for o in range(octaves):
        tot = tot + amp * vnoise(p * (lac ** o), seed + 17 * o)
        norm += amp
        amp *= gain
    return tot / norm


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def catmull(pts: np.ndarray, n: int) -> np.ndarray:
    """Uniform Catmull-Rom through control points, n samples."""
    P = np.asarray(pts, np.float64)
    P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    segs = len(P) - 3
    u = np.linspace(0, segs, n, endpoint=False)
    u = np.append(u, segs - 1e-9)
    i = np.minimum(u.astype(int), segs - 1)
    t = (u - i)[:, None]
    p0, p1, p2, p3 = P[i], P[i + 1], P[i + 2], P[i + 3]
    return 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)


class Curve:
    """Arc-length parameterised centre line with rotation-minimising (parallel transport) frames."""

    def __init__(self, ctrl, samples: int = 2000):
        d = catmull(ctrl, samples * 4)
        seg = np.linalg.norm(np.diff(d, axis=0), axis=1)
        s = np.concatenate([[0], np.cumsum(seg)])
        self.L = float(s[-1])
        self.s = np.linspace(0, self.L, samples)
        self.P = np.stack([np.interp(self.s, s, d[:, k]) for k in range(3)], 1)
        T = np.gradient(self.P, axis=0)
        T /= np.linalg.norm(T, axis=1, keepdims=True)
        up = np.array([0.0, 1.0, 0.0]) if abs(T[0, 1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        N = np.zeros_like(T)
        n = np.cross(up, T[0]); N[0] = n / np.linalg.norm(n)
        for k in range(1, len(T)):
            n = N[k - 1] - np.dot(N[k - 1], T[k]) * T[k]
            N[k] = n / np.linalg.norm(n)
        self.T, self.N, self.B = T, N, np.cross(T, N)

    def frame(self, s):
        s = np.clip(np.asarray(s, np.float64), 0, self.L)
        f = s / self.L * (len(self.s) - 1)
        i = np.minimum(f.astype(int), len(self.s) - 2)
        w = (f - i)[..., None]
        lerp = lambda A: A[i] * (1 - w) + A[i + 1] * w  # noqa
        return lerp(self.P), lerp(self.T), lerp(self.N), lerp(self.B)

    def point(self, s, theta=0.0, r=0.0):
        P, T, N, B = self.frame(s)
        th = np.asarray(theta)[..., None]
        rr = np.asarray(r)[..., None]
        return P + rr * (np.cos(th) * N + np.sin(th) * B)


def _grid_faces(m, k, closed_ring=True):
    i, j = np.meshgrid(np.arange(m - 1), np.arange(k), indexing="ij")
    j1 = (j + 1) % k
    a, b, c, d = i * k + j, i * k + j1, (i + 1) * k + j, (i + 1) * k + j1
    return np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([b, d, c], -1).reshape(-1, 3)])


def vertex_normals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n = np.zeros_like(V)
    for c in range(3):
        np.add.at(n, F[:, c], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def tube(curve: Curve, s0: float, s1: float, radius_fn, per_unit: float = 40, sides: int = 64, caps: bool = False):
    """Sweep a closed ring along curve[s0..s1]. radius_fn(s[m,1], theta[1,k], P[m,k,3]) -> r[m,k].
    uv: u = s / curve length (so one emission texture serves every piece), v = theta / 2pi."""
    m = max(4, int((s1 - s0) * per_unit))
    s = np.linspace(s0, s1, m)
    th = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    P, T, N, B = curve.frame(s)
    ring = np.cos(th)[None, :, None] * N[:, None] + np.sin(th)[None, :, None] * B[:, None]
    base = P[:, None] + ring * 1.0
    r = radius_fn(s[:, None], th[None, :], base)
    V = (P[:, None] + ring * r[..., None]).reshape(-1, 3)
    uv = np.stack(np.broadcast_arrays((s / curve.L)[:, None], (th / (2 * np.pi))[None, :]), -1).reshape(-1, 2)
    F = _grid_faces(m, sides)
    if caps:
        c0, c1 = len(V), len(V) + 1
        V = np.vstack([V, P[0], P[-1]])
        uv = np.vstack([uv, [s0 / curve.L, 0.5], [s1 / curve.L, 0.5]])
        j = np.arange(sides); j1 = (j + 1) % sides
        last = (m - 1) * sides
        F = np.vstack([F, np.stack([np.full(sides, c0), j1, j], 1), np.stack([np.full(sides, c1), last + j, last + j1], 1)])
    return V, vertex_normals(V, F), uv, F


def blob(center, radius, seed=0, t=0.0, amp=0.12, freq=1.6, speed=0.25, stretch=(1, 1, 1), res=48):
    """Noise-displaced ellipsoid: cells, nuclei, droplets, vesicles. Displacement animates with t."""
    th = np.linspace(0, np.pi, res)
    ph = np.linspace(0, 2 * np.pi, 2 * res, endpoint=False)
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    d = np.stack([np.sin(TH) * np.cos(PH), np.cos(TH), np.sin(TH) * np.sin(PH)], -1)
    n = fbm(d * freq + np.array([0, 0, t * speed]) + seed * 3.1, seed)
    r = radius * (1 + amp * n)[..., None] * np.asarray(stretch)
    V = (np.asarray(center) + d * r).reshape(-1, 3)
    uv = np.stack([PH / (2 * np.pi), TH / np.pi], -1).reshape(-1, 2)
    F = _grid_faces(res, 2 * res)
    return V, vertex_normals(V, F), uv, F


def torus_on(origin, normal, R, r, seed=0, t=0.0, amp=0.25, res=(20, 12)):
    """Lumpy ring (a pore / channel protein) sitting on a surface at origin, axis = normal."""
    nrm = np.asarray(normal, np.float64); nrm /= np.linalg.norm(nrm)
    a = np.cross(nrm, [0.0, 1.0, 0.0] if abs(nrm[1]) < 0.9 else [1.0, 0.0, 0.0]); a /= np.linalg.norm(a)
    b = np.cross(nrm, a)
    U, Vv = np.meshgrid(np.linspace(0, 2 * np.pi, res[0], endpoint=False), np.linspace(0, 2 * np.pi, res[1], endpoint=False), indexing="ij")
    lump = 1 + amp * fbm(np.stack([np.cos(U) * 2, np.sin(U) * 2, Vv * 0.3 + t * 0.4], -1) + seed, seed, 2)
    rr = r * lump
    ring = np.cos(U)[..., None] * a + np.sin(U)[..., None] * b
    P = np.asarray(origin) + nrm * r * 0.9 + ring * (R + rr * np.cos(Vv))[..., None] + nrm * (rr * np.sin(Vv))[..., None] * 1.3
    V = P.reshape(-1, 3)
    i, j = np.meshgrid(np.arange(res[0]), np.arange(res[1]), indexing="ij")
    i1, j1 = (i + 1) % res[0], (j + 1) % res[1]
    q = lambda I, J: I * res[1] + J  # noqa
    F = np.concatenate([np.stack([q(i, j), q(i1, j), q(i, j1)], -1).reshape(-1, 3),
                        np.stack([q(i1, j), q(i1, j1), q(i, j1)], -1).reshape(-1, 3)])
    uv = np.stack([U / (2 * np.pi), Vv / (2 * np.pi)], -1).reshape(-1, 2)
    return V, vertex_normals(V, F), uv, F


def merge(parts):
    Vs, Ns, UVs, Fs, off = [], [], [], [], 0
    for V, N, UV, F in parts:
        Vs.append(V); Ns.append(N); UVs.append(UV); Fs.append(F + off); off += len(V)
    return np.vstack(Vs), np.vstack(Ns), np.vstack(UVs), np.vstack(Fs)


def write_ply(path, V, N, UV, F):
    V, N, UV = (np.asarray(a, "<f4") for a in (V, N, UV))
    F = np.asarray(F, "<i4")
    hdr = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(V)}\n"
           "property float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float ny\nproperty float nz\n"
           f"property float u\nproperty float v\nelement face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n")
    vert = np.concatenate([V, N, UV], 1).astype("<f4")
    face = np.zeros(len(F), dtype=[("n", "u1"), ("i", "<i4", 3)])
    face["n"] = 3; face["i"] = F
    with open(path, "wb") as f:
        f.write(hdr.encode()); f.write(vert.tobytes()); f.write(face.tobytes())
    return path
