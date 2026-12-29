"""Scene3D: turns a YAML scene spec + time t into a Mitsuba 3 scene. Generic object kinds:
  tube      - any vessel / axon / duct / airway (noise-displaced, optional bulge + glow from a signal)
  sheath    - segmented wrapping along a tube (myelin, cartilage rings, muscle bands); gaps become nodes
  channels  - lumpy pore proteins on the tube surface at each node; they dilate when the node fires
  ions      - particle species streaming into / out of channels when the signal reaches each node
  blobs     - wobbling cells / nuclei / vesicles (noise-displaced ellipsoids, optional drift)
  motes     - floating debris giving depth and parallax
  fibers    - background copies of a tube+sheath at offsets (out of focus depth layers)
Every state is a pure function of t (no simulation history), so frames shard freely across machines."""
from __future__ import annotations
import os
import zlib
import numpy as np
from .geom import Curve, tube, blob, torus_on, merge, write_ply, fbm, smoothstep
from .signals import Signal, gauss


def _rgb(v):
    return {"type": "rgb", "value": [float(x) for x in v]}


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


class Scene3D:
    def __init__(self, P: dict, seed: int = 0):
        self.P, self.seed = P, seed
        self.curves = {k: Curve(v["points"]) for k, v in P.get("curves", {}).items()}
        self.objects = P.get("objects", [])
        self.uv_length = max([c.L for c in self.curves.values()] or [10.0])
        self.sheaths = {}
        for o in self.objects:
            if o["kind"] in ("sheath", "fibers"):
                pass
            if o["kind"] == "sheath":
                self.sheaths[o["id"]] = self._layout(self.curves[o["curve"]], o)
        self.signals = {}
        for name, sp in P.get("signals", {}).items():
            nodes = self.sheaths[sp["sheath"]]["nodes"] if sp.get("sheath") else None
            if sp.get("curve") is None and sp.get("sheath"):
                sp = {**sp, "curve": next(o["curve"] for o in self.objects if o.get("id") == sp["sheath"])}
            self.signals[name] = Signal(sp, nodes)
        self.fibers = []
        for o in self.objects:
            if o["kind"] == "fibers":
                base = self.curves[o["curve"]]
                for j, off in enumerate(o["offsets"]):
                    dy, dz, phase = off[0], off[1], off[2] if len(off) > 2 else 0.0
                    rot = off[3] if len(off) > 3 else 0.0
                    pts = np.array(P["curves"][o["curve"]]["points"], np.float64)
                    c, s = np.cos(rot), np.sin(rot)
                    pts = pts @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]]).T  # yaw the copy for variety
                    pts = pts + np.array([0.0, dy, dz])
                    cv = Curve(pts)
                    spec = {**o.get("sheath", {}), "phase": o.get("sheath", {}).get("phase", 0.0) + phase}
                    self.fibers.append((o, cv, self._layout(cv, spec), j))

    # ---------- layout ----------
    @staticmethod
    def _layout(curve: Curve, o: dict):
        seg, gap = float(o.get("segment", 2.4)), float(o.get("gap", 0.3))
        smin, smax = float(o.get("s_min", 0.5)), float(o.get("s_max", curve.L - 0.5))
        period = seg + gap
        k = np.arange(-2, int(curve.L / period) + 3)
        nodes = float(o.get("phase", 0.0)) + k * period
        nodes = nodes[(nodes >= smin) & (nodes <= smax)]
        segs = [(a + gap / 2, b - gap / 2) for a, b in zip(nodes[:-1], nodes[1:])]
        return {"nodes": nodes, "segs": segs, "gap": gap}

    # ---------- camera ----------
    def camera(self, t: float):
        C = self.P["camera"]
        keys = sorted(C["keys"], key=lambda k: k["t"])
        ts = np.array([k["t"] for k in keys], np.float64)

        def interp(field):
            V = np.array([k[field] for k in keys], np.float64)
            if len(keys) == 1:
                return V[0]
            i = int(np.clip(np.searchsorted(ts, t) - 1, 0, len(keys) - 2))
            u = float(np.clip((t - ts[i]) / max(ts[i + 1] - ts[i], 1e-6), 0, 1))
            p0, p1, p2, p3 = V[max(i - 1, 0)], V[i], V[i + 1], V[min(i + 2, len(V) - 1)]
            return 0.5 * (2 * p1 + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3)

        pos, look = interp("pos"), interp("look")
        fov = float(interp("fov")) if "fov" in keys[0] else float(C.get("fov", 38))
        f = C.get("focus", {"mode": "look"})
        d = look - pos
        dirn = d / np.linalg.norm(d)
        if f.get("mode") == "signal":
            sig = self.signals[f["signal"]]
            curve = self.curves[sig.spec["curve"]]
            lag = float(f.get("lag_s", 0.35))
            pts = [curve.point(sig.focus_s(t - lag * q / 4)) for q in range(5)]
            fp = np.mean(pts, 0)
            dist = float(np.dot(fp - pos, dirn))
        elif f.get("mode") == "curve_at_look":  # focus on the subject curve where the camera is aiming
            curve = self.curves[f["curve"]]
            v = curve.P - pos
            along = v @ dirn
            perp = np.linalg.norm(v - along[:, None] * dirn, axis=1)
            i = int(np.argmin(perp + 1e3 * (along < 0)))
            dist = float(along[i])
            if f.get("signal"):  # rack toward the impulse when it is close to frame centre
                sig = self.signals[f["signal"]]
                fp = self.curves[sig.spec["curve"]].point(sig.focus_s(t))
                ds = float(np.dot(fp - pos, dirn))
                w = float(np.exp(-0.5 * (np.linalg.norm((fp - pos) - ds * dirn) / 1.5) ** 2))
                dist = dist * (1 - w) + ds * w
        elif f.get("mode") == "distance":
            dist = float(f["value"])
        else:
            dist = float(np.linalg.norm(d))
        return {"pos": pos, "look": look, "fov": fov, "focus": max(dist, 0.3), "aperture": float(C.get("aperture", 0.04)),
                "dir": dirn}

    # ---------- materials ----------
    def materials(self, sss: bool):
        import mitsuba as mi
        out = {}
        for name, m in self.P.get("materials", {}).items():
            typ = m.get("type", "wet")
            med = None
            if typ == "sss" and not sss:
                typ = "wet"
                m = {**m, "color": m.get("fallback_color", m.get("color", [0.8, 0.75, 0.6])),
                     "roughness": m.get("roughness_wet", m.get("roughness", 0.3))}
            if typ == "sss":
                alpha = float(m.get("roughness", 0.12))
                rv = m.get("roughness_var")
                if rv:  # blotchy wet sheen: roughness map from tileable noise
                    from .textures import periodic_noise
                    nz = periodic_noise(256, float(rv.get("freq", 4)), int(rv.get("seed", 3)))
                    a01 = np.clip(0.5 + 0.35 * nz, 0, 1)
                    img = (float(rv.get("min", 0.03)) + a01 * (float(rv.get("max", 0.15)) - float(rv.get("min", 0.03))))
                    alpha = {"type": "bitmap", "bitmap": mi.Bitmap(np.ascontiguousarray(img[..., None].astype(np.float32))),
                             "raw": True, "to_uv": mi.ScalarTransform3f().scale(mi.ScalarPoint2f(
                                 self.uv_length / float(rv.get("tile_units", 1.5)), float(rv.get("tile_around", 2))))}
                bsdf = {"type": "roughdielectric", "distribution": "ggx", "alpha": alpha,
                        "int_ior": float(m.get("ior", 1.4)), "ext_ior": float(m.get("ext_ior", 1.0))}
                med = mi.load_dict({"type": "homogeneous", "albedo": self._albedo_volume(m),
                                    "sigma_t": float(m.get("density", 8.0)), "scale": 1.0,
                                    "phase": {"type": "hg", "g": float(m.get("g", 0.2))}})
            elif typ == "glass":
                bsdf = {"type": "roughdielectric", "alpha": float(m.get("roughness", 0.05)), "int_ior": float(m.get("ior", 1.33))}
            else:
                bsdf = {"type": "principled", "base_color": _rgb(m.get("color", [0.6, 0.3, 0.4])),
                        "roughness": float(m.get("roughness", 0.35)), "specular": float(m.get("specular", 0.5)),
                        "clearcoat": float(m.get("clearcoat", 0.8)), "clearcoat_gloss": float(m.get("clearcoat_gloss", 0.9)),
                        "sheen": float(m.get("sheen", 0.0)), "spec_trans": float(m.get("spec_trans", 0.0))}
            det = m.get("detail")
            if det:  # procedural tangent-space normal map, tiled in physical units along the curve
                from .textures import normal_map
                nm = normal_map(det.get("pattern", "pebble"), float(det.get("strength", 0.2)), 512, int(det.get("seed", 0)))
                ru = self.uv_length / float(det.get("tile_units", 0.3))
                rv = float(det.get("tile_around", 12))
                bsdf = {"type": "normalmap", "bsdf": bsdf,
                        "normalmap": {"type": "bitmap", "bitmap": mi.Bitmap(nm), "raw": True, "filter_type": "bilinear",
                                      "to_uv": mi.ScalarTransform3f().scale(mi.ScalarPoint2f(ru, rv))}}
            if isinstance(bsdf, dict):
                bsdf = mi.load_dict(bsdf)
            out[name] = (bsdf, med, m)
        return out

    def _albedo_volume(self, m):
        """Constant albedo, or (albedo_var) a world-space grid with slow organic colour variation inside the
        scattering medium: richer subsurface colour, the same for every frame and shard."""
        import mitsuba as mi
        base = np.asarray(m.get("albedo", [0.98, 0.95, 0.88]), np.float32)
        av = m.get("albedo_var")
        if not av or not self.curves:
            return _rgb(base)
        alt = np.asarray(av.get("alt", base), np.float32)
        pts = np.vstack([c.P for c in self.curves.values()])
        pad = float(av.get("pad", 1.5))
        lo, hi = pts.min(0) - pad, pts.max(0) + pad
        res = np.asarray(av.get("res", [384, 24, 24]))  # x, y, z cells
        gx, gy, gz = (np.linspace(lo[k], hi[k], int(res[k])) for k in range(3))
        Z, Y, X = np.meshgrid(gz, gy, gx, indexing="ij")
        P = np.stack([X, Y, Z], -1)
        f = float(av.get("freq", 0.7))
        n = 0.5 + 0.5 * np.clip(fbm(P * f, self.seed + 501, 3) * 1.8, -1, 1)
        grid = base[None, None, None] * (1 - n[..., None]) + alt[None, None, None] * n[..., None]
        T = mi.ScalarTransform4f
        return {"type": "gridvolume", "grid": mi.VolumeGrid(np.ascontiguousarray(grid.astype(np.float32))),
                "filter_type": "trilinear", "wrap_mode": "clamp",
                "to_world": T().translate(lo.tolist()).scale((hi - lo).tolist())}

    # ---------- radius functions ----------
    def _core_r(self, o, sig, layout, t):
        r0, amp, freq, spd = float(o["radius"]), float(o.get("noise", {}).get("amp", 0.04)), \
            float(o.get("noise", {}).get("freq", 2.5)), float(o.get("noise", {}).get("speed", 0.3))
        bulge, seed = float(o.get("bulge", 0.12)), self.seed + 11
        fine = float(o.get("noise", {}).get("fine_amp", 0.0))

        def fn(s, th, P):
            r = r0 * (1 + amp * fbm(P * freq + np.array([0, 0, t * spd]), seed)
                      + fine * fbm(P * 9.0 + np.array([0, t * spd, 0]), seed + 3, 2))
            if sig is not None and layout is not None:
                acts = [(sig.node_act(k, t), c) for k, c in enumerate(layout["nodes"])]
                for a, c in acts:
                    if a > 1e-3:
                        r = r * (1 + bulge * a * gauss(s - c, layout["gap"] * 0.6))
                r = r * (1 + 0.04 * np.clip(sig.profile(s, t), 0, 1.5))
            return r
        return fn

    def _sheath_r(self, o, a, b, sig, t, seed_off=0):
        R = float(o["radius"]); taper = float(o.get("taper", 0.35)); shape = o.get("end_shape", "spindle")
        nz = o.get("noise", {}); amp, freq, spd = float(nz.get("amp", 0.035)), float(nz.get("freq", 1.8)), float(nz.get("speed", 0.25))
        sp = o.get("spiral", {}); samp, wraps, pitch = float(sp.get("amp", 0.006)), float(sp.get("wraps", 3)), float(sp.get("pitch", 0.09))
        breathe = float(o.get("breathe", 0.012)); seed = self.seed + 23 + seed_off
        fine, ffreq = float(nz.get("fine_amp", 0.0)), float(nz.get("fine_freq", 7.0))
        # optional organic irregularity (all off by default): every segment gets its own size, end shapes, bend, waist
        irr = o.get("irregular") or {}
        rng = np.random.default_rng(seed * 7 + 3)
        R = R * (1 + float(irr.get("radius_jitter", 0.0)) * rng.uniform(-1, 1))
        tj = float(irr.get("taper_jitter", 0.0))
        ta, tb = taper * (1 + tj * rng.uniform(-1, 1)), taper * (1 + tj * rng.uniform(-1, 1))
        bend, bphi = float(irr.get("bend", 0.0)) * rng.uniform(0.4, 1.0), rng.uniform(0, 2 * np.pi)
        pinch, pn, pph = float(irr.get("pinch", 0.0)), rng.integers(1, 3), rng.uniform(0, 2 * np.pi)
        flat, fphi = float(irr.get("flatten", 0.0)) * rng.uniform(0.3, 1.0), rng.uniform(0, np.pi)
        st = o.get("striations") or {}   # wrapped-lamella ridges as real geometry
        s_amp, s_pitch, s_wr, s_warp, s_sharp = (float(st.get("amp", 0.0)), float(st.get("pitch", 0.12)),
                                                 float(st.get("wraps", 1)), float(st.get("warp", 0.5)), float(st.get("sharp", 0.6)))
        pr = o.get("paranode") or {}     # scalloped paranodal loops where the wrap ends at each node
        p_amp, p_rings, p_w = float(pr.get("amp", 0.0)), float(pr.get("rings", 3)), float(pr.get("width", 0.4))
        bl = o.get("blebs") or {}        # mid-scale soft lumps (cytoplasmic pockets)
        b_amp, b_freq = float(bl.get("amp", 0.0)), float(bl.get("freq", 3.0))

        def fn(s, th, P):
            x = np.minimum(s - a, b - s)
            tp = np.where(s - a < b - s, ta, tb)
            q = np.clip(x / tp, 0, 1)
            prof = np.sqrt(np.clip(q * (2 - q), 0, 1)) if shape == "round" else (q * q * (3 - 2 * q)) ** 0.45
            r = R * prof * (1 + amp * fbm(P * freq + np.array([0, 0, t * spd]), seed)
                            + fine * fbm(P * ffreq + np.array([t * spd * 0.5, 0, 0]), seed + 5, 2)
                            + breathe * np.sin(2 * np.pi * 0.25 * t + s * 0.9))
            r = r + samp * prof * np.sin(wraps * th + 2 * np.pi * s / pitch)
            if pinch or bend or flat:
                u = np.clip((s - a) / max(b - a, 1e-6), 0, 1)
                r = r * (1 + pinch * np.sin(np.pi * pn * u + pph) * np.sin(np.pi * u))
                r = r + R * prof * (bend * np.cos(th - bphi) * np.sin(np.pi * u) + flat * np.cos(2 * (th - fphi)))
            if b_amp:
                r = r + R * b_amp * prof * np.maximum(fbm(P * b_freq + np.array([0, t * 0.12, 0]), seed + 41, 2), 0) ** 1.5 * 2
            if s_amp:
                warp = s_warp * fbm(P * 1.3 + np.array([0, 0, t * 0.05]), seed + 9, 2)
                ridge = np.abs(np.sin(np.pi * (s / s_pitch) + s_wr * th * 0.5 + warp)) ** s_sharp - 0.6
                r = r + s_amp * q ** 0.5 * ridge
            if p_amp:
                e = np.clip(x / p_w, 0, 1)
                r = r + R * p_amp * (1 - e) * np.sin(np.pi * p_rings * e) ** 2 * (1 + 0.5 * fbm(P * 6, seed + 13, 1))
            if sig is not None:
                r = r * (1 + 0.025 * np.clip(sig.profile(s, t), 0, 1.5))
            return np.maximum(r, 0.0)
        return fn

    def _emit_tex(self, curve, sig, t, color, strength, n=4096):
        import mitsuba as mi
        s = np.linspace(0, curve.L, n)
        prof = sig.profile(s, t)
        if prof.max() < 1e-4:
            return None, prof
        img = (np.asarray(color, np.float32)[None, None, :] * float(strength) * prof[None, :, None]).astype(np.float32)
        return mi.Bitmap(img), prof

    # ---------- build ----------
    def build(self, t, size, spp, sampler_seed, tmp, sss=True, integrator=None, cam=None):
        import mitsuba as mi
        T = mi.ScalarTransform4f
        mats = self.materials(sss)
        cam = cam or self.camera(t)
        W, H = size
        scene = {"type": "scene",
                 "integrator": integrator or {"type": "volpath", "max_depth": int(self.P.get("quality", {}).get("max_depth", 24)), "rr_depth": 8},
                 "sensor": {"type": "thinlens", "fov": cam["fov"], "fov_axis": "x", "aperture_radius": cam["aperture"],
                            "focus_distance": cam["focus"],
                            "to_world": T().look_at(origin=cam["pos"].tolist(), target=cam["look"].tolist(), up=[0, 1, 0]),
                            "film": {"type": "hdrfilm", "width": W, "height": H, "pixel_format": "rgb", "rfilter": {"type": "box"}},
                            "sampler": {"type": "independent", "sample_count": int(spp), "seed": int(sampler_seed)}}}
        self._lights(scene, cam)
        n = [0]

        def add(key, V, N, UV, F, mat, emitter=None, exterior=None):
            if len(F) == 0:
                return
            p = write_ply(os.path.join(tmp, f"{key}.ply"), V, N, UV, F)
            bsdf, med, _ = mats[mat]
            d = {"type": "ply", "filename": p, "bsdf": bsdf, "face_normals": False}
            if med is not None:
                d["interior"] = med
            if exterior is not None:
                d["exterior"] = exterior
            if emitter is not None:
                d["emitter"] = emitter
            scene[f"{key}_{n[0]}"] = d
            n[0] += 1

        campos = cam["pos"]
        near = float(self.P.get("cull_distance", 14.0))
        for o in self.objects:
            kind = o["kind"]
            if kind == "tube":
                self._add_tube(o, t, add, mats, campos, near)
            elif kind == "sheath":
                self._add_sheath(o, self.curves[o["curve"]], self.sheaths[o["id"]], t, add, mats, o["id"], campos, near)
            elif kind == "channels":
                self._add_channels(o, t, add, campos, near)
            elif kind == "ions":
                self.ions(o, t, campos, near)
                w = float(self.P.get("quality", {}).get("ion_emitter_weight", 0.03))
                for i, (c, r, mat, glow, gs) in enumerate(self._last_ions):
                    d = {"type": "sphere", "center": c.tolist(), "radius": float(r), "bsdf": mats[mat][0]}
                    if gs > 1e-3:  # the ion itself glows: real emitter, seen through DOF and lighting its surroundings
                        d["emitter"] = {"type": "area", "radiance": _rgb(np.asarray(glow) * gs), "sampling_weight": w}
                    scene[f"ion_{o.get('id', 'ions')}_{i}"] = d
            elif kind == "motes":
                for i, (c, r) in enumerate(self.motes(o, t, campos)):
                    scene[f"mote_{i}"] = {"type": "sphere", "center": c.tolist(), "radius": float(r), "bsdf": mats[o["material"]][0]}
            elif kind == "blobs":
                rng = np.random.default_rng(self.seed + 101)
                for i, b in enumerate(o["items"]):
                    drift = np.asarray(b.get("drift", [0, 0, 0])) * t
                    V, N, UV, F = blob(np.asarray(b["center"]) + drift, b["radius"], seed=int(rng.integers(1e6)), t=t,
                                       amp=o.get("amp", 0.12), freq=o.get("freq", 1.6), speed=o.get("speed", 0.25),
                                       stretch=b.get("stretch", (1, 1, 1)))
                    add(f"blob{i}", V, N, UV, F, b.get("material", o["material"]))
        for (o, cv, lay, j) in self.fibers:
            core = {**o.get("core", {}), "curve": None}
            sh = o.get("sheath", {})
            fn = self._core_r({"radius": core.get("radius", 0.28), "noise": core.get("noise", {}), "bulge": 0}, None, None, t)
            for s0, s1 in self._visible_ranges(cv, campos, near * 1.6):
                add(f"fib{j}core", *tube(cv, s0, s1, fn, per_unit=12, sides=28), core.get("material", "core"))
            self._add_sheath({**sh, "material": sh.get("material", "myelin_far")}, cv, lay, t, add, mats, f"fib{j}", campos,
                             near * 1.6, per_unit=14, sides=36, fiber=True)
        return scene

    def _visible_ranges(self, curve, campos, near):
        d = np.linalg.norm(curve.P - campos, axis=1)
        idx = np.where(d < near)[0]
        if len(idx) == 0:
            return []
        return [(float(curve.s[idx[0]]), float(curve.s[idx[-1]]))]

    def _lights(self, scene, cam):
        import mitsuba as mi
        T = mi.ScalarTransform4f
        w = self.P.get("world", {})
        env = w.get("env", {})
        top, hor, bot = (np.asarray(env.get(k, d), np.float32) for k, d in
                         (("top", [0.05, 0.12, 0.2]), ("horizon", [0.02, 0.05, 0.09]), ("bottom", [0.01, 0.015, 0.03])))
        Hh, Ww = 64, 128
        v = np.linspace(0, 1, Hh)[:, None, None]  # 0 = +y (up)
        col = np.where(v < 0.5, top * (1 - v * 2) + hor * (v * 2), hor * (2 - v * 2) + bot * (v * 2 - 1))
        img = np.broadcast_to(col, (Hh, Ww, 3)).astype(np.float32) * float(env.get("strength", 1.0))
        scene["env"] = {"type": "envmap", "bitmap": mi.Bitmap(np.ascontiguousarray(img))}
        for i, L in enumerate(self.P.get("lights", [])):
        # rect area light facing its target
            sz = L.get("size", [3, 3])
            scene[f"light{i}"] = {"type": "rectangle",
                                  "to_world": T().look_at(origin=L["pos"], target=L["look"], up=[0, 1, 0]).scale([sz[0] / 2, sz[1] / 2, 1]),
                                  "emitter": {"type": "area", "radiance": _rgb(np.asarray(L["color"]) * float(L.get("power", 5)))},
                                  "bsdf": {"type": "diffuse", "reflectance": _rgb([0, 0, 0])}}

    def _add_tube(self, o, t, add, mats, campos, near):
        import mitsuba as mi
        curve = self.curves[o["curve"]]
        sig = self.signals.get(o.get("emission_from")) if o.get("emission_from") else None
        layout = self.sheaths.get(o.get("sheath")) if o.get("sheath") else None
        fn = self._core_r(o, sig, layout, t)
        emit = o.get("emission", {})
        tex, prof = (None, None)
        if sig is not None:
            tex, prof = self._emit_tex(curve, sig, t, emit.get("color", [0.4, 0.8, 1.0]), emit.get("strength", 8.0))
        ranges = self._visible_ranges(curve, campos, near)
        if not ranges:
            return
        lo, hi = ranges[0]
        # split into pieces: inside each sheath segment (exterior = sheath medium) and outside
        cuts = [(lo, hi, None)]
        sh_mat = None
        if layout is not None:
            sh = next(x for x in self.objects if x.get("id") == o["sheath"])
            sh_mat = mats[sh["material"]][1]
            cuts, cur = [], lo
            for a, b in layout["segs"]:
                if b <= lo or a >= hi:
                    continue
                a2, b2 = max(a, lo), min(b, hi)
                if a2 > cur:
                    cuts.append((cur, a2, None))
                cuts.append((a2, b2, sh_mat))
                cur = b2
            if cur < hi:
                cuts.append((cur, hi, None))
        for i, (a, b, med) in enumerate(cuts):
            if b - a < 1e-3:
                continue
            V, N, UV, F = tube(curve, a, b, fn, per_unit=float(o.get("per_unit", 48)), sides=int(o.get("sides", 64)))
            em = None
            if tex is not None:
                ss = np.linspace(a, b, 64)
                if np.interp(ss, np.linspace(0, curve.L, len(prof)), prof).max() > 2e-3:
                    em = {"type": "area", "radiance": {"type": "bitmap", "bitmap": tex, "raw": True, "wrap_mode": "clamp",
                                                         "filter_type": "bilinear"}}
            add(f"{o['id']}{i}", V, N, UV, F, o["material"], emitter=em, exterior=med)

    def _add_sheath(self, o, curve, layout, t, add, mats, key, campos, near, per_unit=None, sides=None, fiber=False):
        import mitsuba as mi
        per_unit = float(per_unit or o.get("per_unit", 48)); sides = int(sides or o.get("sides", 96))
        sig = None if fiber else (self.signals.get(o.get("signal")) if o.get("signal") else None)
        for i, (a, b) in enumerate(layout["segs"]):
            mid = curve.point(0.5 * (a + b))
            if np.linalg.norm(mid - campos) > near + (b - a):
                continue
            fn = self._sheath_r(o, a, b, sig, t, seed_off=i * 7 + zlib.crc32(key.encode()) % 97)
            V, N, UV, F = tube(curve, a, b, fn, per_unit=per_unit, sides=sides, caps=True)
            em = None
            gl = o.get("glow_through")
            if sig is not None and gl and mats[o["material"]][1] is None:  # no real SSS: fake light bleeding through
                tex, prof = self._emit_tex(curve, sig, t, gl.get("color", [0.4, 0.8, 1.0]), gl.get("strength", 0.6))
                if tex is not None:
                    em = {"type": "area", "radiance": {"type": "bitmap", "bitmap": tex, "raw": True, "wrap_mode": "clamp"}}
            add(f"{key}seg{i}", V, N, UV, F, o["material"], emitter=em)

    def channel_points(self, o, k, c):
        sh = self.sheaths[o["sheath"]]
        curve = self.curves[next(x["curve"] for x in self.objects if x.get("id") == o["sheath"])]
        rng = np.random.default_rng(self.seed * 31 + k * 7919 + 5)
        n = int(o.get("per_node", 12))
        th = rng.uniform(0, 2 * np.pi, n)
        s = c + rng.uniform(-0.38, 0.38, n) * sh["gap"]
        r0 = float(o.get("core_radius", 0.3))
        P = curve.point(s, th, r0 * 0.98)
        Pc = curve.point(s, th, 0.0)
        nrm = (P - Pc) / np.linalg.norm(P - Pc, axis=1, keepdims=True)
        return P, nrm, curve

    def _add_channels(self, o, t, add, campos, near):
        sh = self.sheaths[o["sheath"]]
        sig = self.signals.get(o.get("signal")) if o.get("signal") else None
        for k, c in enumerate(sh["nodes"]):
            P, nrm, curve = self.channel_points(o, k, c)
            if np.linalg.norm(P[0] - campos) > near:
                continue
            act = sig.node_act(k, t) if sig else 0.0
            sz = float(o.get("size", 1.0))
            parts = [torus_on(P[j], nrm[j], 0.045 * sz * (1 + 0.45 * act), 0.03 * sz, seed=k * 100 + j, t=t,
                              amp=float(o.get("lumpy", 0.25)))
                     for j in range(len(P))]
            add(f"chan{k}", *merge(parts), o["material"])

    def ions(self, o, t, campos, near):
        """Ion positions: wander around a node, stream into channels when the node fires (direction in),
        or leave through them afterwards (direction out). Returns [(center, radius, material)]."""
        out = []
        chan_spec = next(x for x in self.objects if x["kind"] == "channels" and x["sheath"] == o["sheath"])
        sig = self.signals[o["signal"]]
        r0 = float(chan_spec.get("core_radius", 0.3))
        for k, c in enumerate(self.sheaths[o["sheath"]]["nodes"]):
            P, nrm, curve = self.channel_points(chan_spec, k, c)
            if np.linalg.norm(P[0] - campos) > near:
                continue
            Tk = sig.arrival(k)
            for si, sp in enumerate(o["species"]):
                rng = np.random.default_rng(self.seed * 13 + k * 101 + si * 7)
                n = int(sp.get("per_node", 24))
                th = rng.uniform(0, 2 * np.pi, n)
                ds = rng.uniform(-1, 1, n) * float(sp.get("spread_s", 0.55))
                rad = r0 + rng.uniform(*sp.get("radial", [0.12, 0.75]), n)
                ch = rng.integers(0, len(P), n)
                delay = rng.uniform(0, float(sp.get("stagger_s", 0.3)), n)
                rr = float(sp.get("radius", 0.022)) * rng.uniform(0.8, 1.2, n)
                home = curve.point(c + ds, th, rad)
                wob = float(sp.get("wander", 0.08))
                noise = np.stack([fbm(np.stack([np.full(n, t * 0.35 + q * 9.1), home[:, 0], home[:, 1]], 1), 77 + q) for q in range(3)], 1)
                wander = home + wob * noise * 2.0
                dur = float(sp.get("travel_s", 0.5))
                mouth = P[ch] + nrm[ch] * 0.07
                inside = P[ch] - nrm[ch] * 0.12
                if sp.get("direction", "in") == "in":
                    g = np.clip((t - Tk - delay) / dur, 0, 1) if np.isfinite(Tk) else np.zeros(n)
                    g1, g2 = ease(g / 0.75), ease((g - 0.75) / 0.25)
                    pos = wander * (1 - g1[:, None]) + mouth * g1[:, None]
                    pos = pos * (1 - g2[:, None]) + inside * g2[:, None]
                    size = rr * (1 - ease((g - 0.8) / 0.2))
                    moving = np.sin(np.pi * np.clip(g, 0, 1)) ** 0.5
                else:
                    lag = float(sp.get("after_s", 0.35))
                    g = np.clip((t - Tk - lag - delay) / (dur * 1.6), 0, 1) if np.isfinite(Tk) else np.zeros(n)
                    e = ease(g)
                    pos = inside * (1 - e[:, None]) + wander * e[:, None]
                    size = rr * ease(g / 0.15)
                    moving = np.sin(np.pi * np.clip(g, 0, 1)) ** 0.5
                idle = float(sp.get("idle_glow", 0.25))
                for j in range(n):
                    if size[j] > 1e-3:
                        gs = float(sp.get("glow_strength", 1.0)) * (idle + (1 - idle) * moving[j])
                        out.append((pos[j], size[j], sp["material"], sp.get("glow", [1, 0.6, 0.2]), gs))
        self._last_ions = out
        return [(p, r, m) for p, r, m, *_ in out]

    def motes(self, o, t, campos):
        rng = np.random.default_rng(self.seed + 999)
        n = int(o.get("count", 300))
        lo, hi = np.asarray(o["box"][0], np.float64), np.asarray(o["box"][1], np.float64)
        base = rng.uniform(lo, hi, (n, 3))
        r = rng.uniform(*o.get("radius", [0.006, 0.02]), n)
        flow = np.asarray(o.get("flow", [0.05, 0.01, 0.0]))
        nz = np.stack([fbm(np.stack([np.full(n, t * 0.2 + q * 5.3), base[:, 0] * 0.5, base[:, 2] * 0.5], 1), 300 + q, 2) for q in range(3)], 1)
        pos = base + flow * t + nz * float(o.get("drift", 0.35))
        keep = np.linalg.norm(pos - campos, axis=1) < float(o.get("max_dist", 9.0))
        return [(pos[i], r[i]) for i in np.where(keep)[0]]
