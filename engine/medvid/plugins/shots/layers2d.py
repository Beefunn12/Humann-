"""layers2d: the "v5 method" as a generic shot type. A photoreal plate + cutout layers, each moving or
changing shape by ONE driver: warps of the plate (inflate, bulge/squeeze a tube, travelling squeeze waves,
shock rings, heartbeat), layers sliding along paths / growing / spinning / shattering, closed-form particle
systems, contact shadow + light wrap so layers sit in the plate's light, depth-of-field from a real depth
map, and a per-frame depth buffer so the engine's parallax camera moves near layers faster than far ones.
Nothing here knows a topic: coordinates are normalised to the plate image, sizes to its height."""
from __future__ import annotations
import os
from typing import Literal, Union
import numpy as np
import cv2
from pydantic import BaseModel, Field
from ..base import ShotPlugin
from ...core.plate import srgb_to_linear
from ...layers2d import assets
from ...layers2d.geometry import Polyline, heartbeat, smoothstep
from ...layers2d.warps import WarpField
from ...layers2d.layers import to_premult_linear, place, over, Shatter
from ...layers2d.particles import ParticleSystem, blob_sprite

Num = Union[float, str]  # a number or the name of a driver


class Src(BaseModel):
    split: bool = False                                # cut this layer out of the plate (matte in roi + inpaint)
    roi: tuple[float, float, float, float] | None = None
    sprite: str | None = None                          # or an RGBA asset (generated cutout)
    height: float = 0.2                                # sprite height as a fraction of plate height


class Motion(BaseModel):
    pos: tuple[float, float] | None = None             # fixed centre (default: where the split came from)
    path: list[tuple[float, float]] | None = None      # or move along a polyline...
    tube: str | None = None                            # ...or along a tube's centreline
    along: Num = 0.0                                   # 0..1 position on path/tube (driver)
    offset: tuple[float, float] = (0.0, 0.0)           # extra offset, fraction of plate height
    scale: Num = 1.0
    rot: Num = 0.0
    spin_dps: float = 0.0
    roll: bool = False                                 # rotate as it travels (rolling object)
    pulse_bpm: float = 0.0                             # heartbeat scale pulse
    pulse_amp: float = 0.0
    wobble: float = 0.0                                # gentle drift, fraction of plate height
    opacity: Num = 1.0


class ShatterSpec(BaseModel):
    n: int = 12
    crack: Num = 0.0
    apart: Num = 0.0
    spread: float = 1.2
    spin_deg: float = 140.0


class LayerSpec(BaseModel):
    id: str
    src: Src
    motion: Motion = Motion()
    z: float = Field(0.7, ge=0, le=1)                  # depth, 1 = nearest (parallax + DOF)
    clip: str | None = None                            # keep inside this tube's visible lumen (containment)
    shadow: float = 0.35
    wrap: float = 0.25
    blur: float = 0.0                                  # extra defocus px (at 1080p)
    shatter: ShatterSpec | None = None
    motion_blur: bool = True


class TubeSpec(BaseModel):
    path: list[tuple[float, float]]
    half_width: float = 0.06                           # lumen half-width, fraction of plate height
    reach: float = 2.2                                 # warp reach across the tube, in half-widths
    window: tuple[float, float] = (0.0, 1.0)           # visible part of the lumen (fractions of path length)
    soft: float = 0.03


class WarpSpec(BaseModel):
    type: Literal["radial", "bulge", "peristalsis", "ripple", "pulse", "displace"]
    tube: str | None = None
    center: tuple[float, float] | None = None
    follow: str | None = None                          # centre/position follows this layer
    radius: float = 0.15
    amount: Num = 0.0
    sigma: float = 0.06
    offset: float = 0.0                                # along-tube offset from `follow`, fraction of height
    speed: float = 0.25                                # peristalsis/ripple speed, plate heights per second
    wavelength: float = 0.6
    width: float = 0.05
    starts: list[float] = []                           # ripple start times (s) or fractions if <=1 and frac=True
    frac: bool = False
    bpm: float = 72.0
    glow: float = 0.06
    vec: tuple[float, float] = (0.0, 0.0)


class ParticleSpec(BaseModel):
    id: str
    kind: Literal["flow", "converge", "burst"] = "flow"
    sprite: str = "blob"                               # blob | layer:<id> | asset path
    color: tuple[float, float, float] = (0.9, 0.8, 0.4)
    count: int = 40
    size: float = 0.02
    path: list[tuple[float, float]] | None = None
    tube: str | None = None
    half_width: float | None = None
    speed: float = 0.15
    target: tuple[float, float] | None = None
    target_layer: str | None = None
    from_radius: tuple[float, float] = (0.25, 0.6)
    center: tuple[float, float] | None = None
    center_layer: str | None = None
    reach: float = 0.3
    gravity: float = 0.0
    depth: tuple[float, float] = (0.3, 0.9)
    focus: float = 0.7
    dof: float = 6.0
    k: Num = 1.0
    clip: str | None = None
    stagger: float = 0.5
    spin_dps: float = 40.0
    opacity: float = 1.0
    fade: bool = True
    front: bool = False                                # draw in front of the layers


class Params(BaseModel):
    plate: str = "plate"                               # key in shot.assets
    focus: Num = 0.6                                   # plate DOF focus depth
    dof: float = 0.0                                   # plate blur px (1080p) at |depth - focus| = 0.5
    tubes: dict[str, TubeSpec] = {}
    warps: list[WarpSpec] = []
    layers: list[LayerSpec] = []
    particles: list[ParticleSpec] = []
    breathe: float = 0.0                               # slow living drift of the whole plate (fraction of height)
    sentence: str | None = None


class Layers2D(ShotPlugin):
    name = "layers2d"
    version = "0.1.0"
    Params = Params

    # ---------- setup ----------
    def setup(self):
        p, base = self.p, self.base_dir
        plate_rel = self.shot.assets.get(p.plate, p.plate)
        plate_path = os.path.join(base, plate_rel)
        self.os = 1.15
        CW, CH = int(self.size[0] * self.os) // 2 * 2, int(self.size[1] * self.os) // 2 * 2
        self.CW, self.CH = CW, CH
        img = cv2.imread(plate_path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(plate_path)
        self.ph, self.pw = img.shape[:2]
        self.k = max(CW / self.pw, CH / self.ph)
        self.ox, self.oy = (self.pw * self.k - CW) / 2, (self.ph * self.k - CH) / 2
        self.H = self.ph * self.k                       # "plate height" in canvas px (unit for sizes)
        self.res_k = self.size[1] / 1080.0              # blur px given at 1080p
        splits = [{"id": L.id, "roi": list(L.src.roi or (0, 0, 1, 1))} for L in p.layers if L.src.split]
        self.layer_meta = {}
        if splits:
            clean_p, out = assets.split_shot(self.shot.id, plate_path, splits, base)
            src_path = clean_p
            for lid, (lp, meta) in out.items():
                self.layer_meta[lid] = (lp, meta)
        else:
            src_path = plate_path
        self.plate = self._load_canvas_rgb(src_path)
        try:
            dpath = assets.depth_for(src_path, base)
            d = assets.read_depth(dpath)
        except Exception:  # pragma: no cover - depth is a nicety, never a blocker
            d = np.full((self.ph, self.pw), 0.5, np.float32)
        self.depth0 = self._to_canvas(d, interp=cv2.INTER_LINEAR)
        self.plate = self._plate_dof(self.plate, self.depth0)
        self.wf = WarpField(CH, CW, step=2)
        # tubes: centreline in canvas px, lumen masks (full res, once)
        self.tubes = {}
        for name, T in p.tubes.items():
            pts = [self.to_px(q) for q in T.path]
            poly = Polyline(pts)
            self.tubes[name] = (T, pts, poly)
        self._lumen = {}
        # layers
        self.layers = {}
        for L in p.layers:
            if L.src.split:
                lp, meta = self.layer_meta[L.id]
                rgba = assets._read_rgba(lp)
                spr = cv2.resize(rgba, (max(2, int(rgba.shape[1] * self.k)), max(2, int(rgba.shape[0] * self.k))),
                                 interpolation=cv2.INTER_CUBIC)
                home = self.to_px(meta["center"])
            else:
                sp = assets.clean_sprite(os.path.join(base, L.src.sprite), base)
                rgba = assets._read_rgba(sp)
                hpx = L.src.height * self.H
                kk = hpx / rgba.shape[0]
                spr = cv2.resize(rgba, (max(2, int(rgba.shape[1] * kk)), max(2, int(hpx))), interpolation=cv2.INTER_AREA)
                home = self.to_px(L.motion.pos or (0.5, 0.5))
            pm = to_premult_linear(spr)
            if L.blur > 0:
                pm = cv2.GaussianBlur(cv2.copyMakeBorder(pm, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=0), (0, 0),
                                      L.blur * self.res_k)
            sh = Shatter(pm, L.shatter.n, self.seed % 9973) if L.shatter else None
            self.layers[L.id] = {"spec": L, "img": pm, "home": home, "shatter": sh}
        # particles
        self.parts = []
        for i, P in enumerate(p.particles):
            spec = P.model_dump()
            if P.tube and not P.path:
                T, pts, poly = self.tubes[P.tube]
                spec["path"] = [self.to_norm(q) for q in pts]
                spec["half_width"] = (P.half_width if P.half_width is not None else T.half_width * 0.8)
            elif spec.get("half_width") is None:
                spec["half_width"] = 0.04
            if P.sprite == "blob":
                spr = blob_sprite(96, srgb_to_linear(np.array(P.color, np.float32)), seed=self.seed + i)
            elif P.sprite.startswith("layer:"):
                spr = self.layers[P.sprite.split(":", 1)[1]]["img"]
            else:
                spr = to_premult_linear(assets._read_rgba(assets.clean_sprite(os.path.join(base, P.sprite), base)))
            self.parts.append((P, ParticleSystem(spec, spr, (CH, CW), self.seed + 101 * i, self.to_px)))
        self._depth = self.depth0

    # ---------- coordinate helpers ----------
    def to_px(self, q):
        return (q[0] * self.pw * self.k - self.ox, q[1] * self.ph * self.k - self.oy)

    def to_norm(self, xy):
        return ((xy[0] + self.ox) / (self.pw * self.k), (xy[1] + self.oy) / (self.ph * self.k))

    def _to_canvas(self, img, interp=cv2.INTER_AREA):
        big = cv2.resize(img, (int(np.ceil(self.pw * self.k)), int(np.ceil(self.ph * self.k))), interpolation=interp)
        x0, y0 = int(round(self.ox)), int(round(self.oy))
        return big[y0:y0 + self.CH, x0:x0 + self.CW].astype(np.float32)

    def _load_canvas_rgb(self, path):
        rgb = cv2.cvtColor(cv2.imread(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        interp = cv2.INTER_CUBIC if self.k > 1 else cv2.INTER_AREA
        return srgb_to_linear(self._to_canvas(rgb, interp) / 255.0)

    def _plate_dof(self, plate, depth):
        dof = self.p.dof * self.res_k
        focus = self.p.focus if isinstance(self.p.focus, (int, float)) else 0.6
        if dof <= 0.3:
            return plate
        levels = [plate] + [cv2.GaussianBlur(plate, (0, 0), dof * f) for f in (0.5, 1.0)]
        b = np.clip(np.abs(depth - focus) / 0.5, 0, 1)[..., None] * 2  # 0..2
        lo = np.clip(np.floor(b), 0, 1).astype(np.int32)
        f = b - lo
        out = np.where(lo == 0, levels[0] * (1 - f) + levels[1] * f, levels[1] * (1 - f) + levels[2] * f)
        return out.astype(np.float32)

    def val(self, v, t, default=0.0):
        if isinstance(v, str):
            return self.driver(v, t, default)
        return float(v)

    # ---------- layer state ----------
    def layer_state(self, lid: str, t: float):
        L = self.layers[lid]
        m: Motion = L["spec"].motion
        cx, cy = L["home"]
        tangent = None
        if m.path or m.tube:
            if m.tube:
                poly = self.tubes[m.tube][2]
            else:
                poly = Polyline([self.to_px(q) for q in m.path])
            u = self.val(m.along, t)
            (cx, cy), tangent = poly.at_frac(u)
        cx += m.offset[0] * self.H
        cy += m.offset[1] * self.H
        if m.wobble:
            ph = self.seed % 100
            cx += m.wobble * self.H * np.sin(0.9 * t + ph)
            cy += m.wobble * self.H * 0.7 * np.sin(1.3 * t + 2 * ph)
        sc = self.val(m.scale, t, 1.0)
        if m.pulse_amp:
            sc *= 1 + m.pulse_amp * heartbeat(t, m.pulse_bpm or 72)
        rot = self.val(m.rot, t) + m.spin_dps * t
        if m.roll and (m.path or m.tube):
            u = self.val(m.along, t)
            poly = self.tubes[m.tube][2] if m.tube else Polyline([self.to_px(q) for q in m.path])
            r = 0.5 * L["img"].shape[0] * sc
            rot += np.degrees(u * poly.length / max(r, 1))
        return float(cx), float(cy), float(sc), float(rot), self.val(m.opacity, t, 1.0)

    def layer_pos(self, lid: str, t: float):
        cx, cy, *_ = self.layer_state(lid, t)
        return cx / self.CW, cy / self.CH

    def _tube_s_of(self, tube: str, xy):
        poly = self.tubes[tube][2]
        best, bs = 1e18, 0.0
        for i in range(len(poly.seglen)):
            a, d = poly.p[i], poly.dir[i]
            tt = np.clip((xy[0] - a[0]) * d[0] + (xy[1] - a[1]) * d[1], 0 if i else -1e9, poly.seglen[i] if i < len(poly.seglen) - 1 else 1e9)
            q = a + d * tt
            dist = np.hypot(*(np.asarray(xy) - q))
            if dist < best:
                best, bs = dist, poly.cum[i] + tt
        return float(bs)

    def lumen(self, name: str):
        if name not in self._lumen:
            T, pts, poly = self.tubes[name]
            S, N, _, _ = poly.coords(self.CH, self.CW, 1.0)
            hw = T.half_width * self.H
            soft = max(2.0, T.soft * self.H)
            L = poly.length
            m = smoothstep(hw, hw - soft, np.abs(N)) * smoothstep(T.window[0] * L, T.window[0] * L + soft, S) * \
                smoothstep(T.window[1] * L, T.window[1] * L - soft, S)
            self._lumen[name] = m.astype(np.float32)
        return self._lumen[name]

    # ---------- frame ----------
    def frame(self, t: float) -> np.ndarray:
        p, wf, H = self.p, self.wf, self.H
        wf.reset()
        states = {lid: self.layer_state(lid, t) for lid in self.layers}
        log = {"t": round(t, 4)}
        for w in p.warps:
            amt = self.val(w.amount, t)
            if w.follow:
                c = states[w.follow][:2]
            else:
                c = self.to_px(w.center or (0.5, 0.5))
            if w.type == "radial":
                wf.radial(c, w.radius * H, amt)
            elif w.type == "pulse":
                wf.pulse(c, w.radius * H, heartbeat(t, w.bpm), amt)
            elif w.type == "displace":
                wf.displace(c, w.radius * H, (w.vec[0] * H * amt, w.vec[1] * H * amt))
            elif w.type in ("bulge", "peristalsis"):
                T, pts, poly = self.tubes[w.tube]
                hw, reach = T.half_width * H, T.half_width * H * T.reach
                if w.type == "bulge":
                    s0 = (self._tube_s_of(w.tube, c) if w.follow else self._tube_s_of(w.tube, c)) + w.offset * H
                    wf.tube_bulge(w.tube, pts, s0, w.sigma * H, hw, reach, amt)
                    log[f"bulge_{w.tube}_s"] = round(s0, 1)
                else:
                    s_max = None
                    if w.follow:
                        s_max = self._tube_s_of(w.tube, c) + w.offset * H
                    wf.peristalsis(w.tube, pts, t, w.speed * H, w.wavelength * H, w.sigma * H, hw, reach, amt,
                                   s_max=s_max)
            elif w.type == "ripple":
                starts = [s * self.shot.duration_s if w.frac else s for s in w.starts]
                r0 = float(np.hypot(self.CW, self.CH)) * 0.6
                wf.ripple(c, t, starts, w.speed * H, r0, w.width * H, amt, w.glow)
            log[f"w_{w.type}"] = round(amt, 4)
        if p.breathe:
            wf.displace(self.to_px((0.5, 0.5)), 0.8 * H, (0, p.breathe * H * np.sin(2 * np.pi * t / 4.0)))
        maps = wf.maps() if wf.active() else None
        img = wf.apply(self.plate, maps) if maps is not None else self.plate.copy()
        depth = wf.apply(self.depth0, maps) if maps is not None else self.depth0.copy()
        lm = wf.light_map()
        if lm is not None:
            img = img * (1 + lm[..., None])
        warped_lumen = {}

        def clip_mask(name):
            if name is None:
                return None
            if name not in warped_lumen:
                m = self.lumen(name)
                warped_lumen[name] = wf.apply(m, maps) if maps is not None else m
            return warped_lumen[name]

        for P, ps in self.parts:
            if not P.front:
                self._draw_particles(img, P, ps, t, states, clip_mask(P.clip))
        for lid in sorted(self.layers, key=lambda k: self.layers[k]["spec"].z):
            self._draw_layer(img, depth, lid, t, states[lid], clip_mask(self.layers[lid]["spec"].clip), log)
        for P, ps in self.parts:
            if P.front:
                self._draw_particles(img, P, ps, t, states, clip_mask(P.clip))
        self._depth = depth
        self.truth.append(log)
        return img

    def frame_depth(self):
        return self._depth

    def _draw_particles(self, img, P, ps, t, states, mask):
        if P.target_layer:
            ps.s["target"] = self.to_norm(states[P.target_layer][:2])
        if P.center_layer:
            ps.s["center"] = self.to_norm(states[P.center_layer][:2])
        ps.draw(img, t, self.val(P.k, t, 1.0), mask)

    def _draw_layer(self, img, depth, lid, t, st, mask, log):
        L = self.layers[lid]
        spec: LayerSpec = L["spec"]
        cx, cy, sc, rot, op = st
        log[f"{lid}"] = [round(cx / self.CW, 4), round(cy / self.CH, 4), round(sc, 4), round(rot, 2)]
        if op <= 0.001 or sc <= 1e-3:
            return
        pieces = [(L["img"], 0.0, 0.0, 0.0)]
        if L["shatter"] is not None:
            crack = self.val(spec.shatter.crack, t)
            apart = self.val(spec.shatter.apart, t)
            log[f"{lid}_crack"], log[f"{lid}_apart"] = round(crack, 4), round(apart, 4)
            if apart <= 0.002:
                pieces = [(L["shatter"].cracked(L["img"], crack), 0.0, 0.0, 0.0)]
            else:
                pieces = [(im, dx, dy, r) for im, dx, dy, r in L["shatter"].pieces(apart, spec.shatter.spread,
                                                                                spec.shatter.spin_deg)]
        # sub-frame motion blur when the layer moves fast
        n_sub = 1
        if spec.motion_blur:
            dt = 0.5 / self.fps
            a, b = self.layer_state(lid, max(0.0, t - dt)), self.layer_state(lid, t + dt)
            if np.hypot(a[0] - b[0], a[1] - b[1]) > 3.0 or abs(a[3] - b[3]) > 4:
                n_sub = 4
        a_rad = np.deg2rad(rot)
        ca, sa = np.cos(a_rad), np.sin(a_rad)
        for im, dx, dy, r in pieces:
            ox, oy = (ca * dx - sa * dy) * sc, (sa * dx + ca * dy) * sc
            if n_sub == 1:
                res = place(im, (self.CH, self.CW), cx + ox, cy + oy, sc, rot + r)
                if res is None:
                    continue
                patch, x0, y0 = res
            else:
                acc = None
                for j in range(n_sub):
                    tj = t + (j / (n_sub - 1) - 0.5) / self.fps
                    sx, sy, ssc, srot, _ = self.layer_state(lid, max(0.0, tj))
                    res = place(im, (self.CH, self.CW), sx + ox, sy + oy, ssc, srot + r)
                    if res is None:
                        continue
                    pj, xj, yj = res
                    if acc is None:
                        acc = np.zeros((self.CH, self.CW, 4), np.float32)
                    acc[yj:yj + pj.shape[0], xj:xj + pj.shape[1]] += pj / n_sub
                if acc is None:
                    continue
                ys, xs = np.nonzero(acc[..., 3] > 1e-4)
                if len(xs) == 0:
                    continue
                x0, y0 = xs.min(), ys.min()
                patch = acc[y0:ys.max() + 1, x0:xs.max() + 1]
            self._composite(img, depth, patch, x0, y0, spec, op, mask)

    def _composite(self, img, depth, patch, x0, y0, spec, op, mask):
        h, w = patch.shape[:2]
        H = self.H
        a = patch[..., 3]
        if mask is not None:
            a = a * mask[y0:y0 + h, x0:x0 + w]
        pad = int(0.03 * H)
        X0, Y0 = max(0, x0 - pad), max(0, y0 - pad)
        X1, Y1 = min(self.CW, x0 + w + pad), min(self.CH, y0 + h + pad)
        A = np.zeros((Y1 - Y0, X1 - X0), np.float32)
        A[y0 - Y0:y0 - Y0 + h, x0 - X0:x0 - X0 + w] = a * op
        region = img[Y0:Y1, X0:X1]
        if spec.shadow > 0:  # contact shadow: soft, slightly down-right of the layer
            sh = cv2.GaussianBlur(A, (0, 0), 0.012 * H)
            sh = np.roll(np.roll(sh, int(0.006 * H), 0), int(0.004 * H), 1)
            region *= (1 - spec.shadow * np.clip(sh, 0, 1))[..., None]
        bg_blur = cv2.GaussianBlur(region, (0, 0), 0.01 * H) if spec.wrap > 0 else None
        p = patch.copy()
        if mask is not None:
            p *= mask[y0:y0 + h, x0:x0 + w, None]
        over(img, p, x0, y0, op)
        if bg_blur is not None:  # light wrap: plate light bleeds over the layer's edge
            edge = A * (1 - cv2.GaussianBlur(A, (0, 0), 0.008 * H))
            img[Y0:Y1, X0:X1] += spec.wrap * 2.0 * edge[..., None] * bg_blur
        dreg = depth[Y0:Y1, X0:X1]
        np.copyto(dreg, np.float32(spec.z), where=A > 0.5)
