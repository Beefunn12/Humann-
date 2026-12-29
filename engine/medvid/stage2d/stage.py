"""stage2d: the v5 compositing method as generic, topic-free data. A shot = one photoreal plate (or a warped /
revealed plate) + elements drawn in sRGB with Pillow, a 2-D camera (pan, zoom, roll), screen-space post
elements (labels, counters, spot, edge flash, riding sprites) and the v5 grade (saturation, contrast, highlight
bloom, vignette, cycling grain, fade). Every number may be an expression (see expr.py), so state machines such as
'inflate, then hold, then deflate and withdraw' are data, not code. Coordinates are canvas px (plate px * F) unless
an element says otherwise; tube elements work in the tube's axis coordinates (plate px)."""
from __future__ import annotations
import math
from collections import deque
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from .expr import ev, eval_vars, clamp, eout, lerp
from .assets import Assets
from .tube import Tube, TubeCells, TunnelCells, bumpf


def paste_c(canvas, s, cx, cy):
    canvas.alpha_composite(s, (int(cx - s.width / 2), int(cy - s.height / 2)))


def polyline_point(pts, k):
    """Prefix of a polyline up to fraction k of its length (a path that grows)."""
    pts = np.array(pts, np.float32)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    L = seg.sum()
    tgt = k * L
    acc = 0
    out = [tuple(pts[0])]
    for i, l in enumerate(seg):
        if acc + l >= tgt:
            f = (tgt - acc) / max(l, 1e-6)
            out.append(tuple(pts[i] + (pts[i + 1] - pts[i]) * f))
            return out
        acc += l
        out.append(tuple(pts[i + 1]))
    return out


def tube_line(d, pts, w, col=(150, 155, 165), hi=(235, 240, 245)):
    """A shiny cylinder seen side-on (wire, catheter, cable, needle): dark rim, body, specular line."""
    col, hi = tuple(int(c) for c in col), tuple(int(c) for c in hi)
    d.line(pts, fill=(60, 62, 70, 255), width=int(w + 4), joint="curve")
    d.line(pts, fill=col + (255,), width=int(w), joint="curve")
    off = [(x - w * 0.18, y - w * 0.18) for x, y in pts]
    d.line(off, fill=hi + (200,), width=max(1, int(w * 0.28)), joint="curve")


class Stage:
    def __init__(self, params: dict, assets: Assets, size, fps: int, clock: dict, look: dict):
        self.p, self.A, self.W, self.H, self.fps = params, assets, size[0], size[1], fps
        self.F = assets.F
        self.clock = clock          # start_s, phase_s, span_s, frame0
        self.look = look
        self.tubes = {k: Tube(v, self.F) for k, v in (params.get("tubes") or {}).items()}
        self.sims, self.cache = {}, {}
        g = look.get("stage_grade", {})
        self.g = {**{"contrast": 1.05, "bloom_thr": 205, "bloom_gain": 3.0, "bloom_blur": 6, "bloom_mix": 0.22,
                     "vignette": 0.22, "vig_r": 0.62, "vig_pow": 1.6, "grain": 1.8, "grain_frames": 6, "sat": 1.1},
                  **g, **(params.get("grade") or {})}
        W, H = self.W, self.H
        key = ("grade", W, H, repr(sorted(self.g.items())))
        if key not in Assets._sprites:
            Yg, Xg = np.mgrid[0:H, 0:W].astype(np.float32)
            vig = (1 - self.g["vignette"] * np.clip(((Xg - W / 2) / (W * self.g["vig_r"])) ** 2 +
                                                     ((Yg - H / 2) / (H * self.g["vig_r"])) ** 2, 0, 1) ** self.g["vig_pow"])[..., None]
            grain = [np.random.default_rng(i).normal(0, self.g["grain"], (H, W, 1)).astype(np.float32)
                     for i in range(int(self.g["grain_frames"]))]
            Assets._sprites[key] = (Xg, Yg, vig, grain)
        self.Xg, self.Yg, self.VIG, self.GRAIN = Assets._sprites[key]

    # ---------------- environment ----------------
    def env(self, lt, f=0):
        c = self.clock
        base = {"lt": lt, "T": c["span_s"], "gt": c["start_s"] + lt, "f": f, "F": self.F, "W": self.W, "H": self.H}
        e = eval_vars(self.p.get("vars"), base)
        for tb in self.tubes.values():          # animated pinches follow the shot clock
            if tb.animated:
                tb.bind(lambda x, e=e: ev(x, e))
        return e

    def atlas(self, name):
        sp = (self.p.get("atlases") or {})[name]
        spr = sp["sprite"]
        return self.A.atlas(spr, (self.p.get("sprites") or {}).get(spr), int(sp.get("n", 24)), int(sp.get("thumb", 200))), \
            int(sp.get("thumb", 200))

    def sprite(self, name):
        return self.A.sprite(name, (self.p.get("sprites") or {}).get(name))

    def cell_sprite(self, atlas, thumb, size, rot, ph, bright=1.0, blur=0.0):
        """One atlas cell at a size, with a tumbling squash (phase), brightness and defocus."""
        spr = atlas[rot % len(atlas)]
        sq = 0.55 + 0.45 * abs(math.cos(ph))
        w = max(3, int(size * spr.width / thumb * sq))
        h = max(3, int(size * spr.height / thumb))
        s = spr.resize((w, h), Image.BILINEAR)
        if bright < 0.995:
            a = np.asarray(s).astype(np.float32)
            a[..., :3] *= bright
            s = Image.fromarray(a.clip(0, 255).astype(np.uint8), "RGBA")
        if blur > 0.6:
            pad = int(blur * 3) + 1
            big = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
            big.paste(s, (pad, pad))
            s = big.filter(ImageFilter.GaussianBlur(blur))
        return s

    # ---------------- simulations (whole shot, once per process) ----------------
    def sim(self, name):
        if name in self.sims:
            return self.sims[name]
        sp = self.p["sims"][name]
        T = self.clock["span_s"]
        nfr = int(T * self.fps) + 3
        if sp.get("kind", "tube_cells") == "tube_cells":
            tube = self.tubes[sp["tube"]]
            sim = TubeCells(tube, int(sp.get("n", 64)), int(sp.get("seed", 1)), float(sp.get("r", 13.0)),
                            sp.get("smax", 1260), sp.get("smin", -160), sp.get("slen", 1180), sp.get("ride_len"))

            def stepf(e):
                sim.step(ev(sp.get("flow", 1.0), e), ev(sp.get("R", 0), e), ev(sp.get("sc", 0), e),
                         ev(sp.get("dev_len", tube.open_len), e), bool(ev(sp.get("dev_on", False), e)))
        else:
            sim = TunnelCells(int(sp.get("n", 48)), int(sp.get("seed", 3)))

            def stepf(e):
                sim.step(ev(sp.get("speed", 0.04), e))
        e0 = self.env(0.0)
        for _ in range(int(sp.get("warmup", 260))):
            stepf(e0)
        snaps = []
        for k in range(nfr):
            stepf(self.env(k / self.fps))
            snaps.append([dict(c) for c in sim.c])
        self.sims[name] = (sim, snaps)
        return self.sims[name]

    def sim_at(self, name, lt):
        sim, snaps = self.sim(name)
        sim.c = snaps[min(len(snaps) - 1, int(lt * self.fps))]
        return sim

    # ---------------- base canvas ----------------
    def base(self, e):
        b = self.p["base"]
        t = b.get("type", "plate")
        A = self.A
        if t == "plate":
            im = A.plate(b["plate"])
            return im.copy().convert("RGBA") if b.get("rgba", True) else im
        if t == "tube_warp":
            k = ("arr", b["plate"])
            if k not in self.cache:
                self.cache[k] = np.asarray(A.plate(b["plate"]))
            pl = self.tubes[b["tube"]].warp(self.cache[k], ev(b.get("R", 0), e), ev(b.get("sc", 0), e))
            return Image.fromarray(pl, "RGB").convert("RGBA")
        if t == "radial_open":
            return Image.fromarray(self.radial_open(b, e)).convert("RGBA")
        if t == "plate_reveal":
            return self.plate_reveal(b, e)
        if t == "geodesic_reveal":
            return self.geodesic_reveal(b, e)
        if t == "band_warp":
            return self.band_warp(b, e)
        raise ValueError(f"unknown base type {t}")

    def radial_open(self, b, e):
        """Front-on lumen opening: the hole grows to radius ri, tissue between hole and r_wall is compressed."""
        k = ("radial", b["plate"])
        if k not in self.cache:
            a = np.asarray(self.A.plate(b["plate"]))
            CH, CW = a.shape[:2]
            yy, xx = np.mgrid[0:CH, 0:CW].astype(np.float32)
            cx, cy = ev(b["center"], e)
            dx, dy = xx - cx, yy - cy
            self.cache[k] = dict(img=a, dx=dx, dy=dy, r=np.sqrt(dx * dx + dy * dy) + 1e-3, cx=cx, cy=cy)
        R = self.cache[k]
        ri, r0, rw = ev(b.get("ri", 0), e), ev(b["r_open"], e), ev(b["r_wall"], e)
        if ri <= r0:
            return R["img"]
        r = R["r"]
        rs = np.where(r < ri, r * r0 / ri, np.where(r < rw, r0 + (r - ri) * (rw - r0) / (rw - ri), r))
        kk = rs / r
        mx, my = R["cx"] + R["dx"] * kk, R["cy"] + R["dy"] * kk
        return cv2.remap(R["img"], mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    def plate_reveal(self, b, e):
        """Plate B replaces plate A behind a radial front, only where the plates differ (growth, spread, decay)."""
        a3, a4 = self.A.plate(b["a"]), self.A.plate(b["b"])
        k = ("reveal", b["a"], b["b"])
        if k not in self.cache:
            vp = ev(b["center"], e)
            yy, xx = np.mgrid[0:a3.height, 0:a3.width].astype(np.float32)
            gr = np.sqrt((xx - vp[0]) ** 2 + (yy - vp[1]) ** 2)
            d = np.abs(np.asarray(a4).astype(np.float32) - np.asarray(a3).astype(np.float32)).mean(2)
            gm = np.clip(cv2.GaussianBlur(d, (0, 0), b.get("diff_blur", 6)) / b.get("diff_scale", 25), 0, 1)
            self.cache[k] = (gr, gm, np.asarray(a3).astype(np.float32), np.asarray(a4).astype(np.float32))
        gr, gm, f3, f4 = self.cache[k]
        rf, soft = ev(b["front"], e), ev(b["soft"], e)
        a = np.clip((gr - rf) / soft, 0, 1)[..., None] * gm[..., None]
        img = (f3 * (1 - a) + f4 * a).astype(np.uint8)
        return Image.fromarray(img).convert("RGBA")

    def geodesic_reveal(self, b, e):
        """X-ray / dye / signal spreading through a branching structure: the bright structure is found by threshold +
        largest component, distances are geodesic (BFS inside it) from a seed, the clean background is inpainted,
        and the structure appears where distance < front (expression with D = max distance)."""
        k = ("geo", b["plate"])
        if k not in self.cache:
            bw, bh = self.A.base_size
            im = np.asarray(Image.open(self.A.path(b["plate"])).convert("L").resize((bw, bh)))
            m = im > b.get("threshold", 150)
            nlab, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
            big = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            m = lab == big
            sw, sh = b.get("work_size", [bw // 2, bh // 2])
            small = cv2.resize(m.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST)
            dist = np.full(small.shape, 1e9)
            ys, xs = np.nonzero(small)
            sr = b.get("seed_rule", {"wy": 3, "x": 150})
            i0 = np.argmin(ys * sr["wy"] + np.abs(xs - sr["x"]))
            q = deque([(ys[i0], xs[i0])])
            dist[ys[i0], xs[i0]] = 0
            while q:
                y, x = q.popleft()
                for yy in (-1, 0, 1):
                    for xx in (-1, 0, 1):
                        ny_, nx_ = y + yy, x + xx
                        if 0 <= ny_ < sh and 0 <= nx_ < sw and small[ny_, nx_] and dist[ny_, nx_] > dist[y, x] + 1:
                            dist[ny_, nx_] = dist[y, x] + 1
                            q.append((ny_, nx_))
            dist[dist > 1e8] = np.nan
            D = np.nanmax(dist)
            full = self.A.plate(b["plate"])
            dd = cv2.resize(np.nan_to_num(dist, nan=1e6).astype(np.float32), (full.width, full.height), interpolation=cv2.INTER_LINEAR)
            a = np.asarray(full)
            dil = int(b.get("dilate", 7))
            mm = cv2.dilate((cv2.resize(m.astype(np.uint8), (full.width, full.height)) * 255), np.ones((dil, dil), np.uint8))
            bg = cv2.inpaint(a, mm, b.get("inpaint_r", 5), cv2.INPAINT_TELEA)
            self.cache[k] = (D, dd, bg, a)
        D, dd, bg, fg = self.cache[k]
        front = ev(b["front"], {**e, "D": D})
        kk = np.clip((front - dd) / b.get("soft", 12), 0, 1)[..., None]
        return Image.fromarray((bg * (1 - kk) + fg * kk).astype(np.uint8))

    def band_warp(self, b, e):
        """Vertical displacement in a horizontal band (press, squeeze, push into a wall)."""
        a = np.asarray(self.A.plate(b["plate"]))
        k = ("band", b["plate"], b["center"], b["width"])
        if k not in self.cache:
            h, w = a.shape[:2]
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            self.cache[k] = (xx, yy, bumpf(yy / self.F, b["center"], b["width"]).astype(np.float32))
        xx, yy, bb = self.cache[k]
        img = cv2.remap(a, xx, yy + ev(b["amount"], e) * bb, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return Image.fromarray(img)

    # ---------------- elements ----------------
    def draw(self, cv, els, e, lt, cam=None):
        for el in els or []:
            if "visible" in el and not ev(el["visible"], e):
                continue
            fn = getattr(self, "el_" + el["type"], None)
            if fn is None:
                raise ValueError(f"unknown element {el['type']}")
            r = fn(cv, el, e, lt, cam)
            if r is not None:
                cv = r
        return cv

    def el_group(self, cv, el, e, lt, cam):
        lay = Image.new("RGBA", cv.size, (0, 0, 0, 0))
        lay = self.draw(lay, el.get("children"), e, lt, cam)
        m = el.get("mask")
        if m:
            k = self.tubes[m["tube"]].mask(cv.width, cv.height, ev(m.get("R", 0), e), ev(m.get("sc", 0), e))
            arr = np.asarray(lay).astype(np.float32)
            arr[..., 3] *= k
            lay = Image.fromarray(arr.astype(np.uint8), "RGBA")
        cv.alpha_composite(lay)

    def el_cells(self, cv, el, e, lt, cam):
        sim = self.sim_at(el["sim"], lt)
        atlas, thumb = self.atlas(el.get("atlas", "cells"))
        sim.draw(cv, ev(el.get("R", 0), e), ev(el.get("sc", 0), e), bool(el.get("near", False)),
                 bool(ev(el.get("dev_on", False), e)), lambda *a: self.cell_sprite(atlas, thumb, *a), paste_c)

    def el_tunnel(self, cv, el, e, lt, cam):
        sim = self.sim_at(el["sim"], lt)
        atlas, thumb = self.atlas(el.get("atlas", "cells"))
        frac = el.get("frac", 0.75)
        sim.draw(cv, ev(el["vp"], e), ev(el["R0"], e), lambda z: ev(frac, {**e, "z": z}), ev(el.get("cell", 120), e),
                 self.F, lambda *a: self.cell_sprite(atlas, thumb, *a), paste_c)

    def el_tube_line(self, cv, el, e, lt, cam):
        tb = self.tubes[el["tube"]]
        s0, s1 = ev(el["s0"], e), ev(el["s1"], e)
        nc, nf = el.get("n_centre"), el.get("n", 0)
        pts = [tb.to_xy(s, tb.centre(s) * nc if nc is not None else nf) for s in np.linspace(s0, s1, int(el.get("pts", 30)))]
        d = ImageDraw.Draw(cv)
        tube_line(d, pts, ev(el.get("width", 4), e), el.get("color", (150, 155, 165)), el.get("hi", (235, 240, 245)))
        if el.get("tip_dot"):
            x, y = tb.to_xy(s1, tb.centre(s1) * nc if nc is not None else nf)
            r = el["tip_dot"]
            d.ellipse([x - r, y - r, x + r, y + r], fill=(40, 40, 46, 255))

    def el_tube_sprite(self, cv, el, e, lt, cam):
        """A sprite riding the tube axis (device, capsule, valve, stone): length in plate px along the axis, height
        from an expression (e.g. 2*R so it inflates with the opening), anchored, rotated to the axis."""
        tb, spr = self.tubes[el["tube"]], self.sprite(el["sprite"])
        F = self.F
        sx = ev(el["len"], e) * F / el["body_len"]
        hgt = ev(el["height"], e)
        sy = hgt * F / el["body_h"]
        if el.get("factor_h"):
            nh = max(int(el.get("min_px", 1)), int(spr.height * sy))
        elif el.get("min_body") is not None:
            bh = max(el["min_body"], hgt * F)
            nh = int(bh * spr.height / el["body_h"])
        else:
            nh = max(int(el.get("min_px", 1)), int(hgt * F * spr.height / el["body_h"]))
        b = spr.resize((int(spr.width * sx), nh), Image.LANCZOS)
        wr = ev(el.get("wrinkle", 0), e)
        if wr and wr > 0:
            arr = np.asarray(b).astype(np.float32)
            arr[..., :3] *= (1 - 0.18 * wr * (0.5 + 0.5 * np.sin(np.arange(arr.shape[1]) / 7.0)))[None, :, None]
            b = Image.fromarray(arr.clip(0, 255).astype(np.uint8), "RGBA")
        if el.get("alpha") is not None:
            al = ev(el["alpha"], e)
            b.putalpha(b.split()[3].point(lambda v: int(v * al)))
        b = b.rotate(-tb.ang, resample=Image.BICUBIC, expand=True)
        ax, ay = el.get("anchor", [spr.width / 2, None])
        cx0 = ax * sx - spr.width * sx / 2
        a = math.radians(-tb.ang)
        if ay is not None:
            cy0 = ay * sy - spr.height * sy / 2
            ox, oy = cx0 * math.cos(a) + cy0 * math.sin(a), -cx0 * math.sin(a) + cy0 * math.cos(a)
        else:
            ox, oy = cx0 * math.cos(a), -cx0 * math.sin(a)
        s = ev(el["s"], e)
        nc = el.get("n_centre")
        x, y = tb.to_xy(s, tb.centre(s) * nc if nc is not None else ev(el.get("n", 0), e))
        cv.alpha_composite(b, (int(x + ox - b.width / 2), int(y + oy - b.height / 2)))

    def el_tube_fill(self, cv, el, e, lt, cam):
        """Dye / contrast / fluid front advancing along a tube; puffs scale with the local lumen width."""
        import random
        tb = self.tubes[el["tube"]]
        k = ("fill", id(el))
        if k not in self.cache:
            rng = random.Random(int(el.get("seed", 5240)))
            L = el.get("length", 1300)
            self.cache[k] = [dict(p=rng.uniform(0, L), f=rng.uniform(0.08, 0.92), k=i % 6, sp=rng.uniform(0.85, 1.15),
                                  z=rng.uniform(0.7, 1.3)) for i in range(int(el.get("count", 240)))]
        blobs = [self.sprite(n) for n in el["blobs"]]
        s0, L, smax = el.get("s0", 60), el.get("length", 1300), el.get("s_max", 1200)
        front = ev(el["front"], e)
        F = self.F
        for p in self.cache[k]:
            s = s0 + (lt * el.get("speed", 300) * p["sp"] + p["p"]) % L
            if s > front or s > smax:
                continue
            t, b = tb.edges(np.array([s]), 0, 0)
            t, b = float(t[0]), float(b[0])
            w = b - t
            inset = el.get("inset", 8)
            n = lerp(t + inset, b - inset, p["f"]) if w > el.get("min_w", 30) else (t + b) / 2
            x, y = tb.to_xy(s, n)
            lo, hi = el.get("size_clamp", [14, 170])
            sz = int(clamp(w, lo, hi) * F * el.get("size_k", 0.45) * p["z"])
            blob = blobs[p["k"] % len(blobs)].resize((max(4, sz), max(4, sz)), Image.BILINEAR)
            fade = clamp((front - s) / el.get("fade_front", 150)) * clamp((s - s0) / el.get("fade_start", 90)) * el.get("alpha", 0.55)
            blob.putalpha(blob.split()[3].point(lambda v: int(v * fade)))
            paste_c(cv, blob, x, y)

    def el_jet(self, cv, el, e, lt, cam):
        """Puffs emitted from a nozzle along a direction, slowing, spreading and fading (dye, smoke, spray)."""
        F = self.F
        nx, ny = ev(el["origin"], e)
        dx, dy = el["dir"]
        blobs = [self.sprite(n) for n in el["blobs"]]
        lay = Image.new("RGBA", cv.size, (0, 0, 0, 0))
        for i in range(int(el.get("count", 60))):
            t0 = el.get("t_start", 0.35) + i * el.get("t_step", 0.07)
            a = lt - t0
            if a < 0 or a > el.get("life", 2.6):
                continue
            dist = el.get("dist", 320) * F * (1 - math.exp(-a * el.get("decel", 1.5)))
            jit = math.sin(i * el.get("jit_freq", 7.1)) * el.get("jitter", 40) * F * a
            x = nx + dx * dist - dy * jit
            y = ny + dy * dist + dx * jit
            sz = int((el.get("size0", 70) + el.get("size_rate", 420) * a) * F * el.get("size_k", 0.6))
            b = blobs[i % len(blobs)].resize((max(4, sz), max(4, sz)), Image.BILINEAR)
            al = clamp(el.get("alpha0", 1.15) - a / el.get("fade_s", 2.2))
            b.putalpha(b.split()[3].point(lambda v: int(v * al)))
            paste_c(lay, b, x, y)
        cv.alpha_composite(lay)

    def el_emit_pixels(self, cv, el, e, lt, cam):
        """Particles seeping out of the plate's pixels that match a colour rule (drug from struts, spores, ions)."""
        k = ("emit", id(el))
        F = self.F
        if k not in self.cache:
            a = np.asarray(cv.convert("RGB")).astype(np.float32)
            mx, mn = a.max(2), a.min(2)
            m = (mx > el.get("min_bright", 200)) & ((mx - mn) < el.get("max_chroma", 28))
            ys, xs = np.nonzero(m)
            rng = np.random.default_rng(int(el.get("seed", 4)))
            idx = rng.choice(len(xs), int(el.get("count", 260)))
            self.cache[k] = [(xs[i], ys[i], rng.uniform(0, 3), rng.uniform(0, 6.28), rng.uniform(0.6, 1.4)) for i in idx]
        lay = Image.new("RGBA", cv.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(lay)
        life, col = el.get("life", 2.2), tuple(el.get("color", (150, 210, 255)))
        for (x, y, t0, ang, sp) in self.cache[k]:
            a = (lt - t0 * 0.5) % life
            if lt < t0 * 0.5:
                continue
            dist = el.get("speed", 70) * F * a * sp
            px = x + math.cos(ang) * dist
            py = y + math.sin(ang) * dist * el.get("flatten", 0.6) + el.get("sink", 25) * a * F
            al = int(255 * clamp(1 - a / life))
            r = el.get("r0", 5) + el.get("r_grow", 3) * a
            d.ellipse([px - r, py - r, px + r, py + r], fill=col + (al,))
        g = lay.filter(ImageFilter.GaussianBlur(el.get("glow", 4)))
        cv.alpha_composite(g)
        cv.alpha_composite(lay)

    def el_drift(self, cv, el, e, lt, cam):
        """Sprites drifting sideways with a bob and a spin, wrapping around (molecules, dust, plankton)."""
        import random
        F = self.F
        k = ("drift", id(el))
        if k not in self.cache:
            n, sprs = int(el.get("count", 26)), el["sprites"]
            x0, x1 = el.get("x_range", [0, 1376])
            y0, y1 = el.get("y_range", [80, 700])
            so = el.get("seed_offsets", [0, 99, 7])
            self.cache[k] = [(random.Random(i + so[0]).uniform(x0, x1), random.Random(i + so[1]).uniform(y0, y1), i % len(sprs),
                              random.Random(i + so[2]).uniform(-1, 1)) for i in range(n)]
        sprs = [self.sprite(n) for n in el["sprites"]]
        wrap = el.get("wrap", 1376)
        for (x, y, kk, v) in self.cache[k]:
            xx = (x + lt * el.get("speed", 40) * (1 + v)) % wrap * F
            yy = (y + el.get("bob", 18) * math.sin(lt + x)) * F
            m = sprs[kk].rotate(lt * el.get("spin", 30) * v, resample=Image.BICUBIC, expand=True)
            paste_c(cv, m, xx, yy)

    def el_flyby(self, cv, el, e, lt, cam):
        """Big defocused foreground particles crossing the frame (depth cue)."""
        atlas, thumb = self.atlas(el.get("atlas", "cells"))
        for i in range(int(el.get("count", 2))):
            ph = lt * el.get("ph_speed", 1.0) + i
            cx = ((lt * el["speed"] + i * el["x_step"]) % el["period"]) - el["x_off"]
            cy = el["y0"] + i * el["y_step"]
            paste_c(cv, self.cell_sprite(atlas, thumb, el["size"], i * el.get("rot_step", 7), ph, el.get("bright", 0.9),
                                         el.get("blur", 20)), cx, cy)

    def el_region_tint(self, cv, el, e, lt, cam):
        """Noisy elliptical region tinted and darkened by an amount (ischaemia, bruise, infection, heat)."""
        k = ("tint", id(el))
        if k not in self.cache:
            yy, xx = np.mgrid[0:cv.height, 0:cv.width].astype(np.float32)
            cx, cy = ev(el["center"], e)
            rx, ry = ev(el["radii"], e)
            ee = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
            m = np.clip(1 - ee, 0, 1) ** el.get("power", 0.6)
            nz = cv2.GaussianBlur(np.random.default_rng(int(el.get("noise_seed", 3))).random(m.shape).astype(np.float32), (0, 0),
                                  el.get("noise_blur", 25))
            self.cache[k] = m * (0.7 + 0.6 * (nz - nz.mean()) / (nz.std() * 4 + 1e-6))
        a = np.asarray(cv).astype(np.float32)
        tint = np.array(el.get("tint", [80, 28, 92]), np.float32)
        mm = (self.cache[k] * ev(el["amount"], e))[..., None]
        dk, mx = el.get("darken", 0.45), el.get("mix", 0.55)
        a[..., :3] = a[..., :3] * (1 - mm) + (a[..., :3] * dk + tint * mx) * mm
        return Image.fromarray(a.clip(0, 255).astype(np.uint8))

    def el_path_stroke(self, cv, el, e, lt, cam):
        """A path drawn progressively (catheter in an arm, route on a map, nerve signal along a fibre)."""
        F = self.F
        pts = [(x * F, y * F) for x, y in polyline_point(el["points"], ev(el["k"], e))]
        self.cache.setdefault("paths", {})[el.get("id", "path")] = pts
        lay = Image.new("RGBA", cv.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(lay)
        if el.get("style", "tube") == "tube":
            if len(pts) > 1:
                tube_line(d, pts, el.get("width", 9), el.get("color", (205, 210, 220)), el.get("hi", (255, 255, 255)))
            v = el.get("veil")
            if v:
                a = np.asarray(lay).astype(np.float32)
                yy, xx = np.mgrid[0:cv.height, 0:cv.width]
                inside = (xx > ev(v["x_gt"], e)).astype(np.float32)
                a[..., 3] *= (1 - v.get("amount", 0.25) * inside)
                lay = Image.fromarray(a.astype(np.uint8))
            cv.alpha_composite(lay)
        else:
            col = tuple(el.get("color", (255, 255, 255))) + (255,)
            if len(pts) > 1:
                d.line(pts, fill=col, width=el.get("width", 7), joint="curve")
                hx, hy = pts[-1]
                r = el.get("head", 16)
                d.ellipse([hx - r, hy - r, hx + r, hy + r], fill=col)
            g2 = lay.filter(ImageFilter.GaussianBlur(el.get("glow", 10)))
            for _ in range(int(el.get("glow_passes", 2))):
                cv.alpha_composite(g2)
            cv.alpha_composite(lay)

    def el_sprite(self, cv, el, e, lt, cam):
        """A sprite placed by centre or top-left, sized by radius / scale / width / explicit size, with optional
        rotation, defocus (rack focus), alpha and a soft shadow. In `post` it is placed in screen space."""
        spr = self.sprite(el["src"])
        iw, ih = spr.width, spr.height
        env = {**e, "iw": iw, "ih": ih}
        if "radius" in el:  # scale so src_radius maps to radius
            k = ev(el["radius"], env) / ev(el["src_radius"], env)
            s = spr.resize((max(2, int(spr.width * k)), max(2, int(spr.height * k))), Image.LANCZOS)
        elif "scale" in el:
            k = ev(el["scale"], env)
            s = spr.resize((int(spr.width * k), int(spr.height * k)), Image.LANCZOS)
        elif "width" in el:
            dw = int(ev(el["width"], env))
            s = spr.resize((dw, int(spr.height * dw / spr.width)), Image.LANCZOS)
        elif "size" in el:
            w = int(ev(el["size"][0], env))
            h = int(ev(el["size"][1], {**env, "w": w}))
            s = spr.resize((w, h)) if el.get("resample") == "default" else spr.resize((w, h), Image.LANCZOS)
        else:
            s = spr
        if "rot" in el:
            s = s.rotate(ev(el["rot"], env), resample=Image.BICUBIC, expand=True)
        if "blur" in el:
            bl = ev(el["blur"], env)
            if bl > el.get("blur_min", 0.3):
                s = s.filter(ImageFilter.GaussianBlur(bl))
        if el.get("alpha") is not None:
            al = ev(el["alpha"], env)
            if al < 0.999:
                s.putalpha(s.split()[3].point(lambda v: int(v * al)))
        env.update(sw=s.width, sh=s.height)
        if "topleft" in el:
            x, y = [int(v) for v in ev(el["topleft"], env)]
        else:
            c = ev(el["center"], env)
            if el.get("project") and cam is not None:
                c = cam["project"](*c)
            x, y = int(c[0] - s.width / 2), int(c[1] - s.height / 2)
        sh = el.get("shadow")
        if sh:
            sa = ev(sh.get("alpha", 0.45), env)
            shi = Image.new("RGBA", s.size, tuple(sh.get("color", (40, 0, 0))) + (0,))
            shi.putalpha(s.split()[3].point(lambda v: int(v * sa)))
            shi = shi.filter(ImageFilter.GaussianBlur(ev(sh.get("blur", 20), env)))
            if "topleft" in sh:
                env.update(w=s.width, h=s.height)
                sx_, sy_ = [int(v) for v in ev(sh["topleft"], env)]
            else:
                sx_, sy_ = x + sh.get("dx", 16), y + sh.get("dy", 30)
            cv.alpha_composite(shi, (sx_, sy_))
        cv.alpha_composite(s, (x, y))

    # ---- post (screen space) ----
    def el_edge_flash(self, cv, el, e, lt, cam):
        k = ev(el["amount"], e)
        a = np.asarray(cv.convert("RGB")).astype(np.float32)
        vg = (1 - self.VIG[..., 0] / self.VIG.max())[..., None] * el.get("reach", 3)
        a = a * (1 - k * vg) + np.array(el.get("color", [170, 0, 10]), np.float32) * k * vg
        return Image.fromarray(a.clip(0, 255).astype(np.uint8)).convert("RGBA")

    def el_spot(self, cv, el, e, lt, cam):
        tx, ty = cam["project"](*ev(el["target"], e)) if el.get("project", True) else ev(el["target"], e)
        dk = ev(el["amount"], e)
        a = np.asarray(cv.convert("RGB")).astype(np.float32)
        rr = np.sqrt((self.Xg - tx) ** 2 + (self.Yg - ty) ** 2)
        spot = np.clip((rr - el.get("r0", 110)) / el.get("soft", 120), 0, 1)[..., None]
        a = a * (1 - dk * spot)
        return Image.fromarray(a.clip(0, 255).astype(np.uint8)).convert("RGBA")

    def el_label(self, cv, el, e, lt, cam):
        """Typewriter yellow-glow label with a leader line to a target (canvas point, or a point of a drawn path)."""
        if "target_path" in el:
            tp = el["target_path"]
            pts = self.cache.get("paths", {}).get(tp["id"], [])
            if len(pts) <= tp.get("need", 3):
                return None
            px, py = pts[min(len(pts) - 1, tp.get("index", 3))]
            tx, ty = cam["project"](px, py)
        else:
            tx, ty = cam["project"](*ev(el["target"], e))
        font = self.A.font(el.get("font", {"file": "font", "size": 58}))
        return label(cv.convert("RGB"), el["text"], lt, el["x"], el["y"], tx, ty, el.get("t0", 0.15), font).convert("RGBA")

    def el_counter(self, cv, el, e, lt, cam):
        """Count-up number that lands on a final text, with a caption (durations, doses, percentages)."""
        out = cv.convert("RGBA")
        d = ImageDraw.Draw(out)
        if lt <= el.get("t0", 0.5):
            return out
        n = int(el.get("from", 0) + clamp((lt - el.get("t0", 0.5)) / el.get("dur", 0.8)) * (el["to"] - el.get("from", 0)))
        fin = lt >= el.get("final_t", 2.3)
        txt = f"{n}" if not fin else el.get("final_text", f"{el['to']}")
        fb = self.A.font(el["font_big"])
        fs = self.A.font(el["font_small"])
        (x, y), (x2, y2) = el["pos"], el["sub_pos"]
        glow = Image.new("RGBA", out.size, (0, 0, 0, 0))
        g = ImageDraw.Draw(glow)
        g.text((x, y), txt, font=fb, fill=(255, 225, 40, 255))
        if fin and el.get("sub"):
            g.text((x2, y2), el["sub"], font=fs, fill=(255, 255, 255, 255))
        glow = glow.filter(ImageFilter.GaussianBlur(10))
        out.alpha_composite(glow)
        d.text((x, y), txt, font=fb, fill=(255, 238, 60, 255))
        if fin and el.get("sub"):
            d.text((x2, y2), el["sub"], font=fs, fill=(255, 255, 255, 255))
        return out

    # ---------------- camera + grade ----------------
    def camera(self, canvas, cx, cy, zoom, rot=0.0):
        W, H = self.W, self.H
        CW, CH = canvas.size
        s = max(W / CW, H / CH) * max(1.0, zoom)
        a = math.radians(rot)
        s *= (abs(math.cos(a)) + abs(math.sin(a)) * H / W) if rot else 1.0
        hw, hh = W / (2 * s), H / (2 * s)
        ex, ey = abs(math.sin(a)) * hh, abs(math.sin(a)) * hw
        cx = clamp(cx, hw + ex + 1, CW - hw - ex - 1)
        cy = clamp(cy, hh + ey + 1, CH - hh - ey - 1)
        ca, sa = math.cos(a), math.sin(a)
        m = (ca / s, sa / s, cx - (ca * W / 2 + sa * H / 2) / s, -sa / s, ca / s, cy - (-sa * W / 2 + ca * H / 2) / s)
        return canvas.transform((W, H), Image.AFFINE, m, resample=Image.BICUBIC)

    def projector(self, cx, cy, zoom, CW, CH):
        W, H = self.W, self.H

        def to_out(px, py):
            s = max(W / CW, H / CH) * max(1.0, zoom)
            hw, hh = W / (2 * s), H / (2 * s)
            ccx = clamp(cx, hw + 1, CW - hw - 1)
            ccy = clamp(cy, hh + 1, CH - hh - 1)
            return (px - ccx) * s + W / 2, (py - ccy) * s + H / 2
        return to_out

    def grade(self, img, f, sat):
        g = self.g
        img = ImageEnhance.Contrast(ImageEnhance.Color(img).enhance(sat)).enhance(g["contrast"])
        a = np.asarray(img).astype(np.float32)
        W, H = self.W, self.H
        sb = np.asarray(img.resize((W // 4, H // 4), Image.BILINEAR)).astype(np.float32) - g["bloom_thr"]
        sb = cv2.resize(cv2.GaussianBlur(np.clip(sb * g["bloom_gain"], 0, 255), (0, 0), g["bloom_blur"]), (W, H))
        return (a + g["bloom_mix"] * sb) * self.VIG + self.GRAIN[f % len(self.GRAIN)]

    # ---------------- frame ----------------
    def frame(self, k: int) -> np.ndarray:
        """k = frame index inside the shot. Returns uint8 RGB (H, W, 3)."""
        c = self.clock
        lt = k / self.fps + c["phase_s"]
        f = c["frame0"] + k
        e = self.env(lt, f)
        cv = self.base(e)
        if self.p.get("elements"):
            cv = self.draw(cv, self.p["elements"], e, lt)
        cam = self.p.get("camera", {})
        ce = {**e, "CW": cv.width, "CH": cv.height}
        cx, cy = ev(cam.get("cx", "CW/2"), ce), ev(cam.get("cy", "CH/2"), ce)
        z, r = ev(cam.get("zoom", 1.0), ce), ev(cam.get("rot", 0.0), ce)
        CW, CH = cv.size
        img = self.camera(cv, cx, cy, z, r)
        if self.p.get("post"):
            camd = {"project": self.projector(cx, cy, z, CW, CH)}
            img = self.draw(img.convert("RGBA") if img.mode != "RGBA" else img, self.p["post"], e, lt, camd)
        img = img.convert("RGB")
        a = self.grade(img, f, ev(self.g.get("sat", 1.1), e))
        t = f / self.fps
        end = float(self.look.get("end_s") or 0)
        fi, fo = float(self.look.get("fade_in_s", 0)), float(self.look.get("fade_out_s", 0))
        fa = (clamp(t / fi) if fi > 0 else 1.0) * (clamp((end - t) / fo) if (fo > 0 and end > 0) else 1.0)
        return np.clip(a * fa, 0, 255).astype(np.uint8)


def label(img, text, lt, x, y, tx, ty, t0=0.15, font=None):
    """Typewriter yellow-glow label at (x, y) with a leader line growing to (tx, ty); output coordinates."""
    if lt < t0:
        return img
    n = min(len(text), int((lt - t0) * 26) + 1)
    line_k = eout((lt - t0) / 0.35)
    lay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    bb = font.getbbox(text)
    lx = x - 14 if tx < x else x + bb[2] + 14
    ly = y + (bb[1] + bb[3]) / 2
    ex, ey = lerp(lx, tx, line_k), lerp(ly, ty, line_k)
    d.line([(lx, ly), (ex, ey)], fill=(255, 255, 255, 235), width=4)
    if line_k > 0.98:
        d.ellipse([tx - 7, ty - 7, tx + 7, ty + 7], fill=(255, 255, 255, 240))
    glow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    g = ImageDraw.Draw(glow)
    g.text((x, y), text[:n], font=font, fill=(255, 230, 40, 255))
    glow = glow.filter(ImageFilter.GaussianBlur(9))
    out = img.convert("RGBA")
    out.alpha_composite(glow)
    out.alpha_composite(glow)
    d.text((x + 2, y + 3), text[:n], font=font, fill=(60, 40, 0, 160))
    d.text((x, y), text[:n], font=font, fill=(255, 238, 60, 255))
    out.alpha_composite(lay)
    return out.convert("RGB")
