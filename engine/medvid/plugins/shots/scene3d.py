"""scene3d: a real 3D shot. Procedural organic geometry animated from time t, path traced with Mitsuba 3
(volpath: rough-dielectric skins over scattering interiors = true subsurface scattering), thin-lens depth of
field, motion blur from sub-frame accumulation, Intel OIDN denoise (albedo + normal guides), then a
depth-based haze and glow scatter pass. Topic-agnostic: the YAML scene decides what the objects are."""
from __future__ import annotations
import os, subprocess, tempfile, time
import numpy as np
import cv2
from pydantic import BaseModel, ConfigDict
from ..base import ShotPlugin


class Scene3DShot(ShotPlugin):
    name = "scene3d"
    version = "0.1.0"
    camera_after = False

    class Params(BaseModel):
        model_config = ConfigDict(extra="allow")
        quality: dict = {}
        world: dict = {}
        lights: list = []
        camera: dict
        materials: dict = {}
        curves: dict = {}
        signals: dict = {}
        objects: list = []
        cull_distance: float = 14.0

    def setup(self):
        import mitsuba as mi
        mi.set_variant(os.environ.get("MEDVID_MI_VARIANT", "llvm_ad_rgb"))
        from ...three.scene import Scene3D
        self.P = self.p.model_dump()
        self.sc = Scene3D(self.P, self.seed % (2 ** 31))
        q = self.P.get("quality", {})
        self.spp = int(os.environ.get("MEDVID_SPP", q.get("spp", 64)))
        self.subframes = max(1, int(q.get("subframes", 2)))
        self.shutter = float(q.get("shutter", 0.5))
        self.aux_spp = int(q.get("aux_spp", 32))  # noisy guides make OIDN keep noise
        self.sss = bool(int(os.environ.get("MEDVID_SSS", "1" if q.get("sss", True) else "0")))
        self.denoise = bool(q.get("denoise", True))
        self.tmp = tempfile.mkdtemp(prefix="scene3d_")

    # ---- passes ----
    def _render(self, scene_dict):
        import gc
        import drjit as dr
        import mitsuba as mi
        sc = mi.load_dict(scene_dict)
        img = np.array(mi.render(sc), np.float32)
        del sc
        gc.collect()
        try:  # free Dr.Jit's cached allocations so long shards do not grow memory frame after frame
            dr.flush_malloc_cache()
        except Exception:
            pass
        return img

    def _aux(self, t, cam):
        integ = {"type": "aov", "aovs": "dd:depth,nn:sh_normal,al:albedo"}
        d = self.sc.build(t, self.size, self.aux_spp, 7, self.tmp, self.sss, integrator=integ, cam=cam)
        try:
            a = self._render(d)
            a = a[..., -7:]
            return a[..., 0], a[..., 1:4], a[..., 4:7]
        except Exception as e:  # albedo AOV missing in this Mitsuba build: depth + normal only
            print("aux fallback:", repr(e)[:200], flush=True)
            d["integrator"] = {"type": "aov", "aovs": "dd:depth,nn:sh_normal"}
            a = self._render(d)[..., -4:]
            return a[..., 0], a[..., 1:4], None

    @staticmethod
    def _pfm(path, img):
        img = np.ascontiguousarray(img[..., :3], dtype="<f4")
        with open(path, "wb") as f:
            f.write(b"PF\n%d %d\n-1.0\n" % (img.shape[1], img.shape[0]))
            f.write(np.flipud(img).tobytes())

    @staticmethod
    def _read_pfm(path):
        with open(path, "rb") as f:
            assert f.readline().strip() == b"PF"
            w, h = map(int, f.readline().split())
            scale = float(f.readline())
            data = np.frombuffer(f.read(), "<f4" if scale < 0 else ">f4").reshape(h, w, 3)
        return np.flipud(data).astype(np.float32)

    def _oidn(self, color, albedo, normal):
        exe = os.environ.get("OIDN_DENOISE", "oidnDenoise")
        c, a, n, o = (os.path.join(self.tmp, x + ".pfm") for x in ("c", "a", "n", "o"))
        self._pfm(c, color)
        cmd = [exe, "--hdr", c, "-o", o]
        if albedo is not None and os.environ.get("MEDVID_OIDN_AUX", "1") == "1":
            # albedo guide only: the normal AOV lacks normal-map detail, so OIDN would smooth that detail away
            self._pfm(a, np.clip(albedo, 0, 1))
            cmd = [exe, "--hdr", c, "--alb", a, "-o", o]
            if self.P.get("quality", {}).get("oidn_normals", False):
                self._pfm(n, normal); cmd[-2:-2] = ["--nrm", n]
        try:
            if os.path.exists(o):
                os.remove(o)
            r = subprocess.run(cmd + ["-v", "2"], capture_output=True, text=True, timeout=300)
            out = self._read_pfm(o)
            print(f"oidn rc={r.returncode} meanabs(in-out)={float(np.abs(out - color).mean()):.5f} "
                  f"msg={(r.stdout + r.stderr)[-600:]!r}", flush=True)
            return out
        except Exception as e:
            print("oidn failed:", repr(e)[:200], flush=True)
            return color

    # ---- comp ----
    def _haze(self, lin, depth, cam):
        w = self.P.get("world", {})
        fog = w.get("fog", {})
        dens, start = float(fog.get("density", 0.03)), float(fog.get("start", 1.0))
        col = np.asarray(fog.get("color", [0.02, 0.05, 0.09]), np.float32)
        d = np.where(depth > 1e-4, depth, float(fog.get("far", 40.0)))
        T = np.exp(-dens * np.maximum(d - start, 0))[..., None]
        lin = lin * T + col * (1 - T)
        halo = w.get("halo", {})
        hs = float(halo.get("strength", 0.35))
        if hs > 0:
            H = lin.shape[0]
            hot = np.clip(lin - float(halo.get("threshold", 0.9)), 0, None)
            lin = lin + hs * (0.6 * cv2.GaussianBlur(hot, (0, 0), H / 40) + 0.4 * cv2.GaussianBlur(hot, (0, 0), H / 9))
        return lin

    def _sprites(self, lin, depth, cam, t):
        """Ion glow: each ion is real geometry in the render; this adds its emission halo at its projected
        3D position, depth-tested against the depth pass and blurred by its own circle of confusion."""
        ions = []
        for o in self.P.get("objects", []):
            if o["kind"] == "ions":
                self.sc.ions(o, t, cam["pos"], float(self.P.get("cull_distance", 14)))
                ions += self.sc._last_ions
        if not ions:
            return lin
        H, W = lin.shape[:2]
        fx = (W / 2) / np.tan(np.radians(cam["fov"]) / 2)
        f = cam["dir"]; right = np.cross(f, [0, 1, 0]); right /= np.linalg.norm(right); up = np.cross(right, f)
        for (p, r, _m, glow, gs) in ions:
            v = p - cam["pos"]; z = float(v @ f)
            if z < 0.05:
                continue
            x = W / 2 + fx * float(v @ right) / z
            y = H / 2 - fx * float(v @ up) / z
            if not (-50 < x < W + 50 and -50 < y < H + 50):
                continue
            xi, yi = int(np.clip(x, 0, W - 1)), int(np.clip(y, 0, H - 1))
            dz = depth[yi, xi]
            if dz > 1e-4 and dz < z - 2.5 * r:
                continue  # hidden behind a surface
            rpx = fx * r / z
            coc = 2 * cam["aperture"] * fx * abs(z - cam["focus"]) / (z * cam["focus"])
            sig = max(rpx * 1.6, coc / 2.2, 0.8)
            amp = gs * 0.9 * (rpx * 1.6 / sig) ** 2
            R = int(3 * sig) + 2
            x0, x1, y0, y1 = max(int(x) - R, 0), min(int(x) + R + 1, W), max(int(y) - R, 0), min(int(y) + R + 1, H)
            if x0 >= x1 or y0 >= y1:
                continue
            gx = np.exp(-0.5 * ((np.arange(x0, x1) - x) / sig) ** 2)
            gy = np.exp(-0.5 * ((np.arange(y0, y1) - y) / sig) ** 2)
            lin[y0:y1, x0:x1] += amp * (gy[:, None] * gx[None, :])[..., None] * np.asarray(glow, np.float32)
        return lin

    def frame(self, t):
        t_start = time.time()
        acc = None
        S = self.subframes
        fidx = int(round(t * self.fps))
        for k in range(S):
            ts = t + ((k + 0.5) / S - 0.5) * self.shutter / self.fps
            d = self.sc.build(ts, self.size, max(1, self.spp // S), fidx * 131 + k, self.tmp, self.sss)
            img = self._render(d)[..., :3]
            acc = img if acc is None else acc + img
        color = acc / S
        cam = self.sc.camera(t)
        depth, normal, albedo = self._aux(t, cam)
        pre = color
        if self.denoise and os.environ.get("MEDVID_DENOISE", "1") == "1":
            color = self._oidn(color, albedo, normal)
        hf = lambda x: float(np.std(x - cv2.GaussianBlur(x, (0, 0), 2)))  # noqa: high-frequency noise probe
        print(f"noise probe: pre={hf(pre):.4f} post={hf(color):.4f} mean={float(pre.mean()):.4f}", flush=True)
        lin = self._haze(np.maximum(color, 0), depth, cam)
        if self.P.get("quality", {}).get("sprites", False):  # optional screen-space ion halos (off: ions are real emitters)
            lin = self._sprites(lin, depth, cam, t)
        sig = next(iter(self.sc.signals.values()), None)
        self.truth.append({"t": round(t, 3), "render_s": round(time.time() - t_start, 2), "focus": round(cam["focus"], 3),
                           "pos": [round(float(x), 3) for x in cam["pos"]],
                           "packet": None if sig is None else sig.packet(t)[0]})
        print(f"scene3d t={t:.3f} {time.time() - t_start:.1f}s", flush=True)
        return lin.astype(np.float32)
