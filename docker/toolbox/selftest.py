"""Toolbox self-test: every tool imports and does one tiny real job. Exit 1 on any failure.
--quick (image build) skips Kokoro synthesis; full mode (CI) also speaks one sentence."""
import json, os, subprocess, sys, tempfile, time
import numpy as np

res, quick = {}, "--quick" in sys.argv


def check(name, fn):
    t = time.time()
    try:
        res[name] = {"ok": True, "info": fn(), "s": round(time.time() - t, 2)}
    except Exception as e:  # noqa
        import traceback
        res[name] = {"ok": False, "err": repr(e)[:300], "tb": traceback.format_exc()[-1500:]}


def ffmpeg():
    out = subprocess.check_output(["ffmpeg", "-hide_banner", "-version"], text=True).splitlines()[0]
    assert "libvmaf" in subprocess.check_output(["ffmpeg", "-hide_banner", "-filters"], text=True)
    return out


def mitsuba():
    import mitsuba as mi
    mi.set_variant("llvm_ad_rgb")
    img = mi.render(mi.load_dict({"type": "scene", "integrator": {"type": "volpath"},
        "sensor": {"type": "perspective", "film": {"type": "hdrfilm", "width": 32, "height": 18}},
        "e": {"type": "constant"}, "s": {"type": "sphere", "to_world": mi.ScalarTransform4f().translate([0, 0, 4])}}), spp=4)
    return f"{mi.__version__} variants={len(mi.variants())} mean={float(np.array(img).mean()):.3f}"


def oidn():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "a.pfm")
        img = np.random.default_rng(0).random((16, 16, 3)).astype("<f4")
        with open(p, "wb") as f:
            f.write(b"PF\n16 16\n-1.0\n" + img.tobytes())
        subprocess.check_call([os.environ.get("OIDN_DENOISE", "oidnDenoise"), "--hdr", p, "-o", p + ".o.pfm"],
                              stdout=subprocess.DEVNULL)
        return "denoise ok"


def py(mods):
    return lambda: {m: getattr(__import__(m), "__version__", "?") for m in mods}


def taichi():
    import taichi as ti
    ti.init(arch=ti.cpu, log_level=ti.ERROR)
    x = ti.field(ti.f32, 8)

    @ti.kernel
    def k():
        for i in x:
            x[i] = i * 2.0
    k()
    return f"{ti.__version__} sum={float(x.to_numpy().sum())}"


def skia():
    import skia as sk
    s = sk.Surface(32, 32)
    with s as c:
        c.drawCircle(16, 16, 8, sk.Paint(Color=sk.ColorRED))
    return sk.__version__


def kokoro():
    from kokoro_onnx import Kokoro
    d = os.environ.get("MEDVID_KOKORO_DIR", "/opt/models/kokoro")
    k = Kokoro(os.path.join(d, "kokoro-v1.0.onnx"), os.path.join(d, "voices-v1.0.bin"))
    if quick:
        return "model loaded"
    y, sr = k.create("Signals jump from node to node.", voice="am_michael", speed=0.95, lang="en-us")
    return f"{len(y) / sr:.2f}s speech"


def meshes():
    import trimesh, skimage.measure as m
    g = np.linalg.norm(np.mgrid[-1:1:24j, -1:1:24j, -1:1:24j], axis=0)
    v, f, *_ = m.marching_cubes(g, 0.6)
    return f"trimesh {trimesh.__version__} mc verts={len(v)} watertight={trimesh.Trimesh(v, f).is_watertight}"


check("ffmpeg", ffmpeg)
check("mitsuba", mitsuba)
check("oidn", oidn)
check("taichi", taichi)
check("skia", skia)
check("meshes", meshes)
check("pyvista", py(["pyvista"]))
check("audio", py(["soundfile", "librosa", "pyloudnorm"]))
check("science", py(["numpy", "scipy", "cv2", "PIL", "opensimplex", "opentimelineio", "pydantic", "yaml"]))
check("kokoro", kokoro)
check("medvid", py(["medvid"]))
print(json.dumps(res, indent=1))
bad = [k for k, v in res.items() if not v["ok"]]
sys.exit(f"selftest failed: {bad}" if bad else 0)
