"""Benchmark: a generic test object (glossy pill/capsule + biconcave-ish disc on a plane) at 1080p,
rendered with Mitsuba 3 (llvm_ad_rgb) or LuxCore, then denoised with Intel OIDN. Prints JSON timings."""
import json, os, subprocess, sys, time
import numpy as np

W, H, SPP = 1920, 1080, int(os.environ.get("SPP", "32"))


def write_pfm(path, img):
    with open(path, "wb") as f:
        f.write(b"PF\n%d %d\n-1.0\n" % (img.shape[1], img.shape[0]))
        f.write(np.flipud(img.astype("<f4")).tobytes())


def oidn(inp, out):
    exe = os.path.expanduser("~/oidn/bin/oidnDenoise")
    if not os.path.exists(exe):
        return None
    t = time.time()
    subprocess.check_call([exe, "--hdr", inp, "-o", out], stdout=subprocess.DEVNULL)
    return round(time.time() - t, 2)


def mitsuba_run():
    import mitsuba as mi
    t0 = time.time()
    mi.set_variant("llvm_ad_rgb")
    scene = mi.load_dict({
        "type": "scene", "integrator": {"type": "path", "max_depth": 6},
        "sensor": {"type": "thinlens", "fov": 35, "aperture_radius": 0.03, "focus_distance": 4.0,
                   "to_world": mi.ScalarTransform4f().look_at(origin=[0, 1.2, 4], target=[0, 0.2, 0], up=[0, 1, 0]),
                   "film": {"type": "hdrfilm", "width": W, "height": H}, "sampler": {"type": "independent", "sample_count": SPP}},
        "env": {"type": "constant", "radiance": {"type": "rgb", "value": [0.6, 0.55, 0.6]}},
        "key": {"type": "point", "position": [2, 4, 3], "intensity": {"type": "rgb", "value": [40, 38, 36]}},
        "pill": {"type": "sphere", "radius": 0.6, "to_world": mi.ScalarTransform4f().translate([-0.7, 0.6, 0]).scale([1.6, 1, 1]),
                 "bsdf": {"type": "principled", "base_color": {"type": "rgb", "value": [0.8, 0.1, 0.1]}, "roughness": 0.25}},
        "disc": {"type": "cylinder", "radius": 0.5, "p0": [0, 0, 0], "p1": [0, 0.15, 0], "to_world": mi.ScalarTransform4f().translate([0.9, 0.0, 0.4]),
                 "bsdf": {"type": "principled", "base_color": {"type": "rgb", "value": [0.9, 0.9, 0.95]}, "metallic": 1.0, "roughness": 0.15}},
        "floor": {"type": "rectangle", "to_world": mi.ScalarTransform4f().rotate([1, 0, 0], -90).scale(10),
                  "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.3, 0.32, 0.4]}}},
    })
    t1 = time.time()
    img = np.array(mi.render(scene))
    t2 = time.time()
    write_pfm("mitsuba.pfm", img)
    d = oidn("mitsuba.pfm", "mitsuba_dn.pfm")
    return {"engine": "mitsuba " + mi.__version__, "variant": "llvm_ad_rgb", "spp": SPP, "load_s": round(t1 - t0, 2),
            "render_s": round(t2 - t1, 2), "oidn_s": d}


def luxcore_run():
    import pyluxcore
    pyluxcore.Init(lambda msg: None)
    scn = pyluxcore.Properties()
    scn.SetFromString(f"""
scene.camera.lookat.orig = 0 -4 1.2
scene.camera.lookat.target = 0 0 0.2
scene.camera.fieldofview = 35
scene.lights.sky.type = constantinfinite
scene.lights.sky.color = 0.6 0.55 0.6
scene.lights.key.type = point
scene.lights.key.position = 2 -3 4
scene.lights.key.gain = 40 38 36
scene.materials.red.type = glossy2
scene.materials.red.kd = 0.8 0.1 0.1
scene.materials.red.uroughness = 0.25
scene.materials.red.vroughness = 0.25
scene.materials.floor.type = matte
scene.materials.floor.kd = 0.3 0.32 0.4
""")
    scene = pyluxcore.Scene()
    scene.Parse(scn)
    # a UV sphere (pill) and a floor quad as triangle meshes
    u, v = np.meshgrid(np.linspace(0, np.pi, 48), np.linspace(0, 2 * np.pi, 96))
    verts = np.stack([1.6 * 0.6 * np.sin(u) * np.cos(v) - 0.7, 0.6 * np.sin(u) * np.sin(v), 0.6 * np.cos(u) + 0.6], -1).reshape(-1, 3)
    idx = []
    for i in range(95):
        for j in range(47):
            a, b = i * 48 + j, (i + 1) * 48 + j
            idx += [(a, b, a + 1), (b, b + 1, a + 1)]
    scene.DefineMesh("pillmesh", [tuple(map(float, p)) for p in verts], idx, None, None, None, None)
    scene.DefineMesh("floormesh", [(-10, -10, 0), (10, -10, 0), (10, 10, 0), (-10, 10, 0)], [(0, 1, 2), (0, 2, 3)], None, None, None, None)
    obj = pyluxcore.Properties()
    obj.SetFromString("scene.objects.pill.shape = pillmesh\nscene.objects.pill.material = red\n"
                      "scene.objects.floor.shape = floormesh\nscene.objects.floor.material = floor\n")
    scene.Parse(obj)
    cfg = pyluxcore.Properties()
    cfg.SetFromString(f"""
renderengine.type = PATHCPU
sampler.type = SOBOL
film.width = {W}
film.height = {H}
batch.haltspp = {SPP}
film.imagepipelines.0.0.type = INTEL_OIDN
film.imagepipelines.0.1.type = TONEMAP_LINEAR
film.outputs.0.type = RGB_IMAGEPIPELINE
film.outputs.0.filename = luxcore.png
""")
    t0 = time.time()
    session = pyluxcore.RenderSession(pyluxcore.RenderConfig(cfg, scene))
    session.Start()
    while not session.HasDone():
        time.sleep(0.2)
        session.UpdateStats()
    session.Stop()
    t1 = time.time()
    session.GetFilm().Save()
    return {"engine": "luxcore " + pyluxcore.Version(), "spp": SPP, "render_plus_oidn_s": round(t1 - t0, 2)}


if __name__ == "__main__":
    which = sys.argv[1]
    try:
        print(json.dumps(mitsuba_run() if which == "mitsuba" else luxcore_run()))
    except Exception as e:
        print(json.dumps({"engine": which, "error": repr(e)[:500]}))
        sys.exit(1)
