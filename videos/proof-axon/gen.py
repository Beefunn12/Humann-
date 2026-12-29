"""Writes video.yaml for the scene3d proof shot (axon). Edit numbers here, re-run, commit both."""
import numpy as np, yaml

xs = np.arange(-22, 51, 4.0)
pts = [[float(x), float(round(0.35 * np.sin(0.18 * x), 3)), float(round(0.45 * np.sin(0.11 * x + 1), 3))] for x in xs]
T0, HOP = 0.6, 1.3
times = [round(T0 + HOP * k, 3) for k in range(8)]
sfx = []
for t in times:  # one wet pulse + soft click per node firing, small bubble as ions rush in
    sfx += [{"kind": "wet_pulse", "t": t, "gain_db": -13}, {"kind": "click", "t": round(t + 0.02, 3), "gain_db": -22},
            {"kind": "bubble", "t": round(t + 0.18, 3), "gain_db": -24}]

scene = {
    "quality": {"spp": 96, "subframes": 2, "shutter": 0.5, "max_depth": 24, "aux_spp": 32, "sss": True, "denoise": True,
                "ion_emitter_weight": 0.005},
    "world": {"env": {"top": [0.02, 0.06, 0.12], "horizon": [0.008, 0.025, 0.055], "bottom": [0.003, 0.008, 0.02], "strength": 1.0},
              "fog": {"color": [0.012, 0.035, 0.07], "density": 0.025, "start": 1.5, "far": 40},
              "halo": {"strength": 0.4, "threshold": 0.8}},
    # all lights sit outside the frustum (checked against the camera path): key above-behind camera, rim above-behind subject
    "lights": [{"pos": [0, 9, 6], "look": [0, 0, 0], "size": [70, 6], "color": [1.0, 0.88, 0.75], "power": 1.0},
               {"pos": [0, 6, -8], "look": [0, 0, 0], "size": [70, 4], "color": [0.35, 0.65, 1.0], "power": 5.0},
               {"pos": [0, -6, 3], "look": [0, 0, 0], "size": [60, 4], "color": [0.5, 0.3, 0.8], "power": 0.5},
               # narrow strip above-front: a crisp wet highlight line along the top of the fibres
               {"pos": [4, 5, 9], "look": [4, 0, 0], "size": [70, 0.5], "color": [1.0, 0.95, 0.9], "power": 28.0},
               # look pass 2: second, cooler strip low-front so the wet ridges catch a lower highlight line too
               {"pos": [4, -4, 9], "look": [4, 0, 0], "size": [70, 0.4], "color": [0.75, 0.88, 1.0], "power": 12.0}],
    "camera": {"aperture": 0.06, "focus": {"mode": "curve_at_look", "curve": "axon", "signal": "impulse"},
               "keys": [{"t": 0, "pos": [-13.5, 1.6, 6.6], "look": [-8.6, -0.2, 0.0], "fov": 40},
                        {"t": 3, "pos": [-4.8, 1.0, 6.2], "look": [0.0, -0.1, 0.0], "fov": 38},
                        {"t": 6.5, "pos": [7.0, 0.5, 5.8], "look": [11.8, 0.1, 0.0], "fov": 36},
                        {"t": 10, "pos": [19.0, 1.2, 6.4], "look": [24.0, 0.0, 0.0], "fov": 38}]},
    "materials": {
        "myelin": {"type": "sss", "ior": 1.42, "roughness": 0.05, "albedo": [0.997, 0.99, 0.958], "density": 14.0, "g": 0.0,
                   # look pass 2: blotchy wet sheen + slow cream/pink/amber colour drift inside the scattering volume
                   "roughness_var": {"min": 0.02, "max": 0.2, "freq": 5, "tile_units": 1.7, "tile_around": 2},
                   "albedo_var": {"alt": [0.997, 0.98, 0.966], "freq": 0.55, "res": [448, 24, 24]},
                   "fallback_color": [0.86, 0.8, 0.66], "clearcoat": 1.0, "roughness_wet": 0.18,
                   "detail": {"pattern": "lamellae", "strength": 0.9, "tile_units": 0.5, "tile_around": 8}},
        "core": {"type": "wet", "color": [0.5, 0.2, 0.42], "roughness": 0.3, "clearcoat": 1.0, "sheen": 0.3,
                 "detail": {"pattern": "pebble", "strength": 0.65, "tile_units": 0.3, "tile_around": 5}},
        "myelin_far": {"type": "wet", "color": [0.7, 0.62, 0.5], "roughness": 0.25, "clearcoat": 0.8,
                       "detail": {"pattern": "lamellae", "strength": 0.2, "tile_units": 0.45, "tile_around": 10}},
        "core_far": {"type": "wet", "color": [0.35, 0.15, 0.3], "roughness": 0.35, "clearcoat": 0.8},
        "protein": {"type": "wet", "color": [0.72, 0.42, 0.85], "roughness": 0.4, "clearcoat": 0.7},
        "ion_na": {"type": "wet", "color": [1.0, 0.62, 0.18], "roughness": 0.15, "clearcoat": 1.0, "specular": 0.8},
        "ion_k": {"type": "wet", "color": [0.55, 0.3, 1.0], "roughness": 0.15, "clearcoat": 1.0, "specular": 0.8},
        "mote": {"type": "wet", "color": [0.55, 0.65, 0.7], "roughness": 0.45, "clearcoat": 0.3}},
    "curves": {"axon": {"points": pts}},
    "signals": {"impulse": {"sheath": "axon_myelin", "mode": "saltatory", "t0": T0, "hop_s": HOP, "travel_frac": 0.45,
                            "start_s": 13.0, "decay_s": 0.45, "node_width": 0.13, "packet_width": 0.35, "wake": 0.12}},
    "objects": [
        {"kind": "sheath", "id": "axon_myelin", "curve": "axon", "radius": 0.62, "segment": 4.2, "gap": 0.3, "taper": 0.75, "per_unit": 100, "sides": 144,
         "phase": 0.0, "material": "myelin", "signal": "impulse", "noise": {"amp": 0.03, "freq": 1.4, "speed": 0.25, "fine_amp": 0.012, "fine_freq": 6.0},
         # look pass 2: no two segments alike, real wrapped-lamella ridges, paranodal loops at each node, soft lumps
         "irregular": {"radius_jitter": 0.07, "taper_jitter": 0.35, "bend": 0.06, "pinch": 0.05, "flatten": 0.035},
         "striations": {"amp": 0.018, "pitch": 0.14, "wraps": 1, "warp": 0.6, "sharp": 0.5},
         "paranode": {"amp": 0.12, "rings": 3, "width": 0.55}, "blebs": {"amp": 0.05, "freq": 2.2},
         "spiral": {"amp": 0.0025, "wraps": 3, "pitch": 0.07}, "breathe": 0.012,
         "glow_through": {"color": [0.25, 0.65, 1.0], "strength": 0.5}},
        {"kind": "tube", "id": "axon_core", "curve": "axon", "radius": 0.3, "material": "core", "sheath": "axon_myelin",
         "emission_from": "impulse", "emission": {"color": [0.25, 0.65, 1.0], "strength": 5.0}, "bulge": 0.12,
         "noise": {"amp": 0.05, "freq": 2.5, "speed": 0.3, "fine_amp": 0.03}},
        {"kind": "channels", "sheath": "axon_myelin", "signal": "impulse", "per_node": 16, "core_radius": 0.3,
         "material": "protein", "size": 0.9, "lumpy": 0.6},
        {"kind": "ions", "id": "ions", "sheath": "axon_myelin", "signal": "impulse", "species": [
            {"name": "Na+", "material": "ion_na", "direction": "in", "per_node": 22, "radius": 0.02, "radial": [0.15, 0.8],
             "spread_s": 0.6, "stagger_s": 0.3, "travel_s": 0.55, "wander": 0.08, "glow": [1.0, 0.55, 0.12], "glow_strength": 6.0, "idle_glow": 0.2},
            {"name": "K+", "material": "ion_k", "direction": "out", "per_node": 12, "radius": 0.02, "radial": [0.12, 0.6],
             "spread_s": 0.5, "stagger_s": 0.4, "travel_s": 0.6, "after_s": 0.35, "wander": 0.08, "glow": [0.55, 0.35, 1.0],
             "glow_strength": 4.0, "idle_glow": 0.2}]},
        {"kind": "motes", "count": 1200, "box": [[-17, -3.4, -5.0], [30, 3.6, 5.6]], "radius": [0.006, 0.022], "max_dist": 11.0,
         "drift": 0.35, "flow": [0.06, 0.015, 0.0], "material": "mote"},
        {"kind": "fibers", "curve": "axon",
         "offsets": [[2.3, -5.0, 1.2, 0.06], [-2.6, -7.0, 2.7, -0.05], [4.2, -10, 0.4, 0.1], [-1.0, -13, 3.3, 0.0]],
         "core": {"radius": 0.29, "material": "core_far"},
         "sheath": {"radius": 0.6, "segment": 4.2, "gap": 0.3, "taper": 0.85, "end_shape": "round", "material": "myelin_far",
                    "irregular": {"radius_jitter": 0.08, "taper_jitter": 0.35, "bend": 0.07, "pinch": 0.06},
                    "noise": {"amp": 0.035, "freq": 1.8, "speed": 0.2}}}],
    "cull_distance": 16.0}

video = {"schema": "medvid.video/1", "slug": "proof-axon",
         "title": "Proof shot: saltatory conduction along a myelinated axon (10 s, real 3D)",
         "topic_area": "neuroscience", "target": {"fps": 30, "res": [1920, 1080]},
         "look": {"saturation": 1.08, "bloom": 0.03, "exposure": 1.0, "grain_sigma": 0.8},
         "shots": [{"id": "s01_axon", "type": "scene3d", "duration_s": 10.0, "params": scene}],
         "audio": {"sfx": sfx}}
hdr = ("# Proof shot for the scene3d plugin: photoreal 3D myelinated axon, an impulse hopping node to node,\n"
       "# Na+ streaming in / K+ out through channels at each node, camera gliding along. Generated by gen.py.\n")
open("video.yaml", "w").write(hdr + yaml.safe_dump(video, sort_keys=False, default_flow_style=None, width=140))
