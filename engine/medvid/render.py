"""Render a frame range of one shot to an mp4 chunk (piped to ffmpeg). Deterministic: seeds from shot ids."""
from __future__ import annotations
import json, os, subprocess, time
import numpy as np
from . import registry
from .core.camera import apply_camera, project_point
from .core.grade import pbr_neutral, grain, saturate, bloom
from .core.plate import linear_to_srgb
from .core.labels import draw_label, spotlight


def _layer_target(plugin, ov, t, cam_ctx):
    """Label target that follows a moving layer (layers2d), projected through the camera."""
    if plugin is None or not ov.target_layer or not hasattr(plugin, "layer_pos"):
        return None
    pt = plugin.layer_pos(ov.target_layer, t)
    return project_point(pt, *cam_ctx) if cam_ctx else pt


def finish(lin: np.ndarray, shot, look: dict, t: float, frame_idx: int, seed: int, cam_ctx=None, plugin=None) -> np.ndarray:
    lin = saturate(lin, float(look.get("saturation", 1.12)))
    lin = bloom(lin, float(look.get("bloom", 0.04)))
    out = linear_to_srgb(pbr_neutral(lin * float(look.get("exposure", 1.0))))
    for ov in shot.overlays:
        if ov.type == "label":
            tgt = _layer_target(plugin, ov, t, cam_ctx)
            if tgt is None:
                tgt = project_point(ov.target, *cam_ctx) if cam_ctx else ov.target  # pinned to the plate
            out = draw_label(out, ov.text, tgt, ov.anchor, t - ov.at)
        elif ov.type == "spotlight" and t >= ov.at:
            out = spotlight(out, ov.target, ov.radius, min((t - ov.at) / 0.6, 1.0))
    g = float(look.get("grain_sigma", 2.0))
    return grain(out, g, seed + frame_idx) if g > 0 else out


_PLUGIN = None


def _srgb_frame(i):
    return np.ascontiguousarray(_PLUGIN.frame_u8(i)).tobytes()


def ffmpeg_writer(path: str, size, fps: int, crf: int = 16, preset: str = "medium"):
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
           "-g", str(fps), "-bf", "0", "-movflags", "+faststart", path]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def render_shot(video, shot_id: str, out_path: str, f0: int = 0, f1: int | None = None, base_dir: str = ".",
                scale: float = 1.0, truth_path: str | None = None) -> dict:
    shot = next(s for s in video.shots if s.id == shot_id)
    fps = video.target.fps
    size = (int(video.target.res[0] * scale) // 2 * 2, int(video.target.res[1] * scale) // 2 * 2)
    n = int(round(shot.duration_s * fps))
    f1 = n if f1 is None else min(f1, n)
    plugin = registry.get(shot.type)(shot, size, fps, base_dir)
    depth = plugin.depth()
    look = {**video.look, **shot.grade}
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    w = ffmpeg_writer(out_path, size, fps, crf=int(getattr(video.target, "crf", 20)))
    t_start = time.time()
    n_frames = f1 - f0
    if getattr(plugin, "srgb_out", False):  # plugin finishes its own frames (camera, grade, labels) in sRGB
        plugin.look = look
        procs = int(os.environ.get("MEDVID_PROCS", os.cpu_count() or 1))
        if procs > 1 and f1 - f0 >= 16:  # frames are independent (sims are per-shot + deterministic): use every core
            import multiprocessing as mp
            global _PLUGIN
            _PLUGIN = plugin
            with mp.get_context("fork").Pool(procs) as pool:
                for b in pool.imap(_srgb_frame, range(f0, f1), chunksize=4):
                    w.stdin.write(b)
        else:
            for i in range(f0, f1):
                w.stdin.write(np.ascontiguousarray(plugin.frame_u8(i)).tobytes())
        f0 = f1
    for i in range(f0, f1):
        t = i / fps
        lin = plugin.frame(t)
        ctx = None
        if plugin.camera_after:
            ctx = (lin.shape[:2], size, i / max(n - 1, 1), shot.camera)
            d = plugin.frame_depth() if hasattr(plugin, "frame_depth") else depth
            lin = apply_camera(lin, size, i / max(n - 1, 1), shot.camera, d)
        rgb = finish(lin, shot, look, t, i, plugin.seed, ctx, plugin)
        w.stdin.write((rgb * 255 + 0.5).astype(np.uint8).tobytes())
    w.stdin.close()
    if w.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    stats = {"shot": shot_id, "frames": n_frames, "seconds": round(time.time() - t_start, 3),
             "ms_per_frame": round(1000 * (time.time() - t_start) / max(n_frames, 1), 1), "size": size}
    if truth_path:
        with open(truth_path, "w") as f:
            json.dump({"stats": stats, "truth": plugin.truth}, f)
    return stats


def render_still(video, shot_id: str, t: float, base_dir: str = ".", scale: float = 1.0) -> np.ndarray:
    shot = next(s for s in video.shots if s.id == shot_id)
    size = (int(video.target.res[0] * scale) // 2 * 2, int(video.target.res[1] * scale) // 2 * 2)
    plugin = registry.get(shot.type)(shot, size, video.target.fps, base_dir)
    n = int(round(shot.duration_s * video.target.fps))
    if getattr(plugin, "srgb_out", False):
        plugin.look = {**video.look, **shot.grade}
        return plugin.frame_u8(int(round(t * video.target.fps))).astype(np.float32) / 255.0
    lin = plugin.frame(t)
    ctx, u = None, t * video.target.fps / max(n - 1, 1)
    if plugin.camera_after:
        ctx = (lin.shape[:2], size, u, shot.camera)
        d = plugin.frame_depth() if hasattr(plugin, "frame_depth") else plugin.depth()
        lin = apply_camera(lin, size, u, shot.camera, d)
    return finish(lin, shot, {**video.look, **shot.grade}, t, int(t * video.target.fps), plugin.seed, ctx, plugin)
