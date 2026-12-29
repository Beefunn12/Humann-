"""Auto-QC with ffmpeg filters: black frames, frozen frames, loudness, scene cuts, optional VMAF."""
from __future__ import annotations
import json, re, subprocess


def _ff(args):
    p = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", *args, "-f", "null", "-"], capture_output=True, text=True)
    return p.stderr


def has_audio(path):
    out = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
                                   "-of", "csv=p=0", path], text=True)
    return bool(out.strip())


def join_check(path: str, plan: dict) -> dict:
    """Shard joins inside a shot must be invisible: the frame step across a join may not be much larger than the
    steps just before it (a pop, a reset particle system, a camera jump)."""
    import cv2
    import numpy as np
    fps = None
    offs, t = {}, 0
    starts = []
    for c in plan["chunks"]:
        starts.append((c["shot"], c["f0"]))
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(cv2.resize(f, (320, 180)), cv2.COLOR_BGR2GRAY).astype(np.float32))
    shot_start, g = {}, 0
    order = []
    for c in plan["chunks"]:
        if c["shot"] not in shot_start:
            shot_start[c["shot"]] = g
            order.append(c["shot"])
        g = max(g, shot_start[c["shot"]] + c["f1"])
    bad, rows = [], []
    for c in plan["chunks"]:
        if c["f0"] == 0:
            continue
        j = shot_start[c["shot"]] + c["f0"]
        if j < 3 or j >= len(frames):
            continue
        step = float(np.abs(frames[j] - frames[j - 1]).mean())
        before = float(np.mean([np.abs(frames[k] - frames[k - 1]).mean() for k in (j - 1, j - 2)]))
        rows.append({"frame": j, "step": round(step, 2), "before": round(before, 2)})
        if step > 3 * before + 2.0:
            bad.append(j)
    return {"joins": rows, "bad_joins": bad}


def run_qc(path: str, min_scene_gap_s: float = 1.0, ref: str | None = None, plan: dict | None = None) -> dict:
    r: dict = {"file": path}
    log = _ff(["-i", path, "-vf", "blackdetect=d=0.25:pix_th=0.06,freezedetect=n=0.001:d=1.5"])
    r["black"] = re.findall(r"black_start:([\d.]+)", log)
    r["freeze"] = re.findall(r"freeze_start: ([\d.]+)", log)
    log = _ff(["-i", path, "-vf", "select='gt(scene,0.35)',showinfo"])
    cuts = [float(x) for x in re.findall(r"pts_time:([\d.]+)", log)]
    r["scene_cuts"] = cuts
    r["cuts_too_close"] = [b for a, b in zip(cuts, cuts[1:]) if b - a < min_scene_gap_s]
    if has_audio(path):
        log = _ff(["-i", path, "-af", "ebur128=peak=true", "-vn"])
        summary = log[log.rfind("Summary:"):] if "Summary:" in log else log  # per-frame lines start at -70 LUFS
        m = re.findall(r"I:\s+(-?[\d.]+) LUFS", summary)
        tp = re.findall(r"Peak:\s+(-?[\d.]+) dBFS", summary)
        r["lufs"] = float(m[-1]) if m else None
        r["true_peak"] = float(tp[-1]) if tp else None
    if ref:
        log = _ff(["-i", path, "-i", ref, "-lavfi", "libvmaf"])
        m = re.search(r"VMAF score: ([\d.]+)", log)
        r["vmaf"] = float(m.group(1)) if m else "unavailable"
    if plan:
        r.update(join_check(path, plan))
    r["pass"] = not r.get("bad_joins") and not r["black"] and not r["freeze"] and (r.get("lufs") is None or abs(r["lufs"] + 16) <= 1.0)
    return r


def write(r: dict, path: str):
    with open(path, "w") as f:
        json.dump(r, f, indent=1)
