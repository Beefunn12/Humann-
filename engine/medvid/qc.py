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


def run_qc(path: str, min_scene_gap_s: float = 1.0, ref: str | None = None) -> dict:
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
    r["pass"] = not r["black"] and not r["freeze"] and (r.get("lufs") is None or abs(r["lufs"] + 16) <= 1.0)
    return r


def write(r: dict, path: str):
    with open(path, "w") as f:
        json.dump(r, f, indent=1)
