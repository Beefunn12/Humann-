"""Join chunks with concat demuxer (-c copy, no re-encode), optionally mux audio, verify frame count."""
from __future__ import annotations
import glob, json, os, subprocess


def probe_frames(path: str) -> int:
    out = subprocess.check_output(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0",
                                   "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", path], text=True)
    return int(out.strip().split(",")[0])


def join(chunk_dir: str, out: str, audio: str | None = None, expected_frames: int | None = None) -> dict:
    files = sorted(glob.glob(os.path.join(chunk_dir, "*.mp4")))
    if not files:
        raise SystemExit("no chunks")
    lst = os.path.join(chunk_dir, "concat.txt")
    with open(lst, "w") as f:
        f.writelines(f"file '{os.path.abspath(p)}'\n" for p in files)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst]
    if audio:
        cmd += ["-i", audio, "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k", "-shortest"]
    cmd += ["-c:v", "copy", "-movflags", "+faststart", out]
    subprocess.check_call(cmd)
    n = probe_frames(out)
    res = {"chunks": len(files), "frames": n, "expected": expected_frames, "ok": expected_frames in (None, n)}
    with open(out + ".join.json", "w") as f:
        json.dump(res, f)
    if not res["ok"]:
        raise SystemExit(f"frame count mismatch: {n} != {expected_frames}")
    return res
