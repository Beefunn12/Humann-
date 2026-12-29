"""Compare candidate renders with a reference video, frame-exact (any topic).
  python tools/compare_videos.py --ref ref.mp4 --cand name=path.mp4 ... --frames 60,700,... [--sheet out.jpg --sheet-frames a,b,c]
     [--regress spec.json] --out report.json
PSNR (dB, RGB) and SSIM (luma, Gaussian 11x11, sigma 1.5) per frame and pair (ref vs each candidate, and candidate vs
candidate); frame count / duration via ffprobe; black/freeze detection and EBU R128 loudness via ffmpeg; optional
medvid regress checks; optional side-by-side contact sheet (one row per frame, one column per video)."""
import argparse, json, re, subprocess
import numpy as np
import cv2


def probe(p):
    o = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-count_packets", "-show_entries",
                                            "stream=codec_type,nb_read_packets,width,height,r_frame_rate,duration:format=duration",
                                            "-of", "json", p]))
    v = next(s for s in o["streams"] if s["codec_type"] == "video")
    a = next((s for s in o["streams"] if s["codec_type"] == "audio"), {})
    return {"frames": int(v["nb_read_packets"]), "size": [v["width"], v["height"]], "fps": v["r_frame_rate"],
            "duration": float(o["format"]["duration"]), "video_s": float(v.get("duration", 0)), "audio_s": float(a.get("duration", 0) or 0)}


def frame(p, n):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", p, "-vf", f"select=eq(n\\,{n})", "-vframes", "1", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(1080, -1, 3)


def psnr(a, b):
    m = ((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean()
    return 99.0 if m == 0 else round(10 * np.log10(255 ** 2 / m), 2)


def ssim(a, b):
    x = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float64)
    y = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float64)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    g = lambda z: cv2.GaussianBlur(z, (11, 11), 1.5)
    mx, my = g(x), g(y)
    sxx, syy, sxy = g(x * x) - mx * mx, g(y * y) - my * my, g(x * y) - mx * my
    s = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx * mx + my * my + C1) * (sxx + syy + C2))
    return round(float(s.mean()), 5)


def qc(p):
    err = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", p, "-vf", "blackdetect=d=0.5:pix_th=0.08,freezedetect=n=0.001:d=2",
                          "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr
    blacks = re.findall(r"black_start:([\d.]+) black_end:([\d.]+)", err)
    freezes = re.findall(r"freeze_start: ([\d.]+)", err)
    I = re.findall(r"I:\s+(-?[\d.]+) LUFS", err)
    LRA = re.findall(r"LRA:\s+([\d.]+) LU", err)
    TP = re.findall(r"Peak:\s+(-?[\d.]+) dBFS", err)
    return {"black": blacks, "freeze_starts": freezes, "lufs": float(I[-1]) if I else None,
            "lra": float(LRA[-1]) if LRA else None, "true_peak": float(TP[-1]) if TP else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True); ap.add_argument("--ref-name", default="original")
    ap.add_argument("--cand", action="append", default=[])
    ap.add_argument("--frames", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--sheet"); ap.add_argument("--sheet-frames")
    ap.add_argument("--regress")
    a = ap.parse_args()
    vids = {a.ref_name: a.ref, **dict(c.split("=", 1) for c in a.cand)}
    names = list(vids)
    rep = {"probe": {k: probe(v) for k, v in vids.items()}, "qc": {k: qc(v) for k, v in vids.items()}, "frames": {}}
    pairs = [(names[0], n) for n in names[1:]] + [(names[i], names[j]) for i in range(1, len(names)) for j in range(i + 1, len(names))]
    for n in [int(x) for x in a.frames.split(",")]:
        F = {k: frame(v, n) for k, v in vids.items()}
        rep["frames"][n] = {f"{p}|{q}": {"psnr": psnr(F[p], F[q]), "ssim": ssim(F[p], F[q])} for p, q in pairs}
    summ = {}
    for p, q in pairs:
        k = f"{p}|{q}"
        ps = [rep["frames"][n][k]["psnr"] for n in rep["frames"]]
        ss = [rep["frames"][n][k]["ssim"] for n in rep["frames"]]
        summ[k] = {"psnr_mean": round(float(np.mean(ps)), 2), "psnr_min": min(ps), "ssim_mean": round(float(np.mean(ss)), 5), "ssim_min": min(ss)}
    rep["summary"] = summ
    if a.regress:
        from medvid import regress
        spec = json.load(open(a.regress))
        rep["regress"] = {k: regress.run(v, spec) for k, v in vids.items()}
    if a.sheet:
        rows = []
        for n in [int(x) for x in (a.sheet_frames or a.frames).split(",")]:
            tiles = []
            for k, v in vids.items():
                im = cv2.resize(cv2.cvtColor(frame(v, n), cv2.COLOR_RGB2BGR), (640, 360), interpolation=cv2.INTER_AREA)
                cv2.rectangle(im, (0, 0), (640, 34), (0, 0, 0), -1)
                cv2.putText(im, f"{k}  frame {n} ({n / 30:.2f} s)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                tiles.append(im)
            rows.append(np.hstack(tiles))
        cv2.imwrite(a.sheet, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    json.dump(rep, open(a.out, "w"), indent=1)
    print(json.dumps({"summary": summ, "probe": rep["probe"], "qc": rep["qc"], "regress": rep.get("regress")}, indent=1))


if __name__ == "__main__":
    main()
