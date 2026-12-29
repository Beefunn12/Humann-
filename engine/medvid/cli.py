"""medvid CLI: lint | plan | render | join | qc | still | audio."""
from __future__ import annotations
import argparse, json, os, sys


def main(argv=None):
    ap = argparse.ArgumentParser("medvid")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("lint", "plan", "render", "still", "timeline"):
        p = sub.add_parser(c)
        p.add_argument("video")
    sub.choices["plan"].add_argument("--shards", type=int, default=20)
    sub.choices["plan"].add_argument("--chunk", type=int, default=90)
    sub.choices["plan"].add_argument("--out", default="build/plan.json")
    sub.choices["plan"].add_argument("--matrix-out", default=None)
    r = sub.choices["render"]
    r.add_argument("--tasks", required=True, help="shot:f0:f1:name,...")
    r.add_argument("--out-dir", default="build/chunks")
    r.add_argument("--scale", type=float, default=1.0)
    s = sub.choices["still"]
    s.add_argument("--shot", required=True); s.add_argument("--t", type=float, default=1.0)
    s.add_argument("--out", required=True); s.add_argument("--scale", type=float, default=0.5)
    sub.choices["timeline"].add_argument("--out", default="build/timeline.otio")
    j = sub.add_parser("join")
    j.add_argument("chunk_dir"); j.add_argument("--out", required=True)
    j.add_argument("--audio"); j.add_argument("--expected-frames", type=int)
    q = sub.add_parser("qc")
    q.add_argument("file"); q.add_argument("--out", default=None); q.add_argument("--ref")
    q.add_argument("--plan", default=None, help="plan.json: also check shard joins")
    pr = sub.add_parser("prep")
    pr.add_argument("video"); pr.add_argument("--models", default="build/models")
    pr.add_argument("--no-tts", action="store_true"); pr.add_argument("--assets-only", action="store_true")
    mo = sub.add_parser("motion", help="camera-compensated optical-flow motion gate")
    mo.add_argument("file"); mo.add_argument("--video", required=True, help="(resolved) video.yaml for the cuts")
    mo.add_argument("--thresholds", default=None); mo.add_argument("--out", default=None)
    mo.add_argument("--calibrate", default=None, help="comma list of shot ids: write thresholds instead of gating")
    a = sub.add_parser("audio")
    a.add_argument("video"); a.add_argument("--out", default="build/mix.wav")
    a.add_argument("--models", default="build/models"); a.add_argument("--no-tts", action="store_true")
    args = ap.parse_args(argv)

    if args.cmd == "join":
        from .join import join
        print(json.dumps(join(args.chunk_dir, args.out, args.audio, args.expected_frames)))
        return 0
    if args.cmd == "prep":
        from .prep import prep
        print(json.dumps(prep(args.video, args.models, args.no_tts, args.assets_only), indent=1))
        return 0
    if args.cmd == "qc":
        from .qc import run_qc, write
        res = run_qc(args.file, ref=args.ref, plan=json.load(open(args.plan)) if args.plan else None)
        if args.out:
            write(res, args.out)
        print(json.dumps(res))
        return 0

    if args.cmd == "motion":
        from .schemas import load_video
        from . import qc_motion as M
        vv = load_video(args.video)
        rep = M.measure(args.file, M.shots_from_video(vv))
        res = {"shots": rep}
        if args.calibrate:
            res["thresholds"] = M.calibrate(rep, set(args.calibrate.split(",")))
            rc = 0
        else:
            thr = json.load(open(args.thresholds or os.path.join(os.path.dirname(__file__), "qc_motion.json")))
            res["fails"] = M.gate(rep, thr)
            res["pass"] = not res["fails"]
            rc = 0 if res["pass"] else 1
        if args.out:
            json.dump(res, open(args.out, "w"), indent=1)
        print(json.dumps({k: v for k, v in res.items() if k != "shots"}, indent=1))
        return rc

    from .schemas import load_video
    v = load_video(args.video)
    base = os.path.dirname(os.path.abspath(args.video))
    if args.cmd == "lint":
        from .lint import lint
        errs = lint(v)
        print("\n".join(errs) or f"ok: {v.slug} ({len(v.shots)} shots, {sum(s.duration_s for s in v.shots):.1f} s)")
        return 1 if errs else 0
    if args.cmd == "plan":
        from .plan import make_plan, dump
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        p = make_plan(v, args.shards, args.chunk, base)
        p["total_frames"] = sum(int(round(s.duration_s * v.target.fps)) for s in v.shots)
        dump(p, args.out)
        if args.matrix_out:
            with open(args.matrix_out, "w") as f:
                f.write(json.dumps(p["matrix"]))
        print(json.dumps({"shards": len(p["matrix"]["include"]), "chunks": len(p["chunks"]), "frames": p["total_frames"]}))
        return 0
    if args.cmd == "render":
        from .render import render_shot
        os.makedirs(args.out_dir, exist_ok=True)
        stats = []
        for task in filter(None, args.tasks.split(",")):
            sid, f0, f1, name = task.split(":")
            stats.append(render_shot(v, sid, os.path.join(args.out_dir, name), int(f0), int(f1), base, args.scale,
                                     truth_path=os.path.join(args.out_dir, name + ".truth.json")))
            print(json.dumps(stats[-1]), flush=True)
        return 0
    if args.cmd == "still":
        import numpy as np
        from PIL import Image
        from .render import render_still
        img = render_still(v, args.shot, args.t, base, args.scale)
        Image.fromarray((img * 255 + 0.5).astype(np.uint8)).save(args.out)
        return 0
    if args.cmd == "timeline":
        from .timeline import to_otio
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        print(to_otio(v, args.out))
        return 0
    if args.cmd == "audio":
        import yaml
        from .audio.mix import mix
        spec = yaml.safe_load(open(args.video)).get("audio", {})
        dur = sum(s.duration_s for s in v.shots)
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        if spec.get("mix_wav"):  # a finished mix supplied with the video (e.g. made elsewhere / earlier)
            import shutil
            shutil.copyfile(os.path.join(base, spec["mix_wav"]), args.out)
            print(json.dumps({"mix_wav": spec["mix_wav"], "copied_to": args.out}))
            return 0
        if spec.get("sound") is not None:   # generic v5-style sound design, fully data-driven
            from .audio.sound import render as sound_render
            raw = yaml.safe_load(open(args.video))
            dur = float((raw.get("look") or {}).get("end_s") or dur)
            print(json.dumps(sound_render(raw, base, args.out, dur)))
            return 0
        vo_wav = None
        if spec.get("vo_wav") and os.path.exists(os.path.join(base, spec["vo_wav"])):
            vo_wav = os.path.join(base, spec["vo_wav"])  # measured once by `medvid prep`
        elif spec.get("vo") and not args.no_tts:
            from .audio.tts import synth
            vo_wav = os.path.join(os.path.dirname(args.out) or ".", "vo.wav")
            print(json.dumps(synth(spec["vo"], vo_wav, args.models, spec.get("voice", "am_michael"), spec.get("speed", 0.95))))
        print(json.dumps(mix(dur, args.out, vo_wav, spec.get("sfx", []))["measured"]))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
