"""medvid prep: everything a video needs ONCE before the 20 render machines start.
  1. voice-over (Kokoro, word timings) -> prep/vo.wav, prep/vo.json, prep/captions.srt
  2. timeline from the voice: each shot with `sentence` lasts from its cut to the next cut; a cut lands
     `cut_lead` s before its sentence; the last shot holds `tail_s` after the voice
  3. word-locked timing: overlays with at_word, drivers with w0/u0/u1, sfx with shot + word/at
  4. per-plate depth, layers split from plates (matte + inpaint), cleaned sprites, matte contact sheet
Writes <video>.resolved.yaml beside the input; plan/render/audio then use the resolved file."""
from __future__ import annotations
import copy, json, os, re
import yaml


def _norm(w: str) -> str:
    return re.sub(r"[^a-z0-9]", "", w.lower())


def _word_time(sent: dict, word: str, nth: int = 1):
    target, k = _norm(word), 0
    for w in sent.get("words", []):
        if _norm(w["w"]) == target or (len(target) > 3 and _norm(w["w"]).startswith(target)):
            k += 1
            if k == nth:
                return w["start"]
    raise ValueError(f"word '{word}' not found in sentence {sent['id']}: {sent['text']}")


def segment_timeline(seg: dict, n_shots: int, fps: int, base_dir: str = "."):
    """VO-segment timeline (one pre-recorded voice segment per shot): segment k starts after a lead-in, each
    segment is followed by a short gap (shorter after a comma), the picture cuts `picture_lead_frames` before its
    segment, the video holds `tail_s` after the last one. Returns exact cuts and the frames of each shot, assigning
    video frame f to the shot whose [cut_i, cut_i+1) contains f/fps (so shard renders match a sequential render)."""
    durs = seg["durs"] if isinstance(seg["durs"], list) else json.load(open(os.path.join(base_dir, seg["durs"])))
    texts = seg.get("texts", [])
    if isinstance(texts, str):
        texts = [line.strip() for line in open(os.path.join(base_dir, texts)) if line.strip()]
    if len(durs) != n_shots:
        raise ValueError(f"{len(durs)} voice segments but {n_shots} shots")
    t, starts = float(seg.get("lead_in_s", 0.45)), []
    for i, d in enumerate(durs):
        starts.append(t)
        comma = i < len(texts) and texts[i].endswith(",")
        t += d + (float(seg.get("gap_comma_s", 0.10)) if comma else float(seg.get("gap_s", 0.24)))
    end = t + float(seg.get("tail_s", 2.6))
    nf = int(end * fps)
    cuts = [0.0] + [s - int(seg.get("picture_lead_frames", 2)) / fps for s in starts[1:]] + [end]
    first, count = [None] * n_shots, [0] * n_shots
    for f in range(nf):
        tt = f / fps
        i = next((j for j in range(len(cuts) - 1) if cuts[j] <= tt < cuts[j + 1]), len(cuts) - 2)
        if first[i] is None:
            first[i] = f
        count[i] += 1
    return {"starts": starts, "cuts": cuts, "end": end, "frames": nf, "first": first, "count": count}


def resolve(raw: dict, vo: dict | None, cut_lead: float = 0.25, tail_s: float = 1.2, base_dir: str = ".") -> dict:
    v = copy.deepcopy(raw)
    shots = v["shots"]
    sents = {s["id"]: s for s in (vo or {}).get("sentences", [])}
    seg = v.get("audio", {}).get("segments")
    fps = int(v.get("target", {}).get("fps", 30))
    # 1) durations from the voice
    if seg:
        tl = segment_timeline(seg, len(shots), fps, base_dir)
        for i, s in enumerate(shots):
            c0, c1 = tl["cuts"][i], tl["cuts"][i + 1]
            s["duration_s"] = tl["count"][i] / fps
            s["_start"] = c0
            s["start_s"], s["span_s"], s["frame0"] = c0, c1 - c0, tl["first"][i]
            s["phase_s"] = tl["first"][i] / fps - c0
        v.setdefault("look", {})["end_s"] = tl["end"]
    elif sents:
        starts = []
        for s in shots:
            sid = s.get("sentence") or s.get("params", {}).get("sentence")
            starts.append(sents[sid]["start"] if sid in sents else None)
        cuts = []
        t = 0.0
        for i, s in enumerate(shots):
            cuts.append(0.0 if i == 0 else (max(t, starts[i] - cut_lead) if starts[i] is not None else t + s["duration_s"]))
            t = cuts[-1]
        end = vo["sentences"][-1]["end"] + tail_s
        for i, s in enumerate(shots):
            nxt = cuts[i + 1] if i + 1 < len(shots) else end
            s["duration_s"] = round(max(0.5, nxt - cuts[i]), 3)
            s["_start"] = round(cuts[i], 3)
    else:
        t = 0.0
        for s in shots:
            s["_start"] = round(t, 3)
            t += s["duration_s"]
    # 2) word-locked overlays / drivers
    for s in shots:
        sid = s.get("sentence") or s.get("params", {}).get("sentence")
        sent = sents.get(sid)
        dur, st = s["duration_s"], s["_start"]
        for ov in s.get("overlays", []):
            if ov.get("at_word") and sent:
                ov["at"] = round(max(0.0, _word_time(sent, ov["at_word"]) - st - 0.05), 3)
        for name, d in s.get("drivers", {}).items():
            span = d.get("t1", 1.0) - d.get("t0", 0.0)
            if d.get("w0") and sent:
                d["t0"] = round(max(0.0, _word_time(sent, d["w0"]) - st), 3)
                d["t1"] = round(min(dur, d["t0"] + float(d.get("span") or span)), 3)
                d["w0"] = None
            if d.get("u0") is not None:
                d["t0"] = round(d["u0"] * dur, 3); d["u0"] = None
            if d.get("u1") is not None:
                d["t1"] = round(d["u1"] * dur, 3); d["u1"] = None
            d["t1"] = min(d["t1"], dur)
            d["t0"] = min(d["t0"], d["t1"])
    # 2b) stage2d: any element or cue with at_word gets t0/at in shot time (label on the word, cue on the word)
    def _walk(els):
        for e in els or []:
            yield e
            yield from _walk(e.get("children") or e.get("elements"))
    for i, s in enumerate(shots):
        if s.get("type") != "stage2d":
            continue
        sid = s.get("sentence") or s.get("params", {}).get("sentence") or (s.get("params", {}).get("vo_index"))
        sent = sents.get(sid) if sid in sents else (vo["sentences"][i] if vo and seg and i < len(vo["sentences"]) else None)
        st = float(s.get("start_s") if s.get("start_s") is not None else s.get("_start", 0.0))
        pr = s.get("params", {})
        for e in list(_walk(pr.get("elements"))) + list(_walk(pr.get("post"))) + list(pr.get("cues") or []):
            w = e.pop("at_word", None)
            if w and sent:
                key = "at" if "kind" in e else "t0"
                t = _word_time(sent, w, int(e.pop("nth", 1))) - st + float(e.pop("word_offset", -0.05))
                e[key] = round(max(0.0, t), 3)
                if key == "at" and e.get("dur") is not None:
                    e["until"] = round(e[key] + float(e.pop("dur")), 3)
    # 3) sfx on shot-relative times / words -> absolute
    by_id = {s["id"]: s for s in shots}
    for e in v.get("audio", {}).get("sfx", []):
        if "shot" in e:
            s = by_id[e.pop("shot")]
            sid = s.get("sentence") or s.get("params", {}).get("sentence")
            if e.get("word") and sid in sents:
                e["t"] = round(_word_time(sents[sid], e.pop("word")) + float(e.pop("at", 0.0)), 3)
            else:
                e["t"] = round(s["_start"] + float(e.pop("at", 0.0)), 3)
    for s in shots:
        st = s.pop("_start", None)
        if st is not None and s.get("start_s") is None:
            s["start_s"], s["frame0"] = st, int(round(st * fps))
    if vo:
        v.setdefault("audio", {})["vo_wav"] = "prep/vo.wav"
    return v


def write_srt(vo: dict, path: str, max_words: int = 7):
    try:
        import pysubs2
    except ImportError:
        return None
    subs = pysubs2.SSAFile()
    for s in vo["sentences"]:
        ws = s["words"]
        for i in range(0, len(ws), max_words):
            chunk = ws[i:i + max_words]
            subs.append(pysubs2.SSAEvent(start=int(chunk[0]["start"] * 1000), end=int(chunk[-1]["end"] * 1000 + 150),
                                         text=" ".join(w["w"] for w in chunk)))
    subs.save(path)
    return path


def prep(video_path: str, models_dir: str = "build/models", no_tts: bool = False, assets_only: bool = False) -> dict:
    from .schemas import Video
    base = os.path.dirname(os.path.abspath(video_path))
    pd = os.path.join(base, "prep")
    os.makedirs(pd, exist_ok=True)
    raw = yaml.safe_load(open(video_path))
    audio = raw.get("audio", {})
    vo = None
    report = {"video": video_path}
    seg = audio.get("segments") or {}
    if audio.get("vo") and seg.get("from_vo"):
        for i, snt in enumerate(audio["vo"]):   # v5 gaps: 0.10 s after a comma, 0.24 s after a sentence
            snt.setdefault("pause_after_s", float(seg.get("gap_comma_s", 0.10)) if snt["text"].rstrip().endswith(",")
                           else float(seg.get("gap_s", 0.24)))
        audio["lead_in_s"] = float(seg.get("lead_in_s", 0.45))
    if audio.get("vo") and not no_tts and not assets_only:
        from .audio.tts import synth_timed
        vo = synth_timed(audio["vo"], os.path.join(pd, "vo.wav"), models_dir, audio.get("voice", "am_michael"),
                         audio.get("speed", 0.95), lead_in=float(audio.get("lead_in_s", 0.1)))
        report["vo"] = {"duration": vo["duration"], "timed": vo["timed"], "synth_s": vo["synth_seconds"]}
        write_srt(vo, os.path.join(pd, "captions.srt"))
    elif os.path.exists(os.path.join(pd, "vo.json")):
        vo = json.load(open(os.path.join(pd, "vo.json")))
    if vo and seg.get("from_vo"):
        seg["durs"] = [round(x["end"] - x["start"], 4) for x in vo["sentences"]]
        seg["texts"] = [x["text"] for x in vo["sentences"]]
        raw.setdefault("audio", {})["segments"] = seg
    res = resolve(raw, vo, float(audio.get("cut_lead_s", 0.25)), float(audio.get("tail_s", 1.2)), base)
    out = video_path[:-5] + ".resolved.yaml" if video_path.endswith(".yaml") else video_path + ".resolved.yaml"
    with open(out, "w") as f:
        yaml.safe_dump(res, f, sort_keys=False, allow_unicode=True)
    v = Video.model_validate(res)
    report["resolved"] = out
    report["durations"] = {s.id: s.duration_s for s in v.shots}
    # assets: building each layers2d plugin once runs depth / split / inpaint / sprite cleaning into prep/
    from . import registry
    import time
    for s in v.shots:
        if s.type != "layers2d":
            continue
        t0 = time.time()
        registry.get(s.type)(s, (v.target.res[0], v.target.res[1]), v.target.fps, base)
        report.setdefault("assets_s", {})[s.id] = round(time.time() - t0, 2)
    from .layers2d.assets import contact_sheet
    report["mattes"] = contact_sheet(base)
    with open(os.path.join(pd, "prep.json"), "w") as f:
        json.dump(report, f, indent=1)
    return report
