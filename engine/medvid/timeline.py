"""Timeline: shots (+ optional vo.json sentence times) -> cut list, exported to OpenTimelineIO if available.
Cuts land `cut_lead` seconds before the sentence they illustrate."""
from __future__ import annotations
import json


def cut_list(video, vo: dict | None = None, cut_lead: float = 0.25):
    t, rows = 0.0, []
    for s in video.shots:
        rows.append({"shot": s.id, "start": round(t, 3), "end": round(t + s.duration_s, 3)})
        t += s.duration_s
    if vo:  # align each shot whose id maps to a sentence id via params.sentence
        starts = {x["id"]: x["start"] for x in vo.get("sentences", [])}
        for r, s in zip(rows, video.shots):
            sid = s.params.get("sentence")
            if sid in starts:
                r["vo_cut"] = max(0.0, round(starts[sid] - cut_lead, 3))
    return rows


def to_otio(video, path: str, vo: dict | None = None):
    try:
        import opentimelineio as otio
    except ImportError:
        with open(path.replace(".otio", ".json"), "w") as f:
            json.dump(cut_list(video, vo), f, indent=1)
        return path.replace(".otio", ".json")
    fps = video.target.fps
    tl = otio.schema.Timeline(name=video.slug)
    tr = otio.schema.Track(name="V1")
    tl.tracks.append(tr)
    for s in video.shots:
        rng = otio.opentime.TimeRange(otio.opentime.RationalTime(0, fps), otio.opentime.RationalTime(round(s.duration_s * fps), fps))
        tr.append(otio.schema.Clip(name=s.id, source_range=rng, metadata={"medvid": {"type": s.type}}))
    otio.adapters.write_to_file(tl, path)
    return path
