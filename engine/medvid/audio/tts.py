"""Kokoro-82M ONNX TTS (weights Apache-2.0, kokoro-onnx MIT). Model files come from the kokoro-onnx GitHub
release (no Hugging Face). One sentence per call; pauses inserted after each sentence; writes vo.json."""
from __future__ import annotations
import hashlib, json, os, time, urllib.request
import numpy as np

REL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/"  # v1.1 = with durations
FILES = {"kokoro-v1.0.onnx": "beb0d1848dee9a49da392cc3df26958d46cfa35d321edf434f52949153f0df3a",
         "voices-v1.0.bin": "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d"}
SR = 24000


def fetch_models(dest: str) -> dict:
    baked = os.environ.get("MEDVID_KOKORO_DIR")  # toolbox image ships the sha-checked models here
    if baked and all(os.path.exists(os.path.join(baked, n)) for n in FILES):
        dest = baked
    os.makedirs(dest, exist_ok=True)
    paths = {}
    for name, sha in FILES.items():
        p = os.path.join(dest, name)
        if not os.path.exists(p):
            urllib.request.urlretrieve(REL + name, p)
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        if h != sha:
            raise SystemExit(f"sha256 mismatch for {name}: {h}")
        paths[name] = p
    return paths


def synth(sentences: list[dict], out_wav: str, model_dir: str, voice="am_michael", speed=0.95) -> dict:
    import soundfile as sf
    from kokoro_onnx import Kokoro
    m = fetch_models(model_dir)
    k = Kokoro(m["kokoro-v1.0.onnx"], m["voices-v1.0.bin"])
    audio, t, meta, t0 = [], 0.1, [], time.time()
    audio.append(np.zeros(int(0.1 * SR), np.float32))
    for s in sentences:
        y, sr = k.create(s["text"], voice=voice, speed=speed, lang="en-us")
        assert sr == SR
        audio.append(y.astype(np.float32))
        meta.append({"id": s["id"], "start": round(t, 3), "end": round(t + len(y) / SR, 3)})
        t += len(y) / SR
        pause = float(s.get("pause_after_s", 1.0))
        audio.append(np.zeros(int(pause * SR), np.float32))
        t += pause
    y = np.concatenate(audio)
    sf.write(out_wav, y, SR)
    vo = {"voice": f"kokoro/{voice}", "speed": speed, "sentences": meta, "duration": round(len(y) / SR, 3),
          "synth_seconds": round(time.time() - t0, 2), "rtf": round((time.time() - t0) / (len(y) / SR), 3)}
    with open(out_wav.replace(".wav", ".json"), "w") as f:
        json.dump(vo, f, indent=1)
    return vo


def _words(text: str) -> list[str]:
    import re
    return re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]*", text)


def word_times(text: str, n_samples: int, timings) -> list[dict]:
    """Group Kokoro phoneme timings into words (split on spaces). When the phoneme-word count differs from the
    text's word count (numbers, hyphens), fall back to spreading the words by character share of the span."""
    words = _words(text)
    groups, cur = [], None
    for tm in [*(timings or []), None]:
        if tm is not None and tm.phoneme.strip() and tm.phoneme not in ".,;:!?\u2014-\u2026\"'()":
            cur = [tm.start, tm.end] if cur is None else [cur[0], tm.end]
            continue
        if cur is not None:
            groups.append(cur)
        cur = None
    if timings and len(groups) == len(words):
        return [{"w": w, "start": round(a, 3), "end": round(b, 3)} for w, (a, b) in zip(words, groups)]
    total = n_samples / SR
    t0 = groups[0][0] if groups else 0.05
    t1 = groups[-1][1] if groups else total - 0.05
    chars = [len(w) + 1 for w in words]
    acc, out = 0, []
    for w, c in zip(words, chars):
        a = t0 + (t1 - t0) * acc / sum(chars)
        acc += c
        out.append({"w": w, "start": round(a, 3), "end": round(t0 + (t1 - t0) * acc / sum(chars), 3), "approx": True})
    return out


def synth_timed(sentences: list[dict], out_wav: str, model_dir: str, voice="am_michael", speed=0.95,
                lead_in: float = 0.1) -> dict:
    """Like synth(), plus word timings per sentence (absolute seconds) from kokoro-onnx >= 0.7 create_timed."""
    import soundfile as sf
    from kokoro_onnx import Kokoro
    m = fetch_models(model_dir)
    k = Kokoro(m["kokoro-v1.0.onnx"], m["voices-v1.0.bin"])
    timed = bool(getattr(k, "has_timings", False))
    audio, t, meta, t0 = [np.zeros(int(lead_in * SR), np.float32)], lead_in, [], time.time()
    for s in sentences:
        if timed:
            y, sr, tim = k.create_timed(s["text"], voice=voice, speed=speed, lang="en-us")
        else:
            (y, sr), tim = k.create(s["text"], voice=voice, speed=speed, lang="en-us"), None
        y = np.asarray(y, np.float32)
        words = word_times(s["text"], len(y), tim)
        meta.append({"id": s["id"], "text": s["text"], "start": round(t, 3), "end": round(t + len(y) / SR, 3),
                     "words": [{**w, "start": round(t + w["start"], 3), "end": round(t + w["end"], 3)} for w in words]})
        audio.append(y)
        t += len(y) / SR
        pause = float(s.get("pause_after_s", 0.5))
        audio.append(np.zeros(int(pause * SR), np.float32))
        t += pause
    y = np.concatenate(audio)
    sf.write(out_wav, y, SR)
    vo = {"voice": f"kokoro/{voice}", "speed": speed, "timed": timed, "sentences": meta,
          "duration": round(len(y) / SR, 3), "synth_seconds": round(time.time() - t0, 2)}
    with open(out_wav.replace(".wav", ".json"), "w") as f:
        json.dump(vo, f, indent=1)
    return vo
