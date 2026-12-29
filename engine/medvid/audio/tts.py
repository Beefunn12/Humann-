"""Kokoro-82M ONNX TTS (weights Apache-2.0, kokoro-onnx MIT). Model files come from the kokoro-onnx GitHub
release (no Hugging Face). One sentence per call; pauses inserted after each sentence; writes vo.json."""
from __future__ import annotations
import hashlib, json, os, time, urllib.request
import numpy as np

REL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
FILES = {"kokoro-v1.0.onnx": "7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5",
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
