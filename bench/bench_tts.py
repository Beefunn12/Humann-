"""Benchmark Kokoro ONNX TTS speed (RTF) on the runner with a generic science paragraph."""
import json, os, sys
sys.path.insert(0, "engine")
from medvid.audio.tts import synth
S = [{"id": "s1", "text": "Every second, millions of tiny electrical signals race along your nerves."},
     {"id": "s2", "text": "Each one is a wave of charged atoms rushing in and out of the cell."},
     {"id": "s3", "text": "The fastest signals travel at about one hundred and twenty metres per second."}]
os.makedirs("build", exist_ok=True)
print(json.dumps(synth(S, "build/tts_bench.wav", "build/models")))
