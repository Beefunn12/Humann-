import numpy as np, wave, json, subprocess
SR = 44100
DURS = json.load(open('vo_durs.json')); VO = [l.strip() for l in open('vo.txt') if l.strip()]
starts = []; t = 0.45
for i, d in enumerate(DURS):
    starts.append(t); t += d + (0.10 if VO[i].endswith(',') else 0.24)
DUR = t + 2.6; N = int(SR * DUR); tt = np.arange(N) / SR
CUTS = [0.0] + [s - 2 / 30 for s in starts[1:]]
rng = np.random.default_rng(1)
def env(start, a, sus, r):
    e = np.zeros(N); i0 = int(start * SR)
    seg = np.concatenate([np.linspace(0, 1, max(1, int(a * SR))), np.ones(int(sus * SR)), np.linspace(1, 0, max(1, int(r * SR)))])
    i0 = max(0, i0); i1 = min(N, i0 + len(seg)); e[i0:i1] = seg[:i1 - i0]; return e
def band(x, lo, hi):
    X = np.fft.rfft(x); fr = np.fft.rfftfreq(len(x), 1 / SR); X[(fr < lo) | (fr > hi)] = 0; return np.fft.irfft(X, len(x))
def nt(m): return 440 * 2 ** ((m - 69) / 12)
def hit(at, dur, fn):
    i0 = int(at * SR); n = int(dur * SR); i1 = min(N, i0 + n); x = np.arange(i1 - i0) / SR; return i0, i1, x
# ---- music: warm pad + piano arps + soft pulse, continuous ----
chords = [[57, 60, 64, 69], [53, 57, 60, 65], [48, 52, 55, 60], [55, 59, 62, 67]]
mus = np.zeros(N); L = 4.4
for ci in range(int(DUR / L) + 1):
    ch = chords[ci % 4]; st = ci * L
    e = env(max(0, st - 0.5), 1.0, L - 0.5, 1.2)
    for m in ch:
        f = nt(m - 12); mus += 0.045 * e * (np.sin(2 * np.pi * f * tt) + 0.5 * np.sin(2 * np.pi * f * 1.004 * tt + 1) + 0.2 * np.sin(4 * np.pi * f * tt))
    f = nt(ch[0] - 24); mus += 0.05 * e * np.sin(2 * np.pi * f * tt)
    arp = [ch[0], ch[2], ch[1], ch[3], ch[2], ch[1], ch[3], ch[2]]
    for k, m in enumerate(arp):
        i0, i1, x = hit(st + k * 0.55, 1.6, None)
        if i0 >= N: continue
        f = nt(m + 12); mus[i0:i1] += 0.05 * np.exp(-x * 3.2) * (np.sin(2 * np.pi * f * x) + 0.3 * np.sin(4 * np.pi * f * x)) * np.minimum(1, x * 200)
rev = mus.copy()
for dly, g in ((0.113, 0.35), (0.271, 0.28), (0.397, 0.22), (0.53, 0.16)):
    d = int(dly * SR); rev[d:] += g * mus[:-d]
mus = rev * env(0, 1.2, DUR - 3.4, 2.2)
# ---- sfx ----
sfx = np.zeros(N); noise = rng.standard_normal(N)
wh = band(noise, 250, 2200); low = band(noise, 40, 380); hiss = band(noise, 2500, 9000); mid = band(noise, 600, 3000)
for c in CUTS[1:]:
    sfx += 0.16 * wh * env(c - 0.32, 0.32, 0.0, 0.35)
def slide(a, b, g=0.07): global sfx; sfx += g * hiss * env(a, 0.2, max(0, b - a - 0.4), 0.2)
def inflate(a, b, g=0.22):
    global sfx; e = env(a, (b - a) * 0.9, 0, (b - a) * 0.1 + 0.2)
    sfx += g * low * e + 0.05 * hiss * e
    sfx += 0.08 * np.sin(2 * np.pi * (60 + 60 * np.clip((tt - a) / max(0.1, b - a), 0, 1)) * tt) * e
def click(at, g=0.45):
    for o, gg in ((0, g), (0.11, g * 0.6)):
        i0, i1, x = hit(at + o, 0.25, None)
        sfx[i0:i1] += gg * np.exp(-x * 38) * (np.sin(2 * np.pi * 2500 * x) + 0.6 * np.sin(2 * np.pi * 3700 * x) + 0.3 * np.sin(2 * np.pi * 5200 * x))
def puff(at, g=0.18):
    global sfx; sfx += g * band(noise, 120, 900) * env(at, 0.04, 0.05, 0.35)
def ticks(at, n, rate=26, g=0.06):
    for k in range(n):
        i0, i1, x = hit(at + k / rate, 0.03, None); sfx[i0:i1] += g * np.exp(-x * 300) * np.sin(2 * np.pi * 4200 * x)
def thump(at, g=0.4):
    i0, i1, x = hit(at, 0.45, None); sfx[i0:i1] += g * np.exp(-x * 9) * np.sin(2 * np.pi * (70 - 25 * x) * x)
def beat(a, b, g=0.35):
    k = a
    while k < b:
        for o, gg in ((0, 1), (0.24, 0.65)):
            i0, i1, x = hit(k + o, 0.3, None); sfx[i0:i1] += g * gg * np.exp(-x * 16) * np.sin(2 * np.pi * (55 - 15 * x) * x)
        k += 60 / 72
C = CUTS + [DUR]
def T(i): return C[i + 1] - C[i]
inflate(0.5, 2.6); click(2.6)
beat(C[3], C[5], 0.4)
slide(C[5] + 0.3, C[6] - 0.3, 0.06); ticks(C[5] + 0.9, 8)
ticks(C[4] + 0.35, 11)
sfx += 0.05 * mid * env(C[6], 0.5, T(6) - 1.0, 0.5)        # catheter travelling up the arm
for k in range(20): puff(C[8] + 0.35 + k * 0.14, 0.12)
sfx += 0.08 * wh * env(C[9], 0.4, 1.5, 0.6)                 # dye spreading on screen
for k in range(12): puff(C[10] + 0.2 + k * 0.2, 0.07)
slide(C[11] + 0.1, C[12] - 0.1, 0.05)
ticks(C[13] + 0.3, 5)
slide(C[14], C[14] + 0.66 * T(14), 0.07); inflate(C[14] + 0.66 * T(14), C[16] + 0.7 * T(16)); click(C[16] + 0.7 * T(16))
sfx += 0.18 * low * env(C[17] + 0.2, 0.6, 1.0, 0.4)        # pressing
sfx += 0.12 * hiss * env(C[18], 0.05, 0.6, 0.3); slide(C[18] + 0.9, C[19], 0.07)
sfx += 0.04 * hiss * env(C[20], 0.5, T(20) - 1, 0.5)        # drug shimmer
slide(C[22] + 0.1, C[23] - 0.1, 0.06)
thump(C[23] + 1.0, 0.35)
ticks(C[24] + 0.5, 30, 37, 0.05); thump(C[24] + 2.3, 0.4)
sfx += 0.12 * wh * env(C[25], 0.3, T(25) - 0.6, 0.3)        # rushing flow
ticks(C[27] + 0.6, 23)
beat(C[28], DUR - 1.0, 0.3)
bed = 0.5 * mus + 0.75 * sfx
bed /= np.abs(bed).max() / 0.6
def wr(name, x):
    x = np.clip(x, -1, 1); w = wave.open(name, 'wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((x * 32767).astype(np.int16).tobytes()); w.close()
wr('bed5.wav', bed)
# VO track
import soundfile as sf
vo = np.zeros(N)
for i in range(29):
    a, sr = sf.read(f'vo_{i+1:02d}.wav')
    a = np.interp(np.arange(int(len(a) * SR / sr)) / SR, np.arange(len(a)) / sr, a)
    i0 = int(starts[i] * SR); i1 = min(N, i0 + len(a)); vo[i0:i1] += a[:i1 - i0]
wr('vo5.wav', vo / np.abs(vo).max() * 0.9)
print('DUR', DUR)
