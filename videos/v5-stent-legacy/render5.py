import math, random, sys, subprocess, json, os
import numpy as np, cv2
from multiprocessing import Pool
from PIL import Image, ImageFilter, ImageEnhance, ImageDraw, ImageFont

W, H, FPS = 1920, 1080, 30
F = 1.5                                   # canvas = plate * F
# [legacy port] assets live in one folder (V5_ASSETS, default ../stent-v5/assets); v3 sprites were copied there.
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.environ.get('V5_ASSETS', os.path.join(HERE, '..', 'stent-v5', 'assets')))
V3 = ''

def clamp(v, a=0.0, b=1.0): return max(a, min(b, v))
def eio(v): v = clamp(v); return 0.5 - 0.5 * math.cos(math.pi * v)
def eout(v): v = clamp(v); return 1 - (1 - v) ** 3
def lerp(a, b, k): return a + (b - a) * k
def bumpf(x, c, w):
    d = (x - c) / w
    return np.where(np.abs(d) < 1, 0.5 * (1 + np.cos(np.pi * np.clip(d, -1, 1))), 0.0)

# ---------------- timeline from VO ----------------
VO = [l.strip() for l in open('vo.txt') if l.strip()]
DURS = json.load(open('vo_durs.json'))
starts = []; t = 0.45
for i, d in enumerate(DURS):
    starts.append(t); gap = 0.10 if VO[i].endswith(',') else 0.24
    t += d + gap
TAIL = 2.6
DUR = t + TAIL
NF = int(DUR * FPS)
# shot i spans [cut_i, cut_{i+1}); picture leads the word by 2 frames
CUTS = [0.0] + [s - 2 / FPS for s in starts[1:]] + [DUR]

# ---------------- assets ----------------
def load(f): return Image.open(f).convert('RGBA')
def despill(im):
    a = np.asarray(im).astype(np.float32)
    a[..., 1] = np.minimum(a[..., 1], np.maximum(a[..., 0], a[..., 2]) * 1.02)
    al = a[..., 3]
    al = cv2.erode(al, np.ones((3, 3), np.uint8)); a[..., 3] = cv2.GaussianBlur(al, (3, 3), 0)
    return Image.fromarray(a.clip(0, 255).astype(np.uint8), 'RGBA')
def plate(f, scale=F):
    im = Image.open(f).convert('RGB'); im = im.resize((1376, 768), Image.LANCZOS)
    return im.resize((int(1376 * scale), int(768 * scale)), Image.LANCZOS)

P = {}
def getp(name, f):
    if name not in P: P[name] = plate(f)
    return P[name]

rbc = despill(load(V3 + 'rbc.png')); rbc = rbc.crop(rbc.getbbox())
RBC = []
b0 = rbc.copy(); b0.thumbnail((200, 200))
for i in range(24): RBC.append(b0.rotate(i * 15, resample=Image.BICUBIC, expand=True))
crimp = despill(load(V3 + 'cath_crimped.png'))
balloon = despill(load(V3 + 'balloon_open.png'))
stent = despill(load(V3 + 'stent_open.png'))

def cell_sprite(size, rot, ph, bright=1.0, blur=0.0):
    spr = RBC[rot % 24]
    sq = 0.55 + 0.45 * abs(math.cos(ph))
    w = max(3, int(size * spr.width / 200 * sq)); h = max(3, int(size * spr.height / 200))
    s = spr.resize((w, h), Image.BILINEAR)
    if bright < 0.995:
        a = np.asarray(s).astype(np.float32); a[..., :3] *= bright; s = Image.fromarray(a.clip(0, 255).astype(np.uint8), 'RGBA')
    if blur > 0.6:
        pad = int(blur * 3) + 1
        big = Image.new('RGBA', (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0)); big.paste(s, (pad, pad))
        s = big.filter(ImageFilter.GaussianBlur(blur))
    return s
def paste_c(canvas, s, cx, cy):
    canvas.alpha_composite(s, (int(cx - s.width / 2), int(cy - s.height / 2)))

# ---------------- camera ----------------
def camera(canvas, cx, cy, zoom, rot=0.0):
    CW, CH = canvas.size
    s = max(W / CW, H / CH) * max(1.0, zoom)
    a = math.radians(rot)
    # extra zoom so rotated frame stays inside
    s *= (abs(math.cos(a)) + abs(math.sin(a)) * H / W) if rot else 1.0
    hw, hh = W / (2 * s), H / (2 * s)
    ex = abs(math.sin(a)) * hh; ey = abs(math.sin(a)) * hw
    cx = clamp(cx, hw + ex + 1, CW - hw - ex - 1); cy = clamp(cy, hh + ey + 1, CH - hh - ey - 1)
    ca, sa = math.cos(a), math.sin(a)
    m = (ca / s, sa / s, cx - (ca * W / 2 + sa * H / 2) / s,
         -sa / s, ca / s, cy - (-sa * W / 2 + ca * H / 2) / s)
    return canvas.transform((W, H), Image.AFFINE, m, resample=Image.BICUBIC)

# ---------------- labels ----------------
FONT = ImageFont.truetype('Oswald.ttf', 58); FONT.set_variation_by_axes([600])
FONTB = ImageFont.truetype('Oswald.ttf', 120); FONTB.set_variation_by_axes([700])
def label(img, text, lt, x, y, tx, ty, t0=0.15, font=FONT):
    """typewriter yellow-glow label at (x,y) with leader line to target (tx,ty), all output coords"""
    if lt < t0: return img
    n = int(clamp((lt - t0) * 26 / max(1, len(text)) * len(text) / 1.0, 0, len(text)))
    n = min(len(text), int((lt - t0) * 26) + 1)
    line_k = eout((lt - t0) / 0.35)
    lay = Image.new('RGBA', img.size, (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    # leader line from label edge toward target
    bb = font.getbbox(text)
    lx = x - 14 if tx < x else x + bb[2] + 14
    ly = y + (bb[1] + bb[3]) / 2
    ex, ey = lerp(lx, tx, line_k), lerp(ly, ty, line_k)
    d.line([(lx, ly), (ex, ey)], fill=(255, 255, 255, 235), width=4)
    if line_k > 0.98: d.ellipse([tx - 7, ty - 7, tx + 7, ty + 7], fill=(255, 255, 255, 240))
    glow = Image.new('RGBA', img.size, (0, 0, 0, 0)); g = ImageDraw.Draw(glow)
    g.text((x, y), text[:n], font=font, fill=(255, 230, 40, 255))
    glow = glow.filter(ImageFilter.GaussianBlur(9))
    out = img.convert('RGBA'); out.alpha_composite(glow); out.alpha_composite(glow)
    d.text((x + 2, y + 3), text[:n], font=font, fill=(60, 40, 0, 160))
    d.text((x, y), text[:n], font=font, fill=(255, 238, 60, 255))
    out.alpha_composite(lay)
    return out.convert('RGB')

# ================= DIAGONAL CUTAWAY ENGINE (plate A1) =================
P0 = np.array([150., 600.]); U = np.array([0.9220442, -0.3870846]); NV = np.array([0.3870846, 0.9220442])
ANG = math.degrees(math.atan2(U[1], U[0]))          # -24.6
SC = 630.0; BL = 470.0; SL = 440.0                 # lesion centre, balloon len, stent len (plate px)
def nt0(s): return -82 + 70 * bumpf(s, 625, 190)
def nbase(s): return 85 - 27 * np.clip((np.asarray(s, np.float32) - 400) / 550, 0, 1)
def nb0(s): return nbase(s) - (nbase(s) - 10) * bumpf(s, 630, 230)
DIAG = {}
def diag_init():
    if DIAG: return
    pl = getp('A1', 'A1_diag_cut.png'); a = np.asarray(pl)
    CH, CW = a.shape[:2]
    yy, xx = np.mgrid[0:CH, 0:CW].astype(np.float32)
    px, py = xx / F - P0[0], yy / F - P0[1]
    DIAG.update(img=a, S=px * U[0] + py * U[1], N=px * NV[0] + py * NV[1], CW=CW, CH=CH)
def span(s, sc, L, taper=45.0):
    return np.clip((L / 2 + taper - np.abs(s - sc)) / taper, 0, 1) ** 1.0
def edges(s, R, sc):
    """current lumen edges given radius R (balloon/stent) centred at sc"""
    Rk = (R + 3) * span(s, sc, max(BL, SL)) if R > 0 else 0 * s
    return np.minimum(nt0(s), np.maximum(-Rk, -78.0)), np.maximum(nb0(s), np.minimum(Rk, nbase(s) - 3))
def diag_plate(R, sc):
    S, N = DIAG['S'], DIAG['N']
    if R <= 0: return DIAG['img']
    ntk, nbk = edges(S, R, sc); n0t, n0b = nt0(S), nb0(S)
    OT = -150.0
    top = np.where(N < ntk, OT + (N - OT) * (n0t - OT) / np.maximum(ntk - OT, 1e-3), N * n0t / np.minimum(ntk, -1e-3))
    bot = np.where(N > nbk, -OT + (N + OT) * (n0b + OT) / np.minimum(nbk + OT, -1e-3), N * n0b / np.maximum(nbk, 1e-3))
    N0 = np.where(N < 0, np.where(N > OT, top, N), np.where(N < -OT, bot, N))
    dn = N0 - N
    mx = (P0[0] + S * U[0] + N0 * NV[0]) * F; my = (P0[1] + S * U[1] + N0 * NV[1]) * F
    return cv2.remap(DIAG['img'], mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
def to_xy(s, n):
    return ((P0[0] + s * U[0] + n * NV[0]) * F, (P0[1] + s * U[1] + n * NV[1]) * F)
def lumen_mask(R, sc):
    S, N = DIAG['S'], DIAG['N']
    ntk, nbk = edges(S, R, sc)
    m = np.clip((N - ntk - 1) / 4, 0, 1) * np.clip((nbk - 1 - N) / 4, 0, 1) * np.clip((S - 8) / 10, 0, 1) * np.clip((1185 - S) / 10, 0, 1)
    return m.astype(np.float32)

class CellSim:
    """1-D lumen flow with lanes, queuing, obstacle (device)"""
    def __init__(self, n=70, seed=1, r=13.0, E=None, X=None, smax=1260, smin=-160, slen=1180):
        rng = random.Random(seed); self.r = r
        self.E = E or edges; self.X = X or to_xy; self.smax = smax; self.smin = smin; self.slen = slen
        self.c = [dict(s=rng.uniform(smin, smax), f=rng.uniform(0.05, 0.95), d=rng.random(), rot=rng.randrange(24),
                       ph=rng.uniform(0, 6.3), sp=rng.uniform(0.85, 1.15), sz=rng.uniform(0.85, 1.15)) for _ in range(n)]
    def band(self, s, R, sc, dev_on):
        t, b = self.E(np.array([s]), R if dev_on else 0, sc); t, b = float(t[0]), float(b[0])
        if R <= 0 and not dev_on: return t, b
        return t, b
    def step(self, flow, R, sc, dev_len, dev_on):
        r = self.r; cs = sorted(self.c, key=lambda c: -c['s'])
        for i, c in enumerate(cs):
            t, b = self.E(np.array([c['s']]), R if dev_on else 0, sc); w = float((b - t)[0])
            narrow = clamp((90 - w / 2) / 70)
            c['f'] += (0.5 - c['f']) * 0.06 * narrow
            v = 3.2 * c['sp'] * flow * min(3.0, 180.0 / max(w, 40))
            ns = c['s'] + v
            # passable width ahead
            t2, b2 = self.E(np.array([ns + r]), R if dev_on else 0, sc); w2 = float((b2 - t2)[0])
            if dev_on and abs(ns - sc) < dev_len / 2 + r:
                w2 = w2 - 2 * max(R, 16)          # device occupies the centre
            if w2 < 2 * r * 0.75: ns = c['s']     # blocked: queue
            for o in cs[:i]:                       # don't overlap the cell ahead in same lane
                if o['s'] > c['s'] and abs(o['f'] - c['f']) * max(w, 40) < 2 * r * 0.9:
                    ns = min(ns, o['s'] - 2 * r * 0.8)
            c['s'] = max(c['s'], ns) if ns >= c['s'] else c['s']
            c['ph'] += 0.05 * flow
            if c['s'] > self.smax: c['s'] -= (self.smax - self.smin); c['f'] = random.uniform(0.05, 0.95)
    def draw(self, layer, R, sc, depth_sel, dev_on, size_k=1.0):
        for c in self.c:
            if (c['d'] < 0.5) != depth_sel: continue
            s = c['s']
            if s < -20 or s > self.slen + 30: continue
            t, b = self.E(np.array([s]), R if dev_on else 0, sc); t, b = float(t[0]), float(b[0])
            r = self.r * c['sz']
            if dev_on and abs(s - sc) < max(BL, SL) / 2 + r and R > 0:
                # ride in the band above or below the device
                if c['f'] < 0.5: lo, hi = t + r * 1.05, -R - r * 0.9
                else: lo, hi = R + r * 0.9, b - r * 1.05
                fr = (c['f'] * 2) % 1.0
            else:
                lo, hi = t + r * 1.05, b - r * 1.05; fr = c['f']
            if hi < lo: n = (lo + hi) / 2
            else: n = lerp(lo, hi, fr)
            x, y = self.X(s, n)
            sz = 2 * r * F * (0.9 + 0.2 * c['d'])
            br = 0.72 + 0.28 * c['d']
            paste_c(layer, cell_sprite(sz, c['rot'] + int(c['ph'] * 2), c['ph'], br), x, y)

def tube_line(d, pts, w, col=(150, 155, 165), hi=(235, 240, 245)):
    d.line(pts, fill=(60, 62, 70, 255), width=int(w + 4), joint='curve')
    d.line(pts, fill=col + (255,), width=int(w), joint='curve')
    off = [(x - w * 0.18, y - w * 0.18) for x, y in pts]
    d.line(off, fill=hi + (200,), width=max(1, int(w * 0.28)), joint='curve')

def device_layer(dev, CW, CH):
    """dev: dict(wire_tip, cath_tip, cath_on, mode['crimp'|'open'|None], sc, R, Rs, stent_on, defl)"""
    lay = Image.new('RGBA', (CW, CH), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    def cl(s):  # centreline n between plaque edges (wire follows the gap)
        t, b = nt0(np.array([s])), nb0(np.array([s])); return float(((t + b) / 2)[0])
    if dev.get('wire_tip') is not None:
        pts = [to_xy(s, cl(s) * 0.9) for s in np.linspace(-60, dev['wire_tip'], 40)]
        tube_line(d, pts, 3.2, (170, 172, 180))
    if dev.get('cath_tip') is not None:
        ct = dev['cath_tip']
        pts = [to_xy(s, cl(s) * 0.5) for s in np.linspace(-80, ct, 30)]
        tube_line(d, pts, 13 * F * 0.6, (120, 124, 134))
        x, y = to_xy(ct, cl(ct) * 0.5); d.ellipse([x - 6, y - 6, x + 6, y + 6], fill=(40, 40, 46, 255))
    mode = dev.get('mode')
    sc = dev.get('dsc', SC)
    if mode == 'crimp':
        sx = SL * F / 640.0; sy = 34 * F / 136.0
        spr = crimp.resize((int(crimp.width * sx), max(4, int(crimp.height * sy))), Image.LANCZOS)
        spr = spr.rotate(-ANG, resample=Image.BICUBIC, expand=True)
        # sprite stent centre at (700,383.5) -> rotated centre offset
        cx0, cy0 = 700 * sx - crimp.width * sx / 2, 383.5 * sy - crimp.height * sy / 2
        a = math.radians(-ANG)
        ox = cx0 * math.cos(a) + cy0 * math.sin(a); oy = -cx0 * math.sin(a) + cy0 * math.cos(a)
        x, y = to_xy(sc, cl(sc) * 0.5)
        lay.alpha_composite(spr, (int(x + ox - spr.width / 2), int(y + oy - spr.height / 2)))
    if mode == 'open' or dev.get('Rs', 0) > 0:
        R, Rs = dev.get('R', 0), dev.get('Rs', 0)
        if mode == 'open':
            # shaft through the device
            pts = [to_xy(s, 0) for s in np.linspace(-80, sc - BL / 2 + 10, 20)]
            tube_line(d, pts, 13 * F * 0.6, (120, 124, 134))
        x, y = to_xy(sc, 0)
        if mode == 'open' and R > 0:
            bw = BL * F / 920.0; bh = max(6, 2 * R * F)
            b = balloon.resize((int(balloon.width * bw), int(bh * balloon.height / 220.0)), Image.LANCZOS)
            al = 0.86 if not dev.get('defl') else 0.86 * (0.75 + 0.25 * R / 84)
            if dev.get('defl') and R < 60:  # wrinkles: vertical sine squash
                arr = np.asarray(b).astype(np.float32)
                k = (60 - R) / 60
                arr[..., :3] *= (1 - 0.18 * k * (0.5 + 0.5 * np.sin(np.arange(arr.shape[1]) / 7.0)))[None, :, None]
                b = Image.fromarray(arr.clip(0, 255).astype(np.uint8), 'RGBA')
            b.putalpha(b.split()[3].point(lambda v: int(v * al)))
            b = b.rotate(-ANG, resample=Image.BICUBIC, expand=True)
            # balloon body centre x=700 in sprite
            cx0 = 700 * bw - balloon.width * bw / 2; a = math.radians(-ANG)
            ox = cx0 * math.cos(a); oy = -cx0 * math.sin(a)
            lay.alpha_composite(b, (int(x + ox - b.width / 2), int(y + oy - b.height / 2)))
        if Rs > 0:
            x, y = to_xy(SC, 0)
            sw = SL * F / 1274.0; sh = 2 * Rs * F
            st = stent.resize((int(stent.width * sw), max(6, int(sh * stent.height / 343.0))), Image.LANCZOS)
            st = st.rotate(-ANG, resample=Image.BICUBIC, expand=True)
            cx0 = 704 * sw - stent.width * sw / 2; a = math.radians(-ANG)
            ox = cx0 * math.cos(a); oy = -cx0 * math.sin(a)
            lay.alpha_composite(st, (int(x + ox - st.width / 2), int(y + oy - st.height / 2)))
    return lay

def diag_frame(sim, lt, state, dye=None):
    """state: R (balloon), Rs (stent), dev dict, flow"""
    diag_init()
    R_eff = max(state.get('R', 0), state.get('Rs', 0))
    sc = state.get('dev', {}).get('dsc', SC)
    pl = diag_plate(R_eff, SC)
    canvas = Image.fromarray(pl, 'RGB').convert('RGBA')
    CW, CH = DIAG['CW'], DIAG['CH']
    m = lumen_mask(R_eff, SC)
    dev_on = state.get('dev', {}).get('mode') in ('crimp', 'open') or state.get('Rs', 0) > 0
    Rocc = state.get('R', 0) if state.get('dev', {}).get('mode') == 'open' else (16 if state.get('dev', {}).get('mode') == 'crimp' else 0)
    for depth in (False, True):
        lay = Image.new('RGBA', (CW, CH), (0, 0, 0, 0))
        sim.draw(lay, Rocc if Rocc > 0 else R_eff, SC, depth, dev_on and Rocc > 0)
        if depth is True and dye is not None: dye(lay, lt)
        arr = np.asarray(lay).astype(np.float32); arr[..., 3] *= m
        canvas.alpha_composite(Image.fromarray(arr.astype(np.uint8), 'RGBA'))
        if depth is False and (state.get('dev') or state.get('Rs', 0) > 0):
            canvas.alpha_composite(device_layer(dict(state['dev'], R=state.get('R', 0), Rs=state.get('Rs', 0)), CW, CH))
    return canvas

# ================= TUNNEL ENGINE =================
class Tunnel:
    def __init__(self, n=48, seed=3):
        rng = random.Random(seed)
        self.c = [dict(a=rng.uniform(0, 6.283), r=rng.uniform(0.1, 1.0), z=rng.uniform(0.3, 7), rot=rng.randrange(24), ph=rng.uniform(0, 6)) for _ in range(n)]
    def step(self, speed):
        for c in self.c:
            c['z'] -= speed; c['ph'] += 0.03
            if c['z'] < 0.25: c['z'] += 6.8; c['a'] = random.uniform(0, 6.283); c['r'] = random.uniform(0.1, 1.0)
    def draw(self, canvas, vp, R0, lumen_frac, cell=130):
        for c in sorted(self.c, key=lambda c: -c['z']):
            rr = c['r'] * lumen_frac(c['z'])
            x = vp[0] + math.cos(c['a']) * rr * R0 / c['z']; y = vp[1] + math.sin(c['a']) * rr * R0 * 0.95 / c['z']
            size = cell * F / c['z']
            if size > 1100: continue
            br = clamp(0.3 + 0.85 / (c['z'] ** 0.7), 0.25, 1.0)
            bl = 0 if c['z'] > 0.9 else (0.9 - c['z']) * 28
            paste_c(canvas, cell_sprite(size, c['rot'], c['ph'], br, bl), x, y)

# ================= RADIAL (front-on) ENGINE: plate A9 =================
FR = {}
def front_init():
    if FR: return
    a = np.asarray(getp('A9', 'A9_front_lesion.png')); CH, CW = a.shape[:2]
    yy, xx = np.mgrid[0:CH, 0:CW].astype(np.float32)
    cx, cy = 680 * F, 345 * F
    dx, dy = xx - cx, yy - cy; r = np.sqrt(dx * dx + dy * dy) + 1e-3
    FR.update(img=a, dx=dx, dy=dy, r=r, cx=cx, cy=cy, CW=CW, CH=CH)
R_OPEN0, R_WALL = 110 * F, 360 * F
def front_plate(ri):
    front_init()
    if ri <= R_OPEN0: return FR['img']
    r = FR['r']
    rs = np.where(r < ri, r * R_OPEN0 / ri, np.where(r < R_WALL, R_OPEN0 + (r - ri) * (R_WALL - R_OPEN0) / (R_WALL - ri), r))
    k = rs / r
    mx = FR['cx'] + FR['dx'] * k; my = FR['cy'] + FR['dy'] * k
    return cv2.remap(FR['img'], mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
A20 = load('A20_balloon_front.png')
def circ(im, cx, cy, r):
    m = Image.new('L', im.size, 0); ImageDraw.Draw(m).ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
    m = m.filter(ImageFilter.GaussianBlur(2)); out = im.copy(); out.putalpha(Image.fromarray(np.minimum(np.asarray(im.split()[3]), np.asarray(m))))
    return out.crop((int(cx - r), int(cy - r), int(cx + r), int(cy + r)))
A20c = despill(circ(A20, 688, 384, 380))
A21 = despill(load('A21_ring_front.png')); A21 = A21.crop((687 - 350, 399 - 350, 687 + 350, 399 + 350))
_a = np.asarray(A21).copy(); _yy, _xx = np.mgrid[0:700, 0:700]; _rr = np.sqrt((_xx - 350) ** 2 + (_yy - 350) ** 2)
_a[..., 3] = (_a[..., 3] * np.clip((_rr - 225) / 25, 0, 1)).astype(np.uint8); A21 = Image.fromarray(_a, 'RGBA')
def paste_scaled(canvas, spr, cx, cy, radius, src_r, alpha=1.0):
    k = radius / src_r; s = spr.resize((max(2, int(spr.width * k)), max(2, int(spr.height * k))), Image.LANCZOS)
    if alpha < 0.999: s.putalpha(s.split()[3].point(lambda v: int(v * alpha)))
    paste_c(canvas, s, cx, cy)

# ================= helpers for other shots =================
def soft_blob(size, col, seed):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size - 0.5
    r = np.sqrt(xx * xx + yy * yy)
    noise = cv2.GaussianBlur(rng.random((size, size)).astype(np.float32), (0, 0), size / 10)
    noise = (noise - noise.min()) / (np.ptp(noise) + 1e-6)
    a = np.clip(1 - r * 2.1, 0, 1) ** 1.4 * (0.55 + 0.45 * noise)
    img = np.zeros((size, size, 4), np.uint8); img[..., 0], img[..., 1], img[..., 2] = col
    img[..., 3] = (a * 255).astype(np.uint8)
    return Image.fromarray(img, 'RGBA')
DYE = [soft_blob(96, (245, 248, 255), i) for i in range(6)]

def polyline_point(pts, k):
    pts = np.array(pts, np.float32); seg = np.linalg.norm(np.diff(pts, axis=0), axis=1); L = seg.sum()
    tgt = k * L; acc = 0
    out = [tuple(pts[0])]
    for i, l in enumerate(seg):
        if acc + l >= tgt:
            f = (tgt - acc) / max(l, 1e-6); out.append(tuple(pts[i] + (pts[i + 1] - pts[i]) * f)); return out
        acc += l; out.append(tuple(pts[i + 1]))
    return out

def heartbeat(t, bpm=72):
    ph = (t * bpm / 60.0) % 1.0
    return math.exp(-((ph - 0.05) / 0.04) ** 2) + 0.6 * math.exp(-((ph - 0.22) / 0.05) ** 2)

# ================= GRADE =================
Yg, Xg = np.mgrid[0:H, 0:W].astype(np.float32)
VIG = (1 - 0.22 * np.clip(((Xg - W / 2) / (W * 0.62)) ** 2 + ((Yg - H / 2) / (H * 0.62)) ** 2, 0, 1) ** 1.6)[..., None]
GRAIN = [np.random.default_rng(i).normal(0, 1.8, (H, W, 1)).astype(np.float32) for i in range(6)]
def grade(img, f, sat=1.1):
    img = ImageEnhance.Contrast(ImageEnhance.Color(img).enhance(sat)).enhance(1.05)
    a = np.asarray(img).astype(np.float32)
    sb = np.asarray(img.resize((W // 4, H // 4), Image.BILINEAR)).astype(np.float32) - 205
    sb = cv2.resize(cv2.GaussianBlur(np.clip(sb * 3, 0, 255), (0, 0), 6), (W, H))
    return (a + 0.22 * sb) * VIG + GRAIN[f % 6]

exec(open(os.path.join(HERE, 'shots5.py')).read())
