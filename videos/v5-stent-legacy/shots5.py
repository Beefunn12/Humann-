# ---- per-shot definitions (original compositions) ----
LES = (735 * F, 354 * F)   # lesion centre in A1 canvas

def to_out(px, py, cx, cy, zoom, CW, CH):
    s = max(W / CW, H / CH) * max(1.0, zoom)
    hw, hh = W / (2 * s), H / (2 * s)
    cx = clamp(cx, hw + 1, CW - hw - 1); cy = clamp(cy, hh + 1, CH - hh - 1)
    return (px - cx) * s + W / 2, (py - cy) * s + H / 2

# ---------- diag shot states ----------
def st_hook(lt, T):
    if lt < 0.5: return dict(R=0, Rs=0, flow=1.0, dev=dict(mode='crimp', wire_tip=1150, dsc=SC))
    R = lerp(16, 72, eio((lt - 0.5) / 2.1))
    return dict(R=R, Rs=min(74, R + 2), flow=1.0, dev=dict(mode='open', wire_tip=1150, dsc=SC))
def st_dye(lt, T): return dict(R=0, Rs=0, flow=1.0, dev=dict(cath_tip=55))
def st_wire(lt, T): return dict(R=0, Rs=0, flow=1.0, dev=dict(cath_tip=55, wire_tip=lerp(55, 1150, eio(lt / (T * 0.95)))))
def st_arrive(lt, T):
    ta = 0.66 * T
    if lt < ta:
        return dict(R=0, Rs=0, flow=1.0, dev=dict(mode='crimp', wire_tip=1150, dsc=lerp(SC - 760, SC, eio(lt / ta))))
    R = lerp(16, 32, eio((lt - ta) / (T - ta)))
    return dict(R=R, Rs=R + 2, flow=1.0, dev=dict(mode='open', wire_tip=1150, dsc=SC))
def st_expand(lt, T):
    R = lerp(52, 72, eio(lt / (0.7 * T)))
    return dict(R=R, Rs=min(74, R + 2), flow=1.0, dev=dict(mode='open', wire_tip=1150, dsc=SC))
def st_deflate(lt, T):
    if lt < 0.9:
        R = lerp(72, 15, eio(lt / 0.9)); return dict(R=R, Rs=74, flow=1.0, dev=dict(mode='open', wire_tip=1150, dsc=SC, defl=True))
    k = eio((lt - 0.9) / (T - 0.9))
    return dict(R=15, Rs=74, flow=1.0, dev=dict(mode='open', wire_tip=lerp(1150, -100, k), dsc=lerp(SC, SC - 1150, k), defl=True))
def st_final(lt, T): return dict(R=0, Rs=74, flow=1.6, dev=dict())

SIMS = {}
def diag_sim(key, stf, T, seed):
    if key in SIMS: return SIMS[key]
    random.seed(seed)
    sim = CellSim(n=64, seed=seed)
    def stepst(st):
        dev = st.get('dev', {}); mode = dev.get('mode')
        Rocc = st['R'] if mode == 'open' else (16 if mode == 'crimp' else 0)
        sim.step(st['flow'], max(Rocc, st['Rs']) if Rocc else st['Rs'], dev.get('dsc', SC), BL, Rocc > 0)
    s0 = stf(0, T)
    for _ in range(260): stepst(s0)
    snaps = []
    for f in range(int(T * FPS) + 3):
        st = stf(f / FPS, T); stepst(st)
        snaps.append([dict(c) for c in sim.c])
    SIMS[key] = (sim, snaps); return SIMS[key]

def diag_shot(key, stf, cam, seed, dye=None):
    def fn(lt, T, gt, f):
        sim, snaps = diag_sim(key, stf, T, seed)
        sim.c = snaps[min(len(snaps) - 1, int(lt * FPS))]
        st = stf(lt, T)
        cv = diag_frame(sim, lt, st, dye)
        cx, cy, z, r = cam(lt, T, st)
        return camera(cv, cx, cy, z, r)
    return fn

def cam_static(cx, cy, z0, z1, r0=0, r1=0):
    return lambda lt, T, st: (cx, cy, lerp(z0, z1, eio(lt / T)), lerp(r0, r1, lt / T))
def cam_follow(lt, T, st):
    s = st['dev'].get('dsc', SC); x, y = to_xy(lerp(s, SC, 0.55), 0)
    return x, y, lerp(1.08, 1.16, eio(lt / T)), 0
def cam_wire(lt, T, st):
    s = st['dev'].get('wire_tip', 300); x, y = to_xy(clamp(s, 380, 860), 0)
    return x, y, 1.18, -0.5
def cam_deflate(lt, T, st):
    return LES[0] - 60 * eio(lt / T), LES[1] + 30 * eio(lt / T), lerp(1.42, 1.08, eio((lt - 0.6) / (T - 0.6))), 0.4

# dye particles for the diag dye shot
random.seed(5240)  # [legacy port] the original was unseeded (OS entropy): fixed so every shard agrees
DYEP = [dict(p=random.uniform(0, 1300), f=random.uniform(0.08, 0.92), k=i % 6, sp=random.uniform(0.85, 1.15), z=random.uniform(0.7, 1.3)) for i in range(240)]
def dye_draw(lay, lt):
    front = 60 + lt * 430
    for p in DYEP:
        s = 60 + (lt * 300 * p['sp'] + p['p']) % 1300
        if s > front or s > 1200: continue
        t, b = edges(np.array([s]), 0, SC); t, b = float(t[0]), float(b[0]); w = b - t
        n = lerp(t + 8, b - 8, p['f']) if w > 30 else (t + b) / 2
        x, y = to_xy(s, n)
        sz = int(clamp(w, 14, 170) * F * 0.45 * p['z'])
        blob = DYE[p['k']].resize((max(4, sz), max(4, sz)), Image.BILINEAR)
        fade = clamp((front - s) / 150) * clamp((s - 60) / 90) * 0.55
        blob.putalpha(blob.split()[3].point(lambda v: int(v * fade)))
        paste_c(lay, blob, x, y)

# ---------- tunnel growth (A3 -> A4) ----------
TUN = {}
def tunnel_sim(key, T, speed, seed, n=46):
    if key in TUN: return TUN[key]
    random.seed(seed); tn = Tunnel(n, seed)
    for _ in range(200): tn.step(speed(0))
    snaps = []
    for f in range(int(T * FPS) + 3):
        tn.step(speed(f / FPS)); snaps.append([dict(c) for c in tn.c])
    TUN[key] = (tn, snaps); return TUN[key]
def shot_growth(lt, T, gt, f):
    a3 = getp('A3', 'A3_tunnel_healthy.png'); a4 = getp('A4', 'A4_tunnel_plaque.png')
    vp = (684 * F, 362 * F)
    if 'gmask' not in P:
        yy, xx = np.mgrid[0:a3.height, 0:a3.width].astype(np.float32)
        P['gr'] = np.sqrt((xx - vp[0]) ** 2 + (yy - vp[1]) ** 2)
        d = np.abs(np.asarray(a4).astype(np.float32) - np.asarray(a3).astype(np.float32)).mean(2)
        P['gmask'] = np.clip(cv2.GaussianBlur(d, (0, 0), 6) / 25, 0, 1)
    g = eio((lt - 0.6) / (T * 0.75))
    rf = lerp(900 * F, 60 * F, g)          # growth front sweeps from wall inward
    a = np.clip((P['gr'] - rf) / (90 * F), 0, 1)[..., None] * P['gmask'][..., None]
    a = np.maximum(a, (1 - P['gmask'][..., None]) * 0 + a)
    img = (np.asarray(a3).astype(np.float32) * (1 - a) + np.asarray(a4).astype(np.float32) * a).astype(np.uint8)
    cv = Image.fromarray(img).convert('RGBA')
    tn, snaps = tunnel_sim('g', T, lambda t: 0.04, 11)
    tn.c = snaps[min(len(snaps) - 1, int(lt * FPS))]
    tn.draw(cv, vp, 560 * F, lambda z: lerp(0.75, 0.42, g) if 1.2 < z < 4.5 else 0.75, 120)
    return camera(cv, vp[0] + 20 * math.sin(lt * 0.5), vp[1], lerp(1.02, 1.3, eio(lt / T)), 1.2 * math.sin(lt * 0.3))

# ---------- side narrowing (A5) ----------
def yt5(x): x = np.asarray(x, np.float32); return lerp(170, 230, x / 1376) + (345 - lerp(170, 230, x / 1376)) * bumpf(x, 700, 330)
def yb5(x): x = np.asarray(x, np.float32); return lerp(560, 480, x / 1376) - (lerp(560, 480, x / 1376) - 397) * bumpf(x, 700, 330)
def E5(s, R, sc): return yt5(s) - 371, yb5(s) - 371
def X5(s, n): return s * F, (371 + n) * F
def shot_side(lt, T, gt, f):
    if 'side' not in SIMS:
        random.seed(5); sim = CellSim(n=70, seed=5, r=21, E=E5, X=X5, smax=1500, smin=-160, slen=1376)
        for _ in range(300): sim.step(0.8, 0, 0, 0, False)
        sn = []
        for i in range(int(T * FPS) + 3): sim.step(0.8, 0, 0, 0, False); sn.append([dict(c) for c in sim.c])
        SIMS['side'] = (sim, sn)
    sim, sn = SIMS['side']; sim.c = sn[min(len(sn) - 1, int(lt * FPS))]
    cv = getp('A5', 'A5_side_narrow.png').copy().convert('RGBA')
    lay = Image.new('RGBA', cv.size, (0, 0, 0, 0))
    sim.draw(lay, 0, 0, False, False); sim.draw(lay, 0, 0, True, False)
    # clip to lumen band
    if 'm5' not in P:
        yy, xx = np.mgrid[0:cv.height, 0:cv.width].astype(np.float32)
        P['m5'] = (np.clip((yy / F - yt5(xx / F) - 2) / 5, 0, 1) * np.clip((yb5(xx / F) - yy / F - 2) / 5, 0, 1)).astype(np.float32)
    a = np.asarray(lay).astype(np.float32); a[..., 3] *= P['m5']
    cv.alpha_composite(Image.fromarray(a.astype(np.uint8)))
    return camera(cv, lerp(560, 860, eio(lt / T)) * F, 371 * F, 1.22, 0)

# ---------- heart (A6) ----------
def heart_canvas(lt, gt, isch):
    cv = getp('A6', 'A6_heart.png').copy().convert('RGBA')
    if isch > 0:
        if 'isch' not in P:
            yy, xx = np.mgrid[0:cv.height, 0:cv.width].astype(np.float32)
            e = ((xx - 1120 * F) / (430 * F)) ** 2 + ((yy - 600 * F) / (280 * F)) ** 2
            m = np.clip(1 - e, 0, 1) ** 0.6
            nz = cv2.GaussianBlur(np.random.default_rng(3).random(m.shape).astype(np.float32), (0, 0), 25)
            P['isch'] = m * (0.7 + 0.6 * (nz - nz.mean()) / (nz.std() * 4 + 1e-6))
        hb = heartbeat(gt)
        k = isch * (0.75 + 0.15 * hb)
        a = np.asarray(cv).astype(np.float32)
        tint = np.array([80, 28, 92], np.float32)
        mm = (P['isch'] * k)[..., None]
        a[..., :3] = a[..., :3] * (1 - mm) + (a[..., :3] * 0.45 + tint * 0.55) * mm
        cv = Image.fromarray(a.clip(0, 255).astype(np.uint8))
    return cv
def shot_heart1(lt, T, gt, f):
    isch = eio(lt / 1.8)
    cv = heart_canvas(lt, gt, isch)
    z = lerp(1.0, 1.08, eio(lt / T)) * (1 + 0.006 * heartbeat(gt))
    img = camera(cv, 1060 * F, 430 * F, z)
    if lt > T * 0.55:   # "heart attack": red throb vignette
        k = 0.22 * heartbeat(gt) * eio((lt - T * 0.55) / 0.5)
        a = np.asarray(img.convert("RGB")).astype(np.float32); vg = (1 - VIG[..., 0] / VIG.max())[..., None] * 3
        a = a * (1 - k * vg) + np.array([170, 0, 10], np.float32) * k * vg
        img = Image.fromarray(a.clip(0, 255).astype(np.uint8))
    return img
def shot_heart2(lt, T, gt, f):
    cv = heart_canvas(lt, gt, 1.0)
    z = lerp(1.08, 1.15, eio(lt / T)) * (1 + 0.006 * heartbeat(gt)); cx, cy = 1060 * F, 430 * F
    img = camera(cv, cx, cy, z)
    tx, ty = to_out(1050 * F, 370 * F, cx, cy, z, cv.width, cv.height)
    return label(img, 'ANGIOPLASTY', lt, 260, 210, tx, ty, 0.35)

# ---------- wrist (A7) ----------
WR_PATH = [(560, 170), (620, 280), (660, 362), (760, 325), (860, 272), (1000, 220), (1120, 184), (1250, 160), (1400, 130)]
def shot_wrist(lt, T, gt, f, k, lab=True):
    cv = getp('A7', 'A7_wrist.png').copy().convert('RGBA')
    lay = Image.new('RGBA', cv.size, (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    pts = [(x * F, y * F) for x, y in polyline_point(WR_PATH, k)]
    if len(pts) > 1: tube_line(d, pts, 9, (205, 210, 220), (255, 255, 255))
    # inside the translucent arm the catheter is slightly veiled
    a = np.asarray(lay).astype(np.float32)
    yy, xx = np.mgrid[0:cv.height, 0:cv.width]
    inside = (xx > 660 * F).astype(np.float32); a[..., 3] *= (1 - 0.25 * inside)
    cv.alpha_composite(Image.fromarray(a.astype(np.uint8)))
    z = lerp(1.05, 1.12, eio(lt / T)); cx, cy = 820 * F, 330 * F
    img = camera(cv, cx, cy, z)
    if lab and len(pts) > 3:
        px, py = pts[min(len(pts) - 1, 3)]
        tx, ty = to_out(px, py, cx, cy, z, cv.width, cv.height)
        img = label(img, 'CATHETER', lt, 1250, 640, tx, ty, 0.9)
    return img
def shot_wrist_in(lt, T, gt, f): return shot_wrist(lt, T, gt, f, lerp(0.02, 1.0, eio(lt / (T * 0.9))))
def shot_wrist_out(lt, T, gt, f): return shot_wrist(lt, T, gt, f, lerp(1.0, 0.0, eio(lt / (T * 0.95))), lab=False)

# ---------- body map (A8) ----------
BODY = [(204, 512), (330, 505), (460, 485), (600, 450), (700, 400), (764, 335), (840, 300), (910, 320), (960, 370), (984, 412)]
def shot_body(lt, T, gt, f):
    cv = getp('A8', 'A8_body_map.png').copy().convert('RGBA')
    k = eio(lt / (T * 0.95))
    pts = [(x * F, y * F) for x, y in polyline_point(BODY, k)]
    glow = Image.new('RGBA', cv.size, (0, 0, 0, 0)); d = ImageDraw.Draw(glow)
    if len(pts) > 1:
        d.line(pts, fill=(255, 255, 255, 255), width=7, joint='curve')
        hx, hy = pts[-1]; d.ellipse([hx - 16, hy - 16, hx + 16, hy + 16], fill=(255, 255, 255, 255))
    g2 = glow.filter(ImageFilter.GaussianBlur(10))
    cv.alpha_composite(g2); cv.alpha_composite(g2); cv.alpha_composite(glow)
    hx, hy = pts[-1]
    cx, cy = lerp(560 * F, 900 * F, k), lerp(430 * F, 380 * F, k)
    return camera(cv, cx, cy, lerp(1.05, 1.35, eio(lt / T)))

# ---------- POV to lesion (A9 + A10) ----------
A10 = despill(load('A10_cath_tip.png'))
def shot_pov(lt, T, gt, f):
    front_init()
    cv = Image.fromarray(FR['img']).convert('RGBA')
    img = camera(cv, FR['cx'], FR['cy'], lerp(1.0, 1.75, eio(lt / T))).convert('RGBA')
    # catheter rides with the camera, tip just below the lesion opening
    s = 1.45; sp = A10.resize((int(A10.width * s), int(A10.height * s)), Image.LANCZOS)
    img.alpha_composite(sp, (int(W / 2 - 704 * s), int(H / 2 + 60 - 344 * s + 30 * (1 - eio(lt / T)))))
    return img.convert('RGB')

# ---------- dye nozzle (A12) ----------
def shot_nozzle(lt, T, gt, f):
    cv = getp('A12', 'A12_nozzle.png').copy().convert('RGBA')
    nx, ny = 880 * F, 312 * F; dx, dy = 0.86, -0.51
    lay = Image.new('RGBA', cv.size, (0, 0, 0, 0))
    for i in range(60):
        t0 = 0.35 + i * 0.07
        a = lt - t0
        if a < 0 or a > 2.6: continue
        dist = 320 * F * (1 - math.exp(-a * 1.5))
        jit = math.sin(i * 7.1) * 40 * F * a
        x = nx + dx * dist - dy * jit; y = ny + dy * dist + dx * jit
        sz = int((70 + 420 * a) * F * 0.6)
        b = DYE[i % 6].resize((max(4, sz), max(4, sz)), Image.BILINEAR)
        al = clamp(1.15 - a / 2.2)
        b.putalpha(b.split()[3].point(lambda v: int(v * al)))
        paste_c(lay, b, x, y)
    cv.alpha_composite(lay)
    return camera(cv, lerp(760, 860, eio(lt / T)) * F, 330 * F, lerp(1.08, 1.2, eio(lt / T)))

# ---------- angiogram (A11) ----------
def shot_angio(lt, T, gt, f):
    if 'ang_d' not in P:
        im = np.asarray(Image.open('A11_angio.png').convert('L').resize((1376, 768)))
        m = im > 150
        nlab, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
        big = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]); m = lab == big
        small = cv2.resize(m.astype(np.uint8), (688, 384), interpolation=cv2.INTER_NEAREST)
        dist = np.full(small.shape, 1e9); from collections import deque
        ys, xs = np.nonzero(small); i0 = np.argmin(ys * 3 + np.abs(xs - 150))
        q = deque([(ys[i0], xs[i0])]); dist[ys[i0], xs[i0]] = 0
        while q:
            y, x = q.popleft()
            for yy in (-1, 0, 1):
                for xx in (-1, 0, 1):
                    ny_, nx_ = y + yy, x + xx
                    if 0 <= ny_ < 384 and 0 <= nx_ < 688 and small[ny_, nx_] and dist[ny_, nx_] > dist[y, x] + 1:
                        dist[ny_, nx_] = dist[y, x] + 1; q.append((ny_, nx_))
        dist[dist > 1e8] = np.nan
        P['ang_max'] = np.nanmax(dist)
        dd = cv2.resize(np.nan_to_num(dist, nan=1e6).astype(np.float32), (int(1376 * F), int(768 * F)), interpolation=cv2.INTER_LINEAR)
        P['ang_d'] = dd
        full = getp('A11', 'A11_angio.png')
        a = np.asarray(full)
        mm = cv2.dilate((cv2.resize(m.astype(np.uint8), (full.width, full.height)) * 255), np.ones((7, 7), np.uint8))
        P['ang_bg'] = cv2.inpaint(a, mm, 5, cv2.INPAINT_TELEA)
        P['ang_fg'] = a
    front = P['ang_max'] * eout(lt / (T * 0.85)) * 1.05
    k = np.clip((front - P['ang_d']) / 12, 0, 1)[..., None]
    img = (P['ang_bg'] * (1 - k) + P['ang_fg'] * k).astype(np.uint8)
    cv = Image.fromarray(img)
    return camera(cv, 720 * F, 400 * F, lerp(1.0, 1.08, eio(lt / T)))

# ---------- macro crimped device (v3 macro bg + crimp sprite) ----------
MAC = None
def shot_macro(lt, T, gt, f):
    global MAC
    if MAC is None:
        MAC = crimp.crop(crimp.getbbox())
    bg = plate(V3 + 'plate_macro_bg.png').convert('RGBA')
    dw = int(W * 1.9); dh = int(MAC.height * dw / MAC.width)
    dev = MAC.resize((dw, dh), Image.LANCZOS).rotate(-6 + lt * 0.5, resample=Image.BICUBIC, expand=True)
    rack = max(0.0, 6 * (1 - eio(lt / 0.8)))
    if rack > 0.3: dev = dev.filter(ImageFilter.GaussianBlur(rack))
    sh = Image.new('RGBA', dev.size, (40, 0, 0, 0)); sh.putalpha(dev.split()[3].point(lambda v: int(v * 0.45)))
    sh = sh.filter(ImageFilter.GaussianBlur(20))
    img = camera(bg, 680 * F + lt * 40, 410 * F, 1.12).convert('RGBA')
    x = int(-dw * 0.36 + lt * 60); y = int(H * 0.55 - dev.height / 2)
    img.alpha_composite(sh, (x + 16, y + 30)); img.alpha_composite(dev, (x, y))
    for i in range(3):
        cx = ((lt * 480 + i * 820) % 2700) - 350; cy = 170 + i * 360
        paste_c(img, cell_sprite(420, i * 7, lt + i, 0.9, 20), cx, cy)
    return img.convert('RGB')

# ---------- product (A13) ----------
def shot_product(lt, T, gt, f):
    cv = getp('A13', 'A13_product.png').copy().convert('RGBA')
    z = lerp(1.04, 1.14, eio(lt / T)); cx, cy = lerp(940, 1000, eio(lt / T)) * F, 400 * F
    img = camera(cv, cx, cy, z, lerp(-1.0, 1.0, lt / T))
    tx, ty = to_out(1000 * F, 300 * F, cx, cy, z, cv.width, cv.height)
    return label(img, 'STENT', lt, 520, 170, tx, ty, 0.3)

# ---------- front-on inflation (A9 + A20) ----------
def front_frame(ri, balloon_r, ring_r, lt, cells=None, balloon_alpha=1.0):
    front_init()
    cv = Image.fromarray(front_plate(ri)).convert('RGBA')
    if ri > 200 * F:   # opened lumen: show the healthy tunnel continuing inside
        if 'tin' not in P:
            a3 = getp('A3', 'A3_tunnel_healthy.png'); P['tin'] = a3.crop((int(684 * F - 380 * F), int(362 * F - 380 * F), int(684 * F + 380 * F), int(362 * F + 380 * F))).convert('RGBA')
        paste_scaled(cv, circ(P['tin'], P['tin'].width / 2, P['tin'].height / 2, P['tin'].width / 2 - 4), FR['cx'], FR['cy'], ri - 4, P['tin'].width / 2 - 4)
    if cells: cells(cv)
    if ring_r > 0: paste_scaled(cv, A21, FR['cx'], FR['cy'], ring_r, 345)
    if balloon_r > 2: paste_scaled(cv, A20c, FR['cx'], FR['cy'], balloon_r, 380, balloon_alpha)
    return cv
def shot_front_inflate(lt, T, gt, f):
    k = eio(lt / T); br = lerp(118, 250, k) * F
    cv = front_frame(br + 6 * F, br, 0, lt)
    return camera(cv, FR['cx'], FR['cy'], lerp(1.02, 1.08, k))
def shot_front_deflate(lt, T, gt, f):
    k = eio(lt / (T * 0.8)); br = lerp(300, 40, k) * F
    tn, sn = tunnel_sim('fd', T, lambda t: 0.05, 21, 30); tn.c = sn[min(len(sn) - 1, int(lt * FPS))]
    def cells(cv):
        if k > 0.5: tn.draw(cv, (FR['cx'], FR['cy']), 300 * F, lambda z: 0.85 * clamp((k - 0.5) * 3), 110)
    cv = front_frame(305 * F, br, 300 * F, lt, cells, 1 - 0.6 * k)
    return camera(cv, FR['cx'], FR['cy'], 1.04)
def shot_front_open(lt, T, gt, f):
    tn, sn = tunnel_sim('fo', T, lambda t: 0.06, 23, 36); tn.c = sn[min(len(sn) - 1, int(lt * FPS))]
    cv = front_frame(305 * F, 0, 300 * F, lt, lambda c: tn.draw(c, (FR['cx'], FR['cy']), 300 * F, lambda z: 0.85, 110))
    img = camera(cv, FR['cx'], FR['cy'], lerp(1.3, 1.0, eio(lt / T)))
    # count-up text
    out = img.convert('RGBA'); d = ImageDraw.Draw(out)
    if lt > 0.5:
        n = int(clamp((lt - 0.5) / 0.8) * 30)
        txt = f'{n}' if lt < 2.3 else '30–60'
        glow = Image.new('RGBA', out.size, (0, 0, 0, 0)); g = ImageDraw.Draw(glow)
        g.text((120, 760), txt, font=FONTB, fill=(255, 225, 40, 255))
        if lt > 2.3: g.text((124, 900), 'MINUTES', font=FONT, fill=(255, 255, 255, 255))
        glow = glow.filter(ImageFilter.GaussianBlur(10)); out.alpha_composite(glow)
        d.text((120, 760), txt, font=FONTB, fill=(255, 238, 60, 255))
        if lt > 2.3: d.text((124, 900), 'MINUTES', font=FONT, fill=(255, 255, 255, 255))
    return out.convert('RGB')

# ---------- extreme macro struts (A14) ----------
def shot_struts(lt, T, gt, f):
    a = np.asarray(getp('A14', 'A14_struts_macro.png'))
    h, w = a.shape[:2]
    if 'm14' not in P:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); P['m14'] = (xx, yy, bumpf(yy / F, 470, 170).astype(np.float32))
    xx, yy, bb = P['m14']; k = eio(lt / (T * 0.8))
    img = cv2.remap(a, xx, yy + 16 * F * k * bb, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return camera(Image.fromarray(img), lerp(650, 720, k) * F, 420 * F, lerp(1.06, 1.18, eio(lt / T)))

# ---------- drug-eluting struts (A15) ----------
def shot_drug(lt, T, gt, f):
    cv = getp('A15', 'A15_struts_wall.png').copy().convert('RGBA')
    if 'drug' not in P:
        a = np.asarray(cv.convert('RGB')).astype(np.float32); mx = a.max(2); mn = a.min(2)
        m = (mx > 200) & ((mx - mn) < 28)
        ys, xs = np.nonzero(m); rng = np.random.default_rng(4); idx = rng.choice(len(xs), 260)
        P['drug'] = [(xs[i], ys[i], rng.uniform(0, 3), rng.uniform(0, 6.28), rng.uniform(0.6, 1.4)) for i in idx]
    lay = Image.new('RGBA', cv.size, (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    for (x, y, t0, ang, sp) in P['drug']:
        a = (lt - t0 * 0.5) % 2.2
        if lt < t0 * 0.5: continue
        dist = 70 * F * a * sp
        px, py = x + math.cos(ang) * dist, y + math.sin(ang) * dist * 0.6 + 25 * a * F
        al = int(255 * clamp(1 - a / 2.2)); r = 5 + 3 * a
        d.ellipse([px - r, py - r, px + r, py + r], fill=(150, 210, 255, al))
    g = lay.filter(ImageFilter.GaussianBlur(4)); cv.alpha_composite(g); cv.alpha_composite(lay)
    return camera(cv, lerp(640, 760, eio(lt / T)) * F, 384 * F, 1.12)

# ---------- tunnel inside stent (v3 plate) ----------
def shot_tstent(key, speed, z0, z1):
    def fn(lt, T, gt, f):
        pl = getp('TS', V3 + 'plate_tunnel_stent.png')
        tn, sn = tunnel_sim(key, T, lambda t: speed, 31 if key == 'ts1' else 37, 50); tn.c = sn[min(len(sn) - 1, int(lt * FPS))]
        cv = pl.copy().convert('RGBA'); vp = (690 * F, 372 * F)
        tn.draw(cv, vp, 520 * F, lambda z: 0.72, 120)
        return camera(cv, vp[0] + 15 * math.sin(lt * 0.7), vp[1], lerp(z0, z1, eio(lt / T)), 1.5 * math.sin(lt * 0.4))
    return fn

# ---------- gauze (A16 + A17) ----------
A17 = despill(load('A17_gauze.png')); A17 = A17.crop(A17.getbbox())
def shot_gauze(lt, T, gt, f):
    cv = getp('A16', 'A16_puncture.png').copy().convert('RGBA')
    px, py = 686 * F, 382 * F
    k = eout((lt - 0.2) / 0.8)
    press = eio((lt - 1.0) / 0.5) * (1 - 0.3 * eio((lt - 1.8) / 0.6))
    gw = int(560 * F * (1.25 - 0.25 * k) * (1 + 0.03 * press)); gh = int(gw * A17.height / A17.width * (1 - 0.07 * press))
    g = A17.resize((gw, gh), Image.LANCZOS)
    if k > 0:
        sh = Image.new('RGBA', g.size, (30, 20, 20, 0)); sh.putalpha(g.split()[3].point(lambda v: int(v * 0.4 * k)))
        sh = sh.filter(ImageFilter.GaussianBlur(25 * (1.5 - k)))
        y = lerp(-500 * F, py - gh / 2, k)
        cv.alpha_composite(sh, (int(px - gw / 2 + 30), int(py - gh / 2 + 40)))
        cv.alpha_composite(g, (int(px - gw / 2), int(y)))
    return camera(cv, px, py, lerp(1.05, 1.12, eio(lt / T)))

# ---------- blood thinners (A18) ----------
def molecule(sz):
    im = Image.new('RGBA', (sz, sz), (0, 0, 0, 0)); d = ImageDraw.Draw(im); c = sz / 2; r = sz * 0.16
    for (ox, oy) in ((0, 0), (0.28, -0.12), (-0.2, -0.22), (0.05, 0.3)):
        x, y = c + ox * sz, c + oy * sz
        d.line([(c, c), (x, y)], fill=(210, 230, 255, 220), width=max(1, sz // 18))
    for (ox, oy, rr) in ((0, 0, 1.0), (0.28, -0.12, 0.8), (-0.2, -0.22, 0.8), (0.05, 0.3, 0.7)):
        x, y = c + ox * sz, c + oy * sz; q = r * rr
        d.ellipse([x - q, y - q, x + q, y + q], fill=(120, 185, 255, 255))
        d.ellipse([x - q * 0.5 - q * 0.2, y - q * 0.6, x - q * 0.1, y - q * 0.1], fill=(235, 245, 255, 220))
    return im
MOL = [molecule(s) for s in (44, 60, 80)]
MOLP = [(random.Random(i).uniform(0, 1376), random.Random(i + 99).uniform(80, 700), i % 3, random.Random(i + 7).uniform(-1, 1)) for i in range(26)]
def shot_thinner(lt, T, gt, f):
    cv = getp('A18', 'A18_platelets.png').copy().convert('RGBA')
    for (x, y, k, v) in MOLP:
        xx = (x + lt * 40 * (1 + v)) % 1376 * F; yy = (y + 18 * math.sin(lt + x)) * F
        m = MOL[k].rotate(lt * 30 * v, resample=Image.BICUBIC, expand=True); paste_c(cv, m, xx, yy)
    for i in range(2):
        paste_c(cv, cell_sprite(520, i * 9, lt * 0.8 + i, 0.85, 24), ((lt * 300 + i * 1400) % 2600) - 250, 250 + i * 650)
    tgt = (760 * F, 300 * F)
    z = lerp(1.04, 1.12, eio(lt / T)); cx, cy = 700 * F, 380 * F
    img = camera(cv, cx, cy, z)
    tx, ty = to_out(*tgt, cx, cy, z, cv.width, cv.height)
    dk = 0.4 * eio((lt - 0.4) / 0.6)
    a = np.asarray(img).astype(np.float32)
    rr = np.sqrt((Xg - tx) ** 2 + (Yg - ty) ** 2); spot = np.clip((rr - 110) / 120, 0, 1)[..., None]
    a = a * (1 - dk * spot)
    img = Image.fromarray(a.clip(0, 255).astype(np.uint8))
    # a molecule exactly at the label target
    out = img.convert('RGBA'); paste_c(out, MOL[2].resize((96, 96)), tx, ty)
    return label(out.convert('RGB'), 'BLOOD-THINNING MEDICINE', lt, 160, 170, tx, ty, 0.6)

# ---------- final heart (A6b) ----------
def shot_end(lt, T, gt, f):
    cv = getp('A6b', 'A6b_heart_stented.png')
    z = lerp(1.2, 1.0, eio(lt / T)) * (1 + 0.007 * heartbeat(gt))
    return camera(cv, lerp(1000, 700, eio(lt / T)) * F, lerp(300, 384, eio(lt / T)) * F, z)

# ---------- shot table: one per VO line ----------
SHOTS = [
    diag_shot('hook', st_hook, cam_static(LES[0], LES[1], 1.05, 1.24, -1.0, 0.5), 1),
    shot_growth,
    shot_side,
    shot_heart1,
    shot_heart2,
    shot_wrist_in,
    shot_body,
    shot_pov,
    shot_nozzle,
    shot_angio,
    diag_shot('dye', st_dye, cam_static(LES[0] - 60, LES[1] + 40, 1.04, 1.1), 2, dye_draw),
    diag_shot('wire', st_wire, cam_wire, 3),
    shot_macro,
    shot_product,
    diag_shot('arrive', st_arrive, cam_follow, 4),
    shot_front_inflate,
    diag_shot('expand', st_expand, cam_static(LES[0], LES[1], 1.45, 1.52, 0.6, -0.4), 5),
    shot_struts,
    diag_shot('deflate', st_deflate, cam_deflate, 6),
    shot_front_deflate,
    shot_drug,
    shot_tstent('ts1', 0.035, 1.0, 1.12),
    shot_wrist_out,
    shot_gauze,
    shot_front_open,
    shot_tstent('ts2', 0.11, 1.0, 1.32),
    diag_shot('final', st_final, cam_static(LES[0] + 40, LES[1] - 20, 1.06, 1.22, -0.5, 0.5), 7),
    shot_thinner,
    shot_end,
]
assert len(SHOTS) == len(DURS) == 29

def shot_at(t):
    for i in range(len(CUTS) - 1):
        if CUTS[i] <= t < CUTS[i + 1]: return i
    return len(CUTS) - 2

def render(f):
    t = f / FPS; i = shot_at(t); lt = t - CUTS[i]; T = CUTS[i + 1] - CUTS[i]
    img = SHOTS[i](lt, T, t, f).convert('RGB')
    a = grade(img, f, 1.0 if i == 9 else 1.1)
    fa = clamp(t / 0.35) * clamp((DUR - t) / 1.2)
    return np.clip(a * fa, 0, 255).astype(np.uint8).tobytes()

if __name__ == '__main__':
    if sys.argv[1] == 'info':
        print('DUR', DUR); print([round(c, 2) for c in CUTS]); sys.exit()
    if sys.argv[1] == 'stills':
        ids = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else range(29)
        for i in ids:
            for fr in (0.15, 0.5, 0.92):
                t = CUTS[i] + (CUTS[i + 1] - CUTS[i]) * fr
                Image.frombytes('RGB', (W, H), render(int(t * FPS))).resize((640, 360)).save(f'st/s{i:02d}_{int(fr*100)}.jpg', quality=85)
            print('shot', i, flush=True)
        sys.exit()
    if sys.argv[1] == 'nf':
        print(NF); sys.exit()
    # [legacy port] --frames a:b : render only that frame range (one shard) to a lossless yuv420p segment
    rng = range(NF)
    if '--frames' in sys.argv:
        a, b = sys.argv[sys.argv.index('--frames') + 1].split(':'); rng = range(int(a), min(int(b), NF))
    out = sys.argv[2] if len(sys.argv) > 2 else '/tmp/v5_video.mp4'
    venc = (['-c:v', 'libx264', '-preset', 'ultrafast', '-qp', '0', '-pix_fmt', 'yuv420p'] if '--frames' in sys.argv else
            ['-c:v', 'libx264', '-preset', 'medium', '-crf', '20', '-pix_fmt', 'yuv420p'])
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-']
                          + venc + [out], stdin=subprocess.PIPE)
    import time; t0 = time.time()
    with Pool(int(os.environ.get('V5_PROCS', os.cpu_count() or 2))) as p:
        for i, fr in enumerate(p.imap(render, rng, chunksize=8)):
            ff.stdin.write(fr)
            if i % 50 == 0: print(i, len(rng), round(time.time() - t0, 1), flush=True)
    ff.stdin.close(); ff.wait()
    print('done', len(rng), 'frames', round(time.time() - t0, 1), 's', round((time.time() - t0) / max(1, len(rng)), 3), 's/frame', flush=True)
