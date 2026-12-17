#!/usr/bin/env python3
"""Orchid Spare Parts - spot #12 "Ribbon" (full reel re-edit, people kept).

A single red ribbon runs through the film: process words ride in on a slanted red band that
slides out from the left edge with a white outline layer behind it (parallax), letters rising
into place one by one; chapter changes are a wide red ribbon sweeping diagonally across the
frame and leaving the next shot behind it; other cuts are a 3D cube turn, a thin ribbon
sweep, or a hard cut with a punch-in on the beat. On the end card the ribbon sweeps the frame
clear and the real logo rises in. 172 BPM liquid drum & bass score.
The whole reel is kept in order and in its original colour; only the source's own flash/whip
frames and its old logo slate are dropped. Each shot is retimed slightly to whole beats.
usage: render.py SOURCE.mp4 WORKDIR OUT_SILENT.mp4 LOGO_DIR [preview t,..]
"""
import math, os, subprocess, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SRC, WORK, OUT, LOGO = sys.argv[1:5]
W, H, FPS = 1080, 1920, 30
SW, SH = 720, 1280
BEAT = 60 / 172
RED = np.array([196, 22, 28], np.float32) / 255
RED_D = np.array([120, 10, 16], np.float32) / 255
WHITE = np.array([0.97, 0.97, 0.96], np.float32)
F_TXT = "/usr/share/fonts/opentype/inter/InterDisplay-Black.otf"

# every shot of the reel, in order (source scene boundaries; flash / whip frames left out)
BOUNDS = [(0.00, 4.833), (4.833, 7.833), (8.067, 11.10), (11.10, 11.90), (11.90, 13.167), (13.167, 14.567),
          (14.567, 15.90), (15.90, 17.167), (17.167, 18.467), (18.467, 19.80), (19.80, 21.167), (21.167, 22.50),
          (22.533, 23.933), (23.933, 25.10), (25.50, 26.433), (26.433, 27.70), (27.70, 28.967), (28.967, 29.60),
          (29.60, 30.367), (30.367, 31.70), (31.70, 32.967), (32.967, 34.367), (34.367, 35.633), (35.633, 37.00),
          (37.00, 38.267), (38.267, 39.60), (39.60, 41.00), (41.033, 42.267), (42.267, 43.533), (43.533, 44.90),
          (44.933, 46.20), (46.20, 47.40), (47.533, 48.833), (48.833, 50.10)]
WORDS_AT = {0: "CAD DESIGN", 3: "CNC MILLING", 17: "GROOVING", 25: "DETAILING", 30: "FINISHED"}
TRANS_CYCLE = ["kick", "cube", "kick", "thin"]
EXTRA = {}

SHOTS, t = [], 0.0
for i, (a, b) in enumerate(BOUNDS):
    a2, b2 = a + (0.04 if a > 0 else 0), b - 0.04
    beats = max(2, 2 * round((b2 - a2) / BEAT / 2)) + EXTRA.get(i, 0)  # even beat counts keep the dnb phrasing
    word = WORDS_AT.get(i)
    tr = "open" if i == 0 else ("ribbon" if word else TRANS_CYCLE[i % 4])
    sgn = 1 if i % 2 == 0 else -1
    mode = i % 3
    if mode == 0:
        cam = dict(s=(1.05, 1.13), cx=(-10 * sgn, 6 * sgn), cy=(0, 0), r=(-0.5 * sgn, 0.4 * sgn), k=(0.02 * sgn, -0.01 * sgn))
    elif mode == 1:
        cam = dict(s=(1.12, 1.06), cx=(0, 0), cy=(-10, 10), r=(0.4 * sgn, -0.3 * sgn), kx=(0.02 * sgn, -0.015 * sgn))
    else:
        cam = dict(s=(1.08, 1.12), cx=(14 * sgn, -14 * sgn), cy=(0, 0), r=(0.2 * sgn, -0.4 * sgn), k=(-0.025 * sgn, 0.02 * sgn))
    SHOTS.append(dict(t=(t, t + beats * BEAT), src=(a2, b2), tr=tr, word=word, cam=cam, beats=beats))
    t += beats * BEAT
END_T = t
END_BEATS = 16
DUR = END_T + END_BEATS * BEAT
NF = int(round(DUR * FPS))
HITS = [s["t"][0] for s in SHOTS if s["word"]][1:] + [END_T]


def clamp(x, a=0.0, b=1.0): return min(max(x, a), b)
def ease(x): x = clamp(x); return x * x * (3 - 2 * x)
def ease_out(x, p=3): return 1 - (1 - clamp(x)) ** p
def ease_in(x, p=3): return clamp(x) ** p
def ease_io(x): x = clamp(x); return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2
def lerp(a, b, x): return a + (b - a) * x
def to_pil(a): return Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))
def to_np(im): return np.asarray(im).astype(np.float32) / 255


def decode(a, b, name):
    path = os.path.join(WORK, name + ".npy")
    if not os.path.exists(path):
        start = max(a - 0.05, 0)
        cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{b - start + 0.05:.3f}", "-i", SRC,
               "-vf", f"fps={FPS},scale={SW}:{SH}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        raw = subprocess.run(cmd, check=True, stdout=subprocess.PIPE).stdout
        np.save(path, np.frombuffer(raw, np.uint8).reshape(-1, SH, SW, 3))
        open(path + ".start", "w").write(str(start))
    return np.load(path, mmap_mode="r"), float(open(path + ".start").read())


CLIPS = []


def load_all():
    CLIPS.clear()
    for i, s in enumerate(SHOTS):
        CLIPS.append(decode(*s["src"], f"s{i:02d}"))


def sample(i, src_t):
    arr, start = CLIPS[i]
    a, b = SHOTS[i]["src"]
    src_t = min(max(src_t, a), b)
    f = min(max((src_t - start) * FPS, 0), len(arr) - 1.001)
    i0 = int(f); w = f - i0
    if w < 0.1: return np.asarray(arr[i0])
    if w > 0.9: return np.asarray(arr[i0 + 1])
    return (arr[i0] * (1 - w) + arr[i0 + 1] * w).astype(np.uint8)


def quad(s, cx, cy, r, k, kx):
    for _ in range(80):
        hw, hh = SW / 2 / s, SH / 2 / s
        pts = [(-hw * (1 + k), -hh * (1 + kx)), (-hw * (1 - k), hh * (1 + kx)),
               (hw * (1 - k), hh * (1 - kx)), (hw * (1 + k), -hh * (1 - kx))]
        c, si = math.cos(math.radians(r)), math.sin(math.radians(r))
        out = [(SW / 2 + cx + x * c - y * si, SH / 2 + cy + x * si + y * c) for x, y in pts]
        if all(1 <= x <= SW - 1 and 1 <= y <= SH - 1 for x, y in out): return out
        s *= 1.01
    return out


def shake(t):
    dx = dy = 0.0
    for ti in HITS:
        d = t - ti
        if 0 <= d < 0.35:
            a = math.exp(-d * 11); dx += a * 4 * math.sin(d * 80); dy += a * 6 * math.sin(d * 61 + 1)
    return dx, dy


yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
RAD = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 * 0.8 + ((yy - H / 2) / (H / 2)) ** 2)
VIGN = (1 - 0.35 * np.clip(RAD - 0.45, 0, 1) ** 1.5)[..., None].astype(np.float32)
ROWS = np.arange(H, dtype=np.float32)


def frame_for(i, t, extra=1.0):
    sh = SHOTS[i]; t0, t1 = sh["t"]
    u = (t - t0) / (t1 - t0)
    a, b = sh["src"]
    frame = sample(i, a + (b - a) * u)
    e = ease(u) * 0.5 + u * 0.5
    cam = sh["cam"]
    g = {k: lerp(*cam.get(k, (0, 0)), e) for k in ("cx", "cy", "r", "k", "kx")}
    dx, dy = shake(t)
    if sh["tr"] == "kick":  # punch-in on the cut, settles in a quarter second
        extra *= 1 + 0.06 * (1 - ease_out((t - t0) / 0.28, 3))
    q = quad(lerp(*cam["s"], e) * extra, g["cx"] + dx, g["cy"] + dy, g["r"], g["k"], g["kx"])
    im = Image.fromarray(frame).transform((W, H), Image.QUAD, [c for p in q for c in p], Image.BICUBIC)
    return to_np(im)


# ----------------------------------------------------------------- transitions (no flash, no whoosh)
TW = {"ribbon": 0.30, "thin": 0.22, "cube": 0.30, "kick": 0.0, "open": 0.0}
ANG = math.radians(-62)                      # ribbon travels up and to the right
NX, NY = math.cos(ANG), math.sin(ANG)
SAX = (xx - W / 2) * NX + (yy - H / 2) * NY  # distance along the ribbon's travel
REACH = 0.5 * (W * abs(NX) + H * abs(NY))


def footage(t):
    idx = max(i for i, s in enumerate(SHOTS) if s["t"][0] <= t + 1e-6)
    t0, t1 = SHOTS[idx]["t"]
    d = t - t0
    if idx + 1 < len(SHOTS):
        tr = SHOTS[idx + 1]["tr"]; h = TW[tr]
        if h and t > t1 - h:
            return trans(tr, idx, idx + 1, t, (t - (t1 - h)) / (2 * h))
    tr = SHOTS[idx]["tr"]; h = TW[tr]
    if h and d < h and idx > 0:
        return trans(tr, idx - 1, idx, t, (d + h) / (2 * h))
    img = frame_for(idx, t)
    if tr == "open": img = img * ease(d / 0.35)
    return img


def ribbon_wipe(A, B, q, bw):
    """A red band of width bw sweeps along SAX; B is left behind it, A ahead of it."""
    c = lerp(-REACH - bw, REACH + bw, q)
    behind = np.clip((c - bw / 2 - SAX) + 0.5, 0, 1)[..., None]
    band = (np.clip((SAX - (c - bw / 2)) + 0.5, 0, 1) * np.clip(((c + bw / 2) - SAX) + 0.5, 0, 1))[..., None]
    # band shading: darker trailing side, white leading lip, soft shadow on the frames
    across = np.clip((SAX - (c - bw / 2)) / max(bw, 1), 0, 1)[..., None]
    col = RED_D + (RED - RED_D) * (0.4 + 0.6 * across)
    lip = np.exp(-((SAX - (c + bw / 2)) / 2.0) ** 2)[..., None] * 0.9
    shadow = np.exp(-np.maximum(SAX - (c + bw / 2), 0) / 40)[..., None] * (1 - band) * 0.45
    shadow_b = np.exp(-np.maximum((c - bw / 2) - SAX, 0) / 60)[..., None] * (1 - band) * 0.35
    out = A * (1 - behind) * (1 - shadow) + B * behind * (1 - shadow_b)
    out = out * (1 - band) + col * band
    return out * (1 - lip) + WHITE * lip


def persp_coeffs(dst, src):
    """PIL PERSPECTIVE coefficients mapping output points dst -> input points src."""
    A_, b_ = [], []
    for (x, y), (u, v) in zip(dst, src):
        A_.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b_.append(u)
        A_.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b_.append(v)
    return np.linalg.solve(np.array(A_, np.float64), np.array(b_, np.float64)).tolist()


WHITE_L = Image.new("L", (W, H), 255)


def face(img_np, corners3d, f, shade):
    pts = [(W / 2 + x * f / (f + z), H / 2 + y * f / (f + z)) for x, y, z in corners3d]
    co = persp_coeffs(pts, [(0, 0), (W, 0), (W, H), (0, H)])
    im = to_pil(img_np).transform((W, H), Image.PERSPECTIVE, co, Image.BICUBIC)
    m = WHITE_L.transform((W, H), Image.PERSPECTIVE, co, Image.BILINEAR)
    return to_np(im) * shade, to_np(m)[..., None], np.mean([z for _, _, z in corners3d])


def trans(tr, a, b, t, p):
    p = clamp(p)
    if tr in ("ribbon", "thin"):
        q = ease_io(p)
        A = frame_for(a, t, lerp(1.0, 1.05, q)); B = frame_for(b, t, lerp(1.07, 1.0, ease_out(p)))
        return ribbon_wipe(A, B, q, 360 if tr == "ribbon" else 70)
    if tr == "cube":  # the frame turns like a cube face to the left, the next shot is the right face
        q = ease_io(p)
        A, B = frame_for(a, t), frame_for(b, t)
        th = math.radians(90 * q); w = W / 2; hh = H / 2
        f = 2.4 * W
        push = 0.55 * W * math.sin(math.pi * q)   # camera pulls back mid-turn so the cube fits

        def rot(x, z):  # rotate about the cube centre (0, w) by -th
            zr = z - w
            return x * math.cos(-th) - zr * math.sin(-th), x * math.sin(-th) + zr * math.cos(-th) + w + push
        fa = [rot(-w, 0), rot(w, 0)]
        fb = [rot(w, 0), rot(w, 2 * w)]
        out = np.zeros((H, W, 3), np.float32) + 0.03
        faces = []
        if q < 0.999:
            (x0, z0), (x1, z1) = fa
            faces.append(face(A, [(x0, -hh, z0), (x1, -hh, z1), (x1, hh, z1), (x0, hh, z0)], f, 1 - 0.55 * q))
        if q > 0.001:
            (x0, z0), (x1, z1) = fb
            faces.append(face(B, [(x0, -hh, z0), (x1, -hh, z1), (x1, hh, z1), (x0, hh, z0)], f, 0.45 + 0.55 * q))
        for img_, m_, _ in sorted(faces, key=lambda r: -r[2]):
            out = out * (1 - m_) + img_ * m_
        # red edge on the cube's corner
        if 0.02 < q < 0.98:
            x, z = fa[1]; X = W / 2 + x * f / (f + z)
            xi = int(X)
            if 2 <= xi < W - 2: out[:, xi - 2:xi + 2] = RED
        return out
    return frame_for(b, t)


# ----------------------------------------------------------------- words on a slanted red band
_fonts, _words = {}, {}


def font(p, s):
    if (p, s) not in _fonts: _fonts[(p, s)] = ImageFont.truetype(p, s)
    return _fonts[(p, s)]


TX = 90
TY = int(H * 0.74)
PAD = 34
SKEW = 0.32


def word_data(word):
    if word not in _words:
        size = 150
        while True:
            f = font(F_TXT, size); trk = size * 0.01
            total = sum(f.getlength(c) for c in word) + trk * (len(word) - 1)
            if total <= W - TX - 150: break
            size -= 4
        l, tp, r, bt = f.getbbox("H")
        cap = bt - tp
        glyphs, x = [], TX
        for c in word:
            if c != " ":
                m = Image.new("L", (int(f.getlength(c)) + 8, cap + 4), 0)
                ImageDraw.Draw(m).text((2, 2 - tp), c, font=f, fill=255)
                glyphs.append((int(x) - 2, to_np(m)))
            x += f.getlength(c) + trk
        _words[word] = dict(glyphs=glyphs, cap=cap, total=total)
    return _words[word]


def para_mask(x_right, y0, y1, skew):
    """Mask of a band from the left edge to a slanted right end."""
    xr = x_right + (y1 - ROWS[y0:y1]) * skew
    return np.clip(xr[:, None] - xx[:1, :] + 0.5, 0, 1)


def word_overlay(img, t, t0, t1, word):
    d = t - t0
    hold = min(2.2, t1 - t0 - 0.45)
    if d < 0 or d > hold + 0.5: return img
    D = word_data(word); cap = D["cap"]
    y0, y1 = TY - PAD, TY + cap + PAD
    xe = TX + D["total"] + PAD + 10
    grow = ease_out((d - 0.02) / 0.32, 4); shrink = ease_in((d - hold - 0.05) / 0.32, 3)
    xr = lerp(-(y1 - y0) * SKEW - 20, xe, grow * (1 - shrink))
    # back layer: white outline band offset down-right, lags behind (parallax)
    grow2 = ease_out((d - 0.10) / 0.36, 4); shrink2 = ease_in((d - hold) / 0.3, 3)
    xr2 = lerp(-(y1 - y0) * SKEW - 20, xe + 18, grow2 * (1 - shrink2))
    o = 16
    if xr2 > 0:
        m2 = para_mask(xr2, y0 + o, y1 + o, SKEW)
        inner = np.zeros_like(m2)
        m2i = para_mask(xr2 - 4, y0 + o + 4, y1 + o - 4, SKEW)
        inner[4:-4] = m2i
        ring = np.clip(m2 - inner, 0, 1)[..., None]
        reg = img[y0 + o:y1 + o]
        img[y0 + o:y1 + o] = reg * (1 - ring * 0.85) + WHITE * ring * 0.85
    if xr > 0:
        m = para_mask(xr, y0, y1, SKEW)[..., None]
        # shadow under the band
        sh = np.zeros((H, W), np.float32); sh[y0:y1] = m[..., 0]
        shb = to_np(to_pil(sh).resize((W // 4, H // 4)).filter(ImageFilter.GaussianBlur(6)).resize((W, H)))
        shb = np.roll(shb, 14, 0)[..., None]
        img = img * (1 - 0.5 * shb)
        grad = (0.85 + 0.15 * (1 - (ROWS[y0:y1] - y0) / (y1 - y0)))[:, None, None]
        reg = img[y0:y1]
        img[y0:y1] = reg * (1 - m) + RED * grad * m
    # letters rise into the band one by one, and drop out at the end
    for k, (gx, gm) in enumerate(D["glyphs"]):
        rise = ease_out((d - 0.16 - k * 0.035) / 0.3, 4)
        fall = ease_in((d - hold - k * 0.02) / 0.22, 3)
        if rise <= 0 or fall >= 1: continue
        gh, gw = gm.shape
        dy = int((1 - rise) * (cap + 10) + fall * (cap + 10))
        ty = TY - 2 + dy
        top, bot = max(ty, y0 + 6), min(ty + gh, y1 - 6)   # clipped by the band
        if bot <= top or gx + gw > W: continue
        g = gm[top - ty:bot - ty][..., None]
        # only where the band is present
        bm = para_mask(xr, top, bot, SKEW)[:, gx:gx + gw][..., None] if xr > 0 else 0
        g = g * bm
        reg = img[top:bot, gx:gx + gw]
        img[top:bot, gx:gx + gw] = reg * (1 - g) + WHITE * g
    return img


WORDS = []
for i, s in enumerate(SHOTS):
    if s["word"]:
        nxt = [o["t"][0] for o in SHOTS[i + 1:] if o["word"]]
        WORDS.append((s["t"][0] + 0.05, (nxt[0] if nxt else END_T), s["word"]))


# ----------------------------------------------------------------- end card
_logo = {}


def logo():
    if not _logo:
        for n in ("bar", "orchid", "spare"):
            _logo[n] = to_np(Image.open(os.path.join(LOGO, n + ".png")))
    return _logo


def blur(img, r):
    small = to_pil(img).resize((W // 4, H // 4), Image.BILINEAR).filter(ImageFilter.GaussianBlur(r / 4))
    return to_np(small.resize((W, H), Image.BILINEAR))


def end_frame(t):
    u = t - END_T
    last = len(SHOTS) - 1
    a, b = SHOTS[last]["src"]
    fr = sample(last, b)
    q = quad(lerp(1.12, 1.2, clamp(u / 5)), 0, 0, lerp(-0.3, 0.3, clamp(u / 5)), 0.02, 0)
    sharp = to_np(Image.fromarray(fr).transform((W, H), Image.QUAD, [c for pt in q for c in pt], Image.BICUBIC))
    dark = blur(sharp, 40) * 0.18
    # the ribbon sweeps the last shot away and leaves the dark card behind it
    qr = ease_io(u / 0.75)
    img = ribbon_wipe(sharp, dark, qr, 420) if qr < 1 else dark
    L = logo()
    lh, lw = L["bar"].shape
    sc = lerp(1.0, 1.03, ease(u / 6)) * 1.08
    tw_, th_ = min(int(lw * sc), W - 40), int(lh * sc)
    ox, oy = (W - tw_) // 2, int(H * 0.47) - th_ // 2

    def up(a_):
        return to_np(to_pil(a_).resize((tw_, th_), Image.LANCZOS))
    mt = np.clip(up(L["orchid"]) + up(L["spare"]), 0, 1)
    mb = up(L["bar"])
    # letters rise from a baseline, left to right, in vertical slices
    cols = np.arange(tw_, dtype=np.float32)
    lag = cols / tw_ * 0.55
    rise = np.clip((u - 0.75 - lag) / 0.35, 0, 1)
    rise = 1 - (1 - rise) ** 4
    dy = ((1 - rise) * th_ * 0.6).astype(int)
    shifted = np.zeros_like(mt)
    rows_ = np.arange(th_)
    for c0 in range(0, tw_, 6):
        d_ = dy[c0]
        if d_ >= th_: continue
        shifted[d_:, c0:c0 + 6] = mt[:th_ - d_, c0:c0 + 6]
    vis = (rise > 0).astype(np.float32)[None, :]
    a1 = (shifted * vis)[..., None]
    # bar slides out from the left behind a slanted edge, like the ribbon
    pb = ease_out((u - 1.6) / 0.45, 4)
    bx = lerp(-60, tw_ + 60, pb)
    edge = np.clip(bx - (cols[None, :] + (th_ - rows_[:, None]) * 0.3) + 0.5, 0, 1)
    a2 = (mb * edge)[..., None]
    gx = cols[None, :, None] + rows_[:, None, None] * 0.6
    gl = np.exp(-((gx - lerp(-200, tw_ + 200, ease((u - 2.5) / 0.9))) / 45) ** 2) * 0.35
    reg = img[oy:oy + th_, ox:ox + tw_]
    sh = to_np(to_pil(np.clip(a1[..., 0] + a2[..., 0], 0, 1)).filter(ImageFilter.GaussianBlur(6)))[..., None]
    reg = reg * (1 - 0.5 * np.roll(sh, 6, 0))
    reg = reg * (1 - a1) + a1 * (WHITE + gl)
    reg = reg * (1 - a2) + a2 * (RED + gl * 0.5)
    img[oy:oy + th_, ox:ox + tw_] = reg
    # a thin red underline ribbon slides in under the logo
    pl = ease_out((u - 2.0) / 0.5, 4)
    if pl > 0:
        ly = oy + th_ + 50; lx1 = int(W / 2 + pl * 160); lx0 = int(W / 2 - pl * 160)
        img[ly:ly + 6, lx0:lx1] = RED
    return img * (1 - ease((u - (END_BEATS * BEAT - 0.6)) / 0.6))


# ----------------------------------------------------------------- assembly
def render_frame(n):
    t = n / FPS
    if t < END_T:
        img = footage(t)
        for t0, t1, w in WORDS:
            img = word_overlay(img, t, t0, t1, w)
        img = img * VIGN
    else:
        img = end_frame(t) * (0.6 + 0.4 * VIGN)
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def worker(job):
    a, b, path = job
    load_all()
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                          "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "14",
                          "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
    for n in range(a, b):
        p.stdin.write(render_frame(n).tobytes())
    p.stdin.close(); p.wait()
    return path


if __name__ == "__main__":
    os.makedirs(WORK, exist_ok=True)
    load_all()
    print(f"duration {DUR:.2f}s end {END_T:.2f}s ({END_T / BEAT:.1f} beats) beats {[s['beats'] for s in SHOTS]}")
    print("cut beats", [round(s['t'][0] / BEAT) for s in SHOTS], "chapters", [round(s['t'][0] / BEAT) for s in SHOTS if s['word']])
    print("speeds", [round((s['src'][1] - s['src'][0]) / (s['t'][1] - s['t'][0]), 2) for s in SHOTS])
    if len(sys.argv) > 6 and sys.argv[5] == "preview":
        for tt in [float(x) for x in sys.argv[6].split(",")]:
            Image.fromarray(render_frame(int(round(tt * FPS)))).save(os.path.join(WORK, f"prev_{tt:05.2f}.jpg"), quality=88)
        sys.exit(0)
    bounds = np.linspace(0, NF, 5).astype(int)
    jobs = [(bounds[i], bounds[i + 1], os.path.join(WORK, f"chunk{i}.mp4")) for i in range(4)]
    with Pool(4) as pool:
        parts = pool.map(worker, jobs)
    lst = os.path.join(WORK, "chunks.txt")
    open(lst, "w").write("".join(f"file '{p}'\n" for p in parts))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", OUT], check=True)
    print("done", OUT)
