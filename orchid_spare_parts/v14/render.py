#!/usr/bin/env python3
"""Orchid Spare Parts - spot #13 "Aperture" (full reel re-edit, people kept).

The film is shot "through a lens": process changes close a six-blade camera iris (machined
steel blades, red rim) on one shot and open it on the next; other cuts are a 3D card swing,
a round lens reveal, or a hard cut with a punch-in on the beat. Process words are stamped in
letter by letter (each letter drops from large to its place and lands on the beat), framed
by red brackets that close in. The end card is revealed by the iris and the real logo is
stamped in. 75 BPM cinematic boom-bap score.
The whole reel is kept in order and in its original colour; only the source's whip-pan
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
BEAT = 60 / 75
RED = np.array([196, 22, 28], np.float32) / 255
WHITE = np.array([0.97, 0.97, 0.96], np.float32)
STEEL = np.array([0.34, 0.35, 0.37], np.float32)
F_TXT = "/usr/share/fonts/opentype/inter/InterDisplay-Black.otf"

# every shot of the reel, in order (source scene boundaries; whip-pan frames and old slate left out)
BOUNDS = [(0.00, 2.667), (2.667, 4.233), (4.233, 5.067), (5.067, 6.667), (6.667, 8.333), (8.333, 9.933),
          (9.967, 11.533), (11.533, 13.20), (13.20, 14.80), (14.80, 16.40), (16.40, 17.95), (18.60, 21.30),
          (21.30, 22.867), (22.867, 24.50), (24.533, 26.10), (26.10, 27.633), (27.633, 29.50)]
WORDS_AT = {0: "CLAMPING", 3: "TOOLING", 7: "MILLING", 12: "DETAILING", 16: "FINISHED"}
TRANS_CYCLE = ["kick", "swing", "kick", "lens"]
EXTRA = {11: 1}

SHOTS, t = [], 0.0
for i, (a, b) in enumerate(BOUNDS):
    a2, b2 = a + (0.04 if a > 0 else 0), b - 0.04
    beats = max(1, round((b2 - a2) / BEAT)) + EXTRA.get(i, 0)
    word = WORDS_AT.get(i)
    tr = "open" if i == 0 else ("iris" if word else TRANS_CYCLE[i % 4])
    sgn = 1 if i % 2 == 0 else -1
    mode = i % 3
    if mode == 0:
        cam = dict(s=(1.04, 1.12), cx=(0, 0), cy=(6, -6), r=(-0.5 * sgn, 0.4 * sgn), k=(0.02 * sgn, -0.01 * sgn))
    elif mode == 1:
        cam = dict(s=(1.10, 1.10), cx=(-16 * sgn, 16 * sgn), cy=(0, 0), r=(0.3 * sgn, -0.3 * sgn), k=(0.03 * sgn, -0.02 * sgn))
    else:
        cam = dict(s=(1.13, 1.05), cx=(0, 0), cy=(-10, 10), r=(0.4 * sgn, -0.3 * sgn), kx=(0.02 * sgn, -0.015 * sgn))
    SHOTS.append(dict(t=(t, t + beats * BEAT), src=(a2, b2), tr=tr, word=word, cam=cam, beats=beats))
    t += beats * BEAT
END_T = t
END_BEATS = 8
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
PX, PY = xx - W / 2, yy - H / 2
PR = np.sqrt(PX ** 2 + PY ** 2)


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


# ----------------------------------------------------------------- iris (six machined blades)
NB = 6
RMAX = math.hypot(W / 2, H / 2) / math.cos(math.pi / NB) + 20


def iris(img, R, rot):
    """Overlay a 6-blade iris whose hexagonal opening has inradius R, rotated by rot (radians)."""
    if R >= RMAX: return img
    ang = rot + np.arange(NB) * 2 * math.pi / NB
    dots = np.stack([PX * math.cos(a) + PY * math.sin(a) for a in ang])     # edge normals
    inside_d = dots.max(0)                                                  # hex "radius" of each pixel
    open_m = np.clip(R - inside_d + 0.5, 0, 1)[..., None]
    # blade of each pixel: offset normals so seams continue the hexagon edges outward (camera iris look)
    off = math.radians(34)
    sd = np.stack([PX * math.cos(a + off) + PY * math.sin(a + off) for a in ang])
    k = sd.argmax(0)
    s_sorted = np.sort(sd, 0)
    seam = np.exp(-((s_sorted[-1] - s_sorted[-2]) / 2.2) ** 2)              # thin dark line between blades
    # per-blade brushed-steel shading: gradient along the blade, slight brightness per blade
    a_k = ang[k] + off
    along = (PX * np.cos(a_k) + PY * np.sin(a_k) - R) / 900
    tone = 0.55 + 0.25 * np.cos(a_k * 1.0 + 0.6) + 0.25 * np.clip(1 - along, 0, 1)
    grain = 1 + 0.04 * np.sin((PX * np.sin(a_k) - PY * np.cos(a_k)) * 0.9)
    blade = STEEL[None, None, :] * (tone * grain)[..., None] * (1 - 0.7 * seam[..., None])
    # red rim along the opening, and a shadow cast onto the picture inside
    rim = np.exp(-((inside_d - R) / 2.0) ** 2)[..., None] * (R > 3)
    shadow = np.exp(-np.maximum(R - inside_d, 0) / 45)[..., None] * 0.5
    out = img * open_m * (1 - shadow) + blade * (1 - open_m)
    return out * (1 - rim) + RED * rim


# ----------------------------------------------------------------- transitions (no flash, no whoosh)
TW = {"iris": 0.34, "swing": 0.28, "lens": 0.26, "kick": 0.0, "open": 0.0}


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
    if tr == "open":   # the film opens through the iris
        q = ease_out(d / 0.9, 3)
        img = iris(img, lerp(0, RMAX, q), lerp(-0.6, 0, q)) * ease(d / 0.2)
    return img


def persp_coeffs(dst, src):
    A_, b_ = [], []
    for (x, y), (u, v) in zip(dst, src):
        A_.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b_.append(u)
        A_.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b_.append(v)
    return np.linalg.solve(np.array(A_, np.float64), np.array(b_, np.float64)).tolist()


WHITE_L = Image.new("L", (W, H), 255)


def trans(tr, a, b, t, p):
    p = clamp(p)
    if tr == "iris":  # blades close on A (turning), then open on B
        if p < 0.5:
            q = ease_in(p / 0.5, 2)
            return iris(frame_for(a, t, lerp(1, 1.06, q)), lerp(RMAX, 0, q), q * 0.5)
        q = ease_out((p - 0.5) / 0.5, 2)
        return iris(frame_for(b, t, lerp(1.08, 1, q)), lerp(0, RMAX, q), 0.5 + q * 0.5)
    if tr == "swing":  # A swings open like a door hinged on the left; B waits behind, pushing in
        q = ease_io(p)
        A = frame_for(a, t); B = frame_for(b, t, lerp(1.10, 1.0, q)) * lerp(0.55, 1, q)
        th = math.radians(100 * q); f = 2.2 * W
        if th >= math.radians(89): return B
        xr = -W / 2 + W * math.cos(th); zr = W * math.sin(th)
        corners = [(-W / 2, -H / 2, 0), (xr, -H / 2, zr), (xr, H / 2, zr), (-W / 2, H / 2, 0)]
        pts = [(W / 2 + x * f / (f + z), H / 2 + y * f / (f + z)) for x, y, z in corners]
        co = persp_coeffs(pts, [(0, 0), (W, 0), (W, H), (0, H)])
        Ai = to_np(to_pil(A).transform((W, H), Image.PERSPECTIVE, co, Image.BICUBIC)) * (1 - 0.5 * q)
        m = to_np(WHITE_L.transform((W, H), Image.PERSPECTIVE, co, Image.BILINEAR))[..., None]
        out = B * (1 - m) + Ai * m
        xe = int(pts[1][0])
        if 2 < xe < W - 3: out[:, xe - 2:xe + 1] = RED
        return out
    if tr == "lens":  # round lens reveal from the centre with a thin white rim, B slightly zoomed
        q = ease_io(p)
        A = frame_for(a, t, lerp(1, 1.04, q)); B = frame_for(b, t, lerp(1.12, 1, q))
        R = lerp(0, math.hypot(W / 2, H / 2) + 10, q)
        m = np.clip(R - PR + 0.5, 0, 1)[..., None]
        rim = np.exp(-((PR - R) / 2.0) ** 2)[..., None] * 0.8
        sh = np.exp(-np.maximum(PR - R, 0) / 50)[..., None] * (1 - m) * 0.4
        out = A * (1 - m) * (1 - sh) + B * m
        return out * (1 - rim) + WHITE * rim
    return frame_for(b, t)


# ----------------------------------------------------------------- words stamped letter by letter
_fonts, _words = {}, {}


def font(p, s):
    if (p, s) not in _fonts: _fonts[(p, s)] = ImageFont.truetype(p, s)
    return _fonts[(p, s)]


TY = int(H * 0.79)


def word_data(word):
    if word not in _words:
        size = 150
        while True:
            f = font(F_TXT, size); trk = size * 0.04
            total = sum(f.getlength(c) for c in word) + trk * (len(word) - 1)
            if total <= W - 220: break
            size -= 4
        l, tp, r, bt = f.getbbox("H")
        cap = bt - tp
        x = (W - total) / 2; glyphs = []
        for c in word:
            gw = int(f.getlength(c)) + 12
            m = Image.new("L", (gw, cap + 12), 0)
            ImageDraw.Draw(m).text((6, 6 - tp), c, font=f, fill=255)
            glyphs.append((x - 6 + gw / 2, m))
            x += f.getlength(c) + trk
        _words[word] = dict(glyphs=glyphs, cap=cap, total=total)
    return _words[word]


def word_overlay(img, t, t0, t1, word):
    d = t - t0
    hold = min(2.4, t1 - t0 - 0.45) if t1 < END_T - 1e-6 else 99  # the last word stays until the iris closes
    if d < 0 or d > hold + 0.5: return img
    D = word_data(word); cap = D["cap"]
    vis = ease_out(d / 0.25) * (1 - ease((d - hold - 0.1) / 0.35))
    band = np.exp(-((ROWS - (TY + cap / 2)) / 300) ** 2)[:, None, None]
    img = img * (1 - 0.45 * band * vis)
    layer = Image.new("L", (W, H), 0)
    n = len(D["glyphs"])
    for k, (cx, gm) in enumerate(D["glyphs"]):
        # stamp in: from 1.9x to 1x, landing ~0.2s after it starts; out: grows a little and fades
        li = (d - 0.02 - k * 0.035) / 0.2
        lo = (d - hold - k * 0.02) / 0.22
        if li <= 0 or lo >= 1: continue
        sc = lerp(1.9, 1.0, ease_out(li, 3)) * lerp(1.0, 1.25, ease_in(lo, 2))
        al = ease_out(li / 0.6, 2) * (1 - ease(lo))
        gw, gh = gm.size
        g = gm.resize((max(1, int(gw * sc)), max(1, int(gh * sc))), Image.BILINEAR)
        if al < 1: g = g.point(lambda v, a=al: int(v * a))
        x0 = int(cx - g.size[0] / 2); y0 = int(TY + cap / 2 - g.size[1] / 2)
        layer.paste(Image.fromarray(np.maximum(np.asarray(layer.crop((x0, y0, x0 + g.size[0], y0 + g.size[1]))), np.asarray(g))), (x0, y0))
    full = to_np(layer)[..., None]
    sh = to_np(layer.resize((W // 4, H // 4)).filter(ImageFilter.GaussianBlur(5)).resize((W, H)))[..., None]
    img = img * (1 - 0.55 * np.clip(np.roll(sh, 10, 0) * 1.6, 0, 1))
    img = img * (1 - full) + full * WHITE
    # red brackets close in from wide once the last letter lands, and open out at the end
    land = 0.02 + (n - 1) * 0.035 + 0.2
    bc = ease_out((d - land + 0.1) / 0.35, 4) * (1 - ease_in((d - hold) / 0.3, 2))
    if bc > 0.01:
        gap = lerp(260, 44, bc)
        xa = int((W - D["total"]) / 2 - gap); xb = int((W + D["total"]) / 2 + gap)
        ya, yb = int(TY - 30), int(TY + cap + 30); L = 26
        for x, dx in ((xa, 1), (xb, -1)):
            if 0 <= x < W - 5:
                img[ya:yb, x - 2:x + 3] = img[ya:yb, x - 2:x + 3] * (1 - bc) + RED * bc
                xs = sorted((x, x + dx * L))
                img[ya:ya + 5, xs[0]:xs[1]] = img[ya:ya + 5, xs[0]:xs[1]] * (1 - bc) + RED * bc
                img[yb - 5:yb, xs[0]:xs[1]] = img[yb - 5:yb, xs[0]:xs[1]] * (1 - bc) + RED * bc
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
    # iris closes on the last shot, then opens on the dark card
    if u < 0.4:
        qq = ease_in(u / 0.4, 2)
        t0, t1, w = WORDS[-1]
        return iris(word_overlay(sharp, t, t0, t1, w), lerp(RMAX, 0, qq), qq * 0.5)
    img = blur(sharp, 44) * 0.16
    L = logo()
    lh, lw = L["bar"].shape
    sc_l = lerp(1.0, 1.03, ease(u / 6)) * 1.08
    tw_, th_ = min(int(lw * sc_l), W - 40), int(lh * sc_l)
    ox, oy = (W - tw_) // 2, int(H * 0.47) - th_ // 2

    def up(a_):
        return to_np(to_pil(a_).resize((tw_, th_), Image.LANCZOS))
    mt = np.clip(up(L["orchid"]) + up(L["spare"]), 0, 1)
    mb = up(L["bar"])
    # the logo is stamped: drops from 1.6x to 1x on the beat after the iris opens
    st = (u - 0.75) / 0.25
    if st > 0:
        sc = lerp(1.6, 1.0, ease_out(st, 3)); al = ease_out(st / 0.6, 2)
        lay = np.zeros((H, W), np.float32)
        tw2, th2 = int(tw_ * sc), int(th_ * sc)
        m2 = to_np(to_pil(mt).resize((tw2, th2), Image.BILINEAR)) * al
        x0, y0 = (W - tw2) // 2, int(H * 0.47) - th2 // 2
        xs0, ys0 = max(0, -x0), max(0, -y0)
        xa, ya = max(x0, 0), max(y0, 0)
        wv, hv = min(W, x0 + tw2) - xa, min(H, y0 + th2) - ya
        lay[ya:ya + hv, xa:xa + wv] = m2[ys0:ys0 + hv, xs0:xs0 + wv]
        a1 = lay[..., None]
        sh = to_np(to_pil(lay).resize((W // 4, H // 4)).filter(ImageFilter.GaussianBlur(5)).resize((W, H)))[..., None]
        img = img * (1 - 0.5 * np.roll(sh, 8, 0))
        gx = xx[..., None] + yy[..., None] * 0.6
        gl = np.exp(-((gx - lerp(ox - 200, ox + tw_ + 900, ease((u - 2.4) / 1.0))) / 45) ** 2) * 0.35
        img = img * (1 - a1) + a1 * (WHITE + gl)
        # bar: grows from its centre once the letters land
        pb = ease_out((u - 1.15) / 0.4, 4)
        cols = np.arange(tw_, dtype=np.float32)[None, :]
        bx0, bx1 = np.nonzero(mb.max(0) > 0.05)[0][[0, -1]]
        bc = (bx0 + bx1) / 2; hw = (bx1 - bx0) / 2 * pb + 0.5
        bm = (mb * np.clip(hw - np.abs(cols - bc) + 0.5, 0, 1))[..., None]
        reg = img[oy:oy + th_, ox:ox + tw_]
        img[oy:oy + th_, ox:ox + tw_] = reg * (1 - bm) + bm * (RED + gl[oy:oy + th_, ox:ox + tw_] * 0.5)
    qo = ease_out((u - 0.4) / 0.5, 2)
    img = iris(img, lerp(0, RMAX, qo), 0.5 + 0.5 * qo)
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
