#!/usr/bin/env python3
"""Orchid Spare Parts - spot #3 "Graphite & Gold".

Dark-luxury look: graphite shadows, amber-gold metal highlights, volumetric light beam with
dust, minimal 1-2 word process labels (wide-tracked, focus-resolve), cuts locked to a 96 BPM
score, gold flare / luma-dip / shutter-split / focus-pull transitions, 2.5D camera moves and a
"milling pass" logo reveal. Human shots are excluded.
usage: render.py SOURCE.mp4 WORKDIR OUT_SILENT.mp4 LOGO_DIR [preview t,t,..]
"""
import math, os, subprocess, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SRC, WORK, OUT, LOGO = sys.argv[1:5]
W, H, FPS = 1080, 1920, 30
SW, SH = 720, 1280
BEAT = 60 / 96
GOLD = np.array([0.95, 0.72, 0.38], np.float32)
RED = np.array([196, 22, 28], np.float32) / 255
F_THIN = "/usr/share/fonts/opentype/inter/Inter-Light.otf"
F_SEMI = "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf"
if not os.path.exists(F_THIN):
    F_THIN = "/usr/share/fonts/opentype/inter/Inter-ExtraLight.otf"

C = dict
# (beats, src_a, src_b, transition_in, label, camera)
SHOT_LIST = [
    (4, 0.05, 1.40, "dipin",  "CAD DESIGN",   C(s=(1.18, 1.34), cx=(30, 10), cy=(-30, -40), r=(-1.2, 0.4), k=(0.035, 0.0))),
    (2, 1.45, 2.78, "focus",  None,           C(s=(1.75, 1.95), cx=(110, 120), cy=(-140, -150), r=(0.6, -0.4), kx=(0.02, 0.0))),
    (3, 7.72, 8.15, "flare",  "SETUP",        C(s=(1.30, 1.42), cx=(-40, -50), cy=(-60, -70), r=(1.0, -0.4), k=(0.0, 0.03))),
    (2, 8.90, 9.62, "dip",    "CNC MILLING",  C(s=(1.14, 1.30), cx=(0, 0), cy=(40, 60), r=(-0.8, 0.6), kx=(-0.03, 0.0))),
    (2, 10.45, 11.12, "shutter", None,        C(s=(1.30, 1.15), cx=(20, 0), cy=(0, 20), r=(1.0, -0.8), k=(0.03, -0.01))),
    (1, 11.95, 12.52, "cut",  None,           C(s=(1.20, 1.28), cx=(0, 0), cy=(60, 60), r=(0, 0))),
    (1, 13.35, 14.05, "cut",  None,           C(s=(1.28, 1.20), cx=(0, 0), cy=(60, 60), r=(0.4, -0.4))),
    (2, 14.85, 15.58, "flare", "SLOT CUTTING", C(s=(1.15, 1.32), cx=(0, -10), cy=(80, 100), r=(-1.0, 0.5), k=(0.02, 0.0))),
    (1, 16.45, 17.02, "focus", None,          C(s=(1.30, 1.18), cx=(10, 0), cy=(60, 60), r=(0.8, -0.6), kx=(0.03, -0.01))),
    (3, 17.85, 18.58, "cut",  None,           C(s=(1.20, 1.40), cx=(0, 0), cy=(80, 110), r=(-0.6, 0.8), k=(0.0, 0.02))),
    (3, 19.35, 20.12, "shutter", "FINISHED",  C(s=(1.45, 1.62), cx=(0, 0), cy=(160, 180), r=(0.8, -0.6), k=(0.03, 0.0))),
]
END_BEATS = 7
SHOTS, t = [], 0.0
for beats, a, b, tr, lab, cam in SHOT_LIST:
    SHOTS.append(dict(t=(t, t + beats * BEAT), src=(a, b), tr=tr, label=lab, cam=cam))
    t += beats * BEAT
END_T = t
DUR = END_T + END_BEATS * BEAT
NF = int(round(DUR * FPS))
HITS = [SHOTS[3]["t"][0], SHOTS[7]["t"][0], END_T + 0.9]


def clamp(x, a=0.0, b=1.0): return min(max(x, a), b)
def ease(x): x = clamp(x); return x * x * (3 - 2 * x)
def ease_out(x, p=3): return 1 - (1 - clamp(x)) ** p
def ease_io(x): x = clamp(x); return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2
def lerp(a, b, x): return a + (b - a) * x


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
    src_t = min(max(src_t, a), b)  # never reach the source's dips to black
    f = min(max((src_t - start) * FPS, 0), len(arr) - 1.001)
    i0 = int(f); w = f - i0
    if w < 0.1: return np.asarray(arr[i0])
    if w > 0.9: return np.asarray(arr[i0 + 1])
    return (arr[i0] * (1 - w) + arr[i0 + 1] * w).astype(np.uint8)


def quad(s, cx, cy, r, k, kx):
    for _ in range(50):
        hw, hh = SW / 2 / s, SH / 2 / s
        pts = [(-hw * (1 + k), -hh * (1 + kx)), (-hw * (1 - k), hh * (1 + kx)),
               (hw * (1 - k), hh * (1 - kx)), (hw * (1 + k), -hh * (1 - kx))]
        c, si = math.cos(math.radians(r)), math.sin(math.radians(r))
        out = [(SW / 2 + cx + x * c - y * si, SH / 2 + cy + x * si + y * c) for x, y in pts]
        if all(1 <= x <= SW - 1 and 1 <= y <= SH - 1 for x, y in out): return out
        s *= 1.015
    return out


def shake(t):
    dx = dy = 0.0
    for ti in HITS:
        d = t - ti
        if 0 <= d < 0.5:
            a = math.exp(-d * 8); dx += a * 5 * math.sin(d * 80); dy += a * 7 * math.sin(d * 63 + 1)
    return dx, dy


def render_shot(i, t, extra_s=1.0):
    sh = SHOTS[i]; t0, t1 = sh["t"]
    u = (t - t0) / (t1 - t0)
    a, b = sh["src"]
    frame = sample(i, a + (b - a) * u)
    e = ease(u) * 0.5 + u * 0.5
    cam = sh["cam"]
    g = {k: lerp(*cam.get(k, (0, 0)), e) for k in ("cx", "cy", "r", "k", "kx")}
    dx, dy = shake(t)
    q = quad(lerp(*cam["s"], e) * extra_s, g["cx"] + dx, g["cy"] + dy, g["r"], g["k"], g["kx"])
    im = Image.fromarray(frame).transform((W, H), Image.QUAD, [c for p in q for c in p], Image.BICUBIC)
    return np.asarray(im).astype(np.float32) / 255


# ----------------------------------------------------------------- look
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
RAD = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 * 0.75 + ((yy - H / 2) / (H / 2)) ** 2)
VIGN = (1 - 0.62 * np.clip(RAD - 0.3, 0, 1) ** 1.5)[..., None].astype(np.float32)
LOWER = (1 - 0.45 * np.clip((yy - H * 0.62) / (H * 0.3), 0, 1) ** 1.2)[..., None].astype(np.float32)
GRAIN = [np.random.default_rng(s).normal(0, 1, (H // 2, W // 2)).astype(np.float32) for s in range(5)]
RNG = np.random.default_rng(3)
DUST = np.column_stack([RNG.uniform(0, W, 90), RNG.uniform(0, H, 90), RNG.uniform(0.2, 1, 90), RNG.uniform(0, 6.3, 90)])


def grade(img):
    y = (img[..., 0] * 0.2126 + img[..., 1] * 0.7152 + img[..., 2] * 0.0722)[..., None]
    img = y + (img - y) * 0.45                       # mostly monochrome steel
    img = np.clip((img - 0.04) * 1.12, 0, 1)         # deeper blacks
    img = img * img * (3 - 2 * img) * 0.45 + img * 0.55
    yl = (img[..., 0] * 0.2126 + img[..., 1] * 0.7152 + img[..., 2] * 0.0722)[..., None]
    sh, hi = (1 - yl) ** 2, yl ** 1.6
    img = img + sh * np.array([-0.02, -0.005, 0.02], np.float32) + hi * np.array([0.07, 0.025, -0.06], np.float32)
    return np.clip(img, 0, 1)


def glow(img, k=0.35):
    s = np.asarray(Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((270, 480), Image.BILINEAR)).astype(np.float32) / 255
    hl = np.clip((s.max(2, keepdims=True) - 0.7) / 0.3, 0, 1) ** 2 * (0.5 + 0.5 * GOLD)
    bl = Image.fromarray((hl * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(10)).resize((W, H), Image.BILINEAR)
    return img + np.asarray(bl).astype(np.float32) / 255 * k


def beam(img, t, a=1.0):
    """volumetric light shaft from top-left with drifting dust"""
    ang = math.radians(28 + 3 * math.sin(t * 0.4))
    d = (xx * math.cos(ang) + yy * math.sin(ang)) - (300 + 40 * math.sin(t * 0.3))
    shaft = np.exp(-(d / 260.0) ** 2) * np.clip(1.2 - yy / H, 0, 1)
    img = img + (shaft[..., None] * 0.07 * a) * GOLD
    lay = Image.new("L", (W // 2, H // 2), 0)
    dr = ImageDraw.Draw(lay)
    for x0, y0, z, ph in DUST:
        x = ((x0 + 14 * t * z + 20 * math.sin(t * 0.6 + ph)) % W)
        y = ((y0 - 22 * t * z) % H)
        dd = (x * math.cos(ang) + y * math.sin(ang)) - 300
        inb = math.exp(-(dd / 300) ** 2)
        r = 1.2 + 2.2 * z
        dr.ellipse([x / 2 - r, y / 2 - r, x / 2 + r, y / 2 + r], fill=int(255 * z * (0.25 + 0.75 * inb)))
    lay = np.asarray(lay.filter(ImageFilter.GaussianBlur(1.3)).resize((W, H), Image.BILINEAR)).astype(np.float32)[..., None] / 255
    return img + lay * 0.4 * a * GOLD


def look(img, t):
    return glow(grade(img))


EXPOSURE = {0: 0.74, 1: 0.7}  # bright CAD screens: hold highlights


def frame_for(i, t, extra_s=1.0):
    return look(render_shot(i, t, extra_s) * EXPOSURE.get(i, 1.0), t)


def blur(img, r):
    if r < 0.5: return img
    pil = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((W // 2, H // 2), Image.BILINEAR)
    return np.asarray(pil.filter(ImageFilter.GaussianBlur(r / 2)).resize((W, H), Image.BILINEAR)).astype(np.float32) / 255


# ----------------------------------------------------------------- transitions
TW = {"flare": 0.28, "shutter": 0.25, "focus": 0.3, "dip": 0.16, "cut": 0.0, "dipin": 0.0}


def flare_layer(p):
    """gold anamorphic flare travelling across frame; peaks at cut (p=0.5)"""
    cx = lerp(-200, W + 200, p)
    cy = H * 0.46
    inten = math.sin(math.pi * clamp(p)) ** 1.5
    streak = np.exp(-((yy - cy) / 18.0) ** 2) * np.exp(-((xx - cx) / 700.0) ** 2)
    core = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 120.0 ** 2)))
    wash = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2 * 0.3) / (2 * 520.0 ** 2)))
    return (streak * 1.2 + core * 1.1 + wash * 0.6)[..., None] * inten * GOLD


def footage(t):
    idx = max(i for i, s in enumerate(SHOTS) if s["t"][0] <= t + 1e-6)
    t0, t1 = SHOTS[idx]["t"]
    d = t - t0
    nxt = idx + 1 if idx + 1 < len(SHOTS) else None
    if nxt is not None:
        tr = SHOTS[nxt]["tr"]; h = TW[tr]
        if h and t > t1 - h:
            return trans(tr, idx, nxt, t, (t - (t1 - h)) / (2 * h))
    tr = SHOTS[idx]["tr"]; h = TW[tr]
    if h and d < h and idx > 0:
        return trans(tr, idx - 1, idx, t, (d + h) / (2 * h))
    img = frame_for(idx, t)
    if tr == "dipin":
        img = img * ease(d / 0.9)
    if tr == "cut" and d < 0.15:
        img = frame_for(idx, t, 1 + 0.05 * (1 - d / 0.15) ** 2)
    return img


def trans(tr, a, b, t, p):
    p = clamp(p)
    if tr == "flare":
        base = frame_for(a, t) if p < 0.5 else frame_for(b, t)
        return base + flare_layer(p)
    if tr == "dip":  # strobe-black on the downbeat (echoes the source's own rhythm)
        if p < 0.5:
            return frame_for(a, t) * (1 - ease(p * 2)) ** 1.5
        img = frame_for(b, t, 1 + 0.08 * (1 - (p - 0.5) * 2) ** 2)
        return img * ease((p - 0.5) * 2) ** 0.7 + 0.25 * max(0, 1 - (p - 0.5) * 6)
    if tr == "focus":
        A, B = frame_for(a, t), frame_for(b, t)
        r = 22 * math.sin(math.pi * p)
        w = ease((p - 0.3) / 0.4)
        return blur(A, r) * (1 - w) + blur(B, r) * w
    if tr == "shutter":  # machine-door split: A opens horizontally from centre revealing B
        A, B = frame_for(a, t), frame_for(b, t)
        q = ease_io(p)
        gap = q * W / 2
        out = B.copy()
        lw = int(W / 2 - gap)
        if lw > 0:
            out[:, :lw] = A[:, W // 2 - lw:W // 2]
            out[:, W - lw:] = A[:, W // 2:W // 2 + lw]
            for x in (lw, W - lw):  # glowing gold door edges
                x0, x1 = max(x - 3, 0), min(x + 3, W)
                out[:, x0:x1] = out[:, x0:x1] * 0.3 + GOLD * 1.2
        return out
    return frame_for(b, t)


# ----------------------------------------------------------------- typography
_fonts = {}


def font(p, s):
    if (p, s) not in _fonts: _fonts[(p, s)] = ImageFont.truetype(p, s)
    return _fonts[(p, s)]


def over(img, mask, color, alpha=1.0):
    m = np.asarray(mask).astype(np.float32)[..., None] / 255 * alpha
    return img * (1 - m) + np.asarray(color, np.float32) * m


def label(img, t, t0, t1, text):
    """1-2 word process label: wide tracking that settles, resolving from soft focus; gold rule."""
    u, dur = t - t0, t1 - t0
    if u < 0 or u > dur: return img
    pin = ease_out(u / 0.7, 3)
    pout = ease((u - (dur - 0.45)) / 0.4)
    vis = pin * (1 - pout)
    if vis <= 0.01: return img
    f = font(F_THIN, 66)
    trk = 66 * lerp(0.9, 0.4, pin) + 66 * 0.3 * pout
    widths = [f.getlength(c) for c in text]
    total = sum(widths) + trk * (len(text) - 1)
    m = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(m)
    y = H * 0.765 - u * 8
    x = W / 2 - total / 2
    for n, ch in enumerate(text):
        lp = ease_out((u - n * 0.035) / 0.5) * (1 - pout)
        d.text((x, y), ch, font=f, fill=int(255 * lp))
        x += widths[n] + trk
    sharp = m
    soft = m.filter(ImageFilter.GaussianBlur(lerp(9, 0, ease(u / 0.6)) + 6 * pout))
    m = Image.blend(soft, sharp, ease(u / 0.6) * (1 - pout))
    # dark halo for legibility
    sh = np.asarray(m.resize((W // 4, H // 4)).filter(ImageFilter.GaussianBlur(6)).resize((W, H))).astype(np.float32)[..., None] / 255
    img = img * (1 - 0.7 * np.clip(sh * 2.5, 0, 1) * vis)
    img = over(img, m, (0.97, 0.95, 0.9), 1.0)
    # gold rule drawing out from centre + tiny index ticks
    r = Image.new("L", (W, H), 0)
    rl = 150 * ease_out((u - 0.2) / 0.6) * (1 - pout)
    yr = int(y + 92)
    if rl > 1:
        ImageDraw.Draw(r).rectangle([W / 2 - rl, yr, W / 2 + rl, yr + 2], fill=255)
        ImageDraw.Draw(r).rectangle([W / 2 - 3, yr - 5, W / 2 + 3, yr + 7], fill=255)
    return over(img, r, GOLD, 0.95)


# ----------------------------------------------------------------- end card: milling-pass logo reveal
_logo = {}


def logo():
    if not _logo:
        for n in ("bar", "orchid", "spare"):
            _logo[n] = np.asarray(Image.open(os.path.join(LOGO, n + ".png"))).astype(np.float32) / 255
    return _logo


def end_frame(t):
    u = t - END_T
    last = len(SHOTS) - 1
    # background: last shot, defocused, sinking into graphite
    a, b = SHOTS[last]["src"]
    fr = sample(last, b)
    q = quad(lerp(1.62, 1.85, clamp(u / 4.4)), 0, 180, lerp(-0.6, -1.4, clamp(u / 4.4)), 0.03, 0)
    bg = Image.fromarray(fr).transform((W // 2, H // 2), Image.QUAD, [c for p in q for c in p], Image.BILINEAR)
    bg = grade(np.asarray(bg.filter(ImageFilter.GaussianBlur(lerp(2, 14, ease(u / 1.0)))).resize((W, H), Image.BILINEAR)).astype(np.float32) / 255)
    img = bg * lerp(1.0, 0.22, ease(u / 1.0))
    img = img * (1 - 0.6 * np.exp(-(u / 0.12) ** 2))   # dip on the downbeat
    img = beam(img, t, 0.9)
    L = logo()
    lh, lw = L["bar"].shape
    sc = lerp(0.86, 0.9, ease(u / 4.4))
    tw_, th_ = int(lw * sc), int(lh * sc)
    ox, oy = (W - tw_) // 2, int(H * 0.47) - th_ // 2

    def up(a_):
        return np.asarray(Image.fromarray((a_ * 255).astype(np.uint8)).resize((tw_, th_), Image.LANCZOS)).astype(np.float32)[..., None] / 255
    mb, mt = up(L["bar"]), np.clip(up(L["orchid"]) + up(L["spare"]), 0, 1)
    # the "cutter" sweeps left->right; everything behind it is revealed (machined) with a hot edge
    pp = ease_io((u - 0.75) / 1.25)
    cut_x = lerp(-60, tw_ + 60, pp)
    xs = np.arange(tw_, dtype=np.float32)[None, :, None]
    rev = np.clip((cut_x - xs) / 10, 0, 1)
    hot = np.exp(-((xs - cut_x) / 14.0) ** 2) * (0 < pp < 1)
    reg = img[oy:oy + th_, ox:ox + tw_]
    glint = np.exp(-((xs + np.arange(th_, dtype=np.float32)[:, None, None] * 0.6 - lerp(-200, tw_ + 200, ease((u - 2.6) / 1.0))) / 45) ** 2) * 0.5
    text_col = np.array([0.97, 0.96, 0.93], np.float32) + glint * GOLD
    reg = reg * (1 - mt * rev) + text_col * mt * rev
    reg = reg * (1 - mb * rev) + (RED + glint * 0.5) * mb * rev
    reg = reg + hot * (mt + mb + 0.15) * GOLD * 1.6
    img[oy:oy + th_, ox:ox + tw_] = reg
    # the cutter itself: thin vertical gold light line spanning the logo height
    if 0 < pp < 1:
        X = ox + int(cut_x)
        band = np.exp(-((xx[oy - 80:oy + th_ + 80, :] - X) / 3.0) ** 2) * np.exp(-((yy[oy - 80:oy + th_ + 80, :] - (oy + th_ / 2)) / (th_ * 0.75)) ** 2)
        img[oy - 80:oy + th_ + 80] += band[..., None] * GOLD * 1.4
        # sparks thrown off the cutter
        rng = np.random.default_rng(int(t * 1000))
        lay = Image.new("L", (W, H), 0); dr = ImageDraw.Draw(lay)
        for _ in range(26):
            ang = rng.uniform(-2.6, -0.5); ln = rng.uniform(20, 110); yy0 = oy + rng.uniform(0.2, 0.9) * th_
            dr.line([(X, yy0), (X + math.cos(ang) * ln, yy0 + math.sin(ang) * ln * -1 * rng.choice([-1, 1]))], fill=int(rng.uniform(120, 255)), width=2)
        img = img + np.asarray(lay.filter(ImageFilter.GaussianBlur(1))).astype(np.float32)[..., None] / 255 * GOLD
    # gold rule under the mark after the pass
    r = Image.new("L", (W, H), 0)
    rl = (tw_ / 2) * ease_out((u - 2.0) / 0.8)
    if rl > 1:
        ImageDraw.Draw(r).rectangle([W / 2 - rl, oy + th_ + 50, W / 2 + rl, oy + th_ + 51], fill=255)
    img = over(img, r, GOLD, 0.8)
    img = img * (1 - ease((u - (END_BEATS * BEAT - 0.45)) / 0.45))
    return img


# ----------------------------------------------------------------- assembly
def render_frame(n):
    t = n / FPS
    if t < END_T:
        img = footage(t)
        img = img * LOWER   # cinematic lower-third falloff keeps labels legible
        img = beam(img, t, 0.6)
        for s in SHOTS:
            if s["label"]:
                # label spans the chapter until the next labelled shot (or end)
                nxt = [o["t"][0] for o in SHOTS if o["label"] and o["t"][0] > s["t"][0]]
                t1 = (nxt[0] if nxt else END_T) - 0.05
                img = label(img, t, s["t"][0] + 0.25, min(t1, s["t"][0] + 2.6), s["label"])
        img = img * VIGN
    else:
        img = end_frame(t) * (0.55 + 0.45 * VIGN)
    g = np.asarray(Image.fromarray(((GRAIN[n % 5] * 0.16 + 0.5).clip(0, 1) * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR))
    img = img + (g.astype(np.float32) / 255 - 0.5)[..., None] * 0.07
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
    print(f"duration {DUR:.2f}s end {END_T:.2f}s cuts {[round(s['t'][0], 2) for s in SHOTS]}")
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
