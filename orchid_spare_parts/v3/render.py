#!/usr/bin/env python3
"""Orchid Spare Parts - spot #2 "Chrome & Crimson / Swiss Precision".

High-key silver grade with brand-red accents, Swiss editorial chapter typography
(01 DESIGN / 02 MACHINING / 03 FINISH), beat-locked cuts at 112 BPM, iris / red-bar wipe /
slice / spin-match / bloom transitions, 2.5D camera moves, split-panel logo end card.
Human shots are left out. usage: render.py SOURCE.mp4 WORKDIR OUT_SILENT.mp4 LOGO_DIR [preview t,t,..]
"""
import math, os, subprocess, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SRC, WORK, OUT, LOGO = sys.argv[1:5]
W, H, FPS = 1080, 1920, 30
SW, SH = 720, 1280
BEAT = 60 / 112
RED = np.array([196, 22, 28], np.float32) / 255
INK = np.array([0.06, 0.06, 0.07], np.float32)
PAPER = np.array([0.962, 0.960, 0.952], np.float32)
F_THIN = "/usr/share/fonts/opentype/inter/Inter-ExtraLight.otf"
F_MED = "/usr/share/fonts/opentype/inter/Inter-Medium.otf"
F_SEMI = "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf"

# (beats, src_a, src_b, transition_in, camera) ; camera keys s, cx, cy, r, k, kx as (start, end)
C = dict
SHOT_LIST = [
    (2, 0.02, 0.58, "iris",    C(s=(1.20, 1.38), cx=(10, 0), cy=(60, 50), r=(-1.5, 0.5), k=(0.04, 0.0))),
    (1, 1.90, 2.25, "cut",     C(s=(1.15, 1.25), cx=(0, 0), cy=(0, 0), r=(0.8, -0.4))),
    (2, 2.35, 3.25, "slices",  C(s=(1.85, 2.05), cx=(105, 100), cy=(-170, -175), r=(0, -0.8), kx=(0.03, 0.0))),
    (2, 0.62, 1.18, "redwipe", C(s=(1.12, 1.28), cx=(0, 20), cy=(40, 60), r=(1.2, -0.4), kx=(-0.03, 0.02))),
    (1, 1.21, 1.42, "cut",     C(s=(1.25, 1.35), cx=(0, 0), cy=(0, 0), r=(-0.6, 0.6))),
    (2, 6.78, 7.75, "slices",  C(s=(1.30, 1.14), cx=(0, 0), cy=(60, 40), r=(-1.0, 0.6), k=(0.0, 0.03))),
    (2, 7.85, 8.85, "cut",     C(s=(1.12, 1.26), cx=(-20, 10), cy=(0, 0), r=(0.8, -0.6), kx=(0.03, -0.02))),
    (1, 8.95, 9.95, "cut",     C(s=(1.15, 1.22), cx=(0, 0), cy=(0, 0), r=(0, 0))),
    (2, 10.05, 11.00, "spin",  C(s=(1.12, 1.25), cx=(0, -10), cy=(0, 30), r=(-1.0, 1.0), k=(0.02, -0.02))),
    (1, 11.10, 12.10, "cut",   C(s=(1.30, 1.20), cx=(0, 0), cy=(40, 40), r=(0.5, -0.5))),
    (1, 12.20, 13.20, "cut",   C(s=(1.15, 1.25), cx=(0, 0), cy=(-40, -40), r=(-0.5, 0.5))),
    (2, 13.30, 14.30, "slices", C(s=(1.25, 1.12), cx=(20, -10), cy=(0, 0), r=(1.2, -0.6), kx=(-0.03, 0.02))),
    (2, 14.40, 15.40, "spin",  C(s=(1.12, 1.28), cx=(0, 0), cy=(0, 0), r=(-1.5, 0.5), k=(0.03, 0.0))),
    (1, 15.50, 16.50, "cut",   C(s=(1.20, 1.28), cx=(0, 0), cy=(0, 0), r=(0, 0))),
    (3, 16.55, 17.62, "spin",  C(s=(1.30, 1.12), cx=(30, 0), cy=(0, 0), r=(-2.0, 1.0), k=(0.0, 0.0))),
    (2, 17.70, 18.65, "bloom", C(s=(1.12, 1.24), cx=(0, 0), cy=(0, 20), r=(0.6, -0.6), kx=(0.02, -0.02))),
    (1, 1.44, 1.60, "redwipe", C(s=(1.12, 1.20), cx=(0, 0), cy=(0, 0), r=(0, 0))),
    (2, 18.75, 19.72, "cut",   C(s=(1.45, 1.55), cx=(70, 60), cy=(150, 140), r=(-1.0, 0.5), k=(0.02, 0.0))),
    (4, 19.80, 20.90, "bloom", C(s=(1.30, 1.42), cx=(0, 0), cy=(150, 150), r=(0.8, -0.4), k=(0.03, 0.0), kx=(0.0, 0.0))),
]
END_BEATS = 8
SHOTS, t = [], 0.0
for beats, a, b, tr, cam in SHOT_LIST:
    d = beats * BEAT
    SHOTS.append(dict(t=(t, t + d), src=(a, b), tr=tr, cam=cam))
    t += d
END_T = t
DUR = END_T + END_BEATS * BEAT
NF = int(round(DUR * FPS))
CHAPTERS = [(SHOTS[0]["t"][0], "01", "DESIGN"), (SHOTS[3]["t"][0], "02", "MACHINING"), (SHOTS[16]["t"][0], "03", "FINISH")]
ACCENTS = [SHOTS[3]["t"][0], SHOTS[16]["t"][0], END_T]  # micro camera shake on story hits


def clamp(x, a=0.0, b=1.0):
    return min(max(x, a), b)


def ease(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def ease_out(x, p=3):
    return 1 - (1 - clamp(x)) ** p


def ease_in_out(x, p=3):
    x = clamp(x)
    return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def lerp(a, b, x):
    return a + (b - a) * x


# ----------------------------------------------------------------- source
def decode(a, b, name):
    path = os.path.join(WORK, name + ".npy")
    if not os.path.exists(path):
        start = max(a - 0.1, 0)
        cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{b - start + 0.25:.3f}", "-i", SRC,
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
    src_t = min(max(src_t, a - 0.08), b + 0.2)
    f = min(max((src_t - start) * FPS, 0), len(arr) - 1.001)
    i0 = int(f)
    w = f - i0
    if w < 0.1:
        return np.asarray(arr[i0])
    if w > 0.9:
        return np.asarray(arr[i0 + 1])
    return (arr[i0] * (1 - w) + arr[i0 + 1] * w).astype(np.uint8)


def quad(s, cx, cy, r, k, kx):
    for _ in range(50):
        hw, hh = SW / 2 / s, SH / 2 / s
        pts = [(-hw * (1 + k), -hh * (1 + kx)), (-hw * (1 - k), hh * (1 + kx)),
               (hw * (1 - k), hh * (1 - kx)), (hw * (1 + k), -hh * (1 - kx))]
        c, si = math.cos(math.radians(r)), math.sin(math.radians(r))
        out = [(SW / 2 + cx + x * c - y * si, SH / 2 + cy + x * si + y * c) for x, y in pts]
        if all(1 <= x <= SW - 1 and 1 <= y <= SH - 1 for x, y in out):
            return out
        s *= 1.015
    return out


def shake(t):
    dx = dy = 0.0
    for ti in ACCENTS:
        d = t - ti
        if 0 <= d < 0.45:
            a = math.exp(-d * 9)
            dx += a * 6 * math.sin(d * 90)
            dy += a * 8 * math.sin(d * 70 + 1)
    return dx, dy


def render_shot(i, t, extra_s=1.0, extra_r=0.0, out_size=(W, H)):
    sh = SHOTS[i]
    t0, t1 = sh["t"]
    u = (t - t0) / (t1 - t0)
    a, b = sh["src"]
    frame = sample(i, a + (b - a) * u)
    e = ease(u) * 0.6 + u * 0.4  # graceful continuous drift
    cam = sh["cam"]
    g = {k: lerp(cam.get(k, (0, 0))[0], cam.get(k, (0, 0))[1], e) for k in ("cx", "cy", "r", "k", "kx")}
    g["s"] = lerp(cam["s"][0], cam["s"][1], e)
    dx, dy = shake(t)
    q = quad(g["s"] * extra_s, g["cx"] + dx, g["cy"] + dy, g["r"] + extra_r, g["k"], g["kx"])
    im = Image.fromarray(frame).transform(out_size, Image.QUAD, [c for p in q for c in p], Image.BICUBIC)
    return np.asarray(im).astype(np.float32) / 255


# ----------------------------------------------------------------- look
def grade(img):
    """High-key chrome: neutral-cool silver, desaturated except brand-like reds, soft contrast."""
    y = (img[..., 0] * 0.2126 + img[..., 1] * 0.7152 + img[..., 2] * 0.0722)[..., None]
    redness = np.clip((img[..., :1] - np.maximum(img[..., 1:2], img[..., 2:3]) - 0.12) * 4, 0, 1)
    sat = 0.72 + 0.45 * redness
    img = y + (img - y) * sat
    img = img * 1.05 + 0.01
    img = img + (img - 0.5) * 0.12
    img = img * img * (3 - 2 * img) * 0.3 + img * 0.7
    img = img + (1 - y) ** 3 * np.array([-0.01, 0.0, 0.02], np.float32)  # cool steel shadows
    return np.clip(img, 0, 1)


def halation(img, k=0.22):
    small = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((270, 480), Image.BILINEAR)
    s = np.asarray(small).astype(np.float32) / 255
    hl = np.clip((s.max(2, keepdims=True) - 0.78) / 0.22, 0, 1) ** 2 * s
    bl = Image.fromarray((hl * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(9)).resize((W, H), Image.BILINEAR)
    return img + np.asarray(bl).astype(np.float32) / 255 * k * np.array([1.0, 0.97, 0.94], np.float32)


yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
RAD = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 * 0.8 + ((yy - H / 2) / (H / 2)) ** 2)
VIGN = (1 - 0.32 * np.clip(RAD - 0.45, 0, 1) ** 1.8)[..., None].astype(np.float32)
GRAIN = [np.random.default_rng(s).normal(0, 1, (H // 2, W // 2)).astype(np.float32) for s in range(5)]


def zoom_blur(img, amount, k=6, angle=0.0):
    if amount < 0.01 and abs(angle) < 0.3:
        return img
    pil = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    acc = img.copy()
    for i in range(1, k):
        f = i / (k - 1)
        z = pil.rotate(angle * f, Image.BILINEAR, center=(W / 2, H / 2))
        sc = 1 + amount * f
        w2, h2 = int(W * sc), int(H * sc)
        z = z.resize((w2, h2), Image.BILINEAR).crop(((w2 - W) // 2, (h2 - H) // 2, (w2 - W) // 2 + W, (h2 - H) // 2 + H))
        acc += np.asarray(z).astype(np.float32) / 255
    return acc / k


# ----------------------------------------------------------------- transitions
TW = {"iris": 0.55, "redwipe": 0.22, "slices": 0.2, "spin": 0.16, "bloom": 0.22, "cut": 0.0}


def look(img):
    return halation(grade(img))


def frame_for_shot(i, t, extra_s=1.0, extra_r=0.0):
    return look(render_shot(i, t, extra_s, extra_r))


def footage(t):
    idx = max(i for i, s in enumerate(SHOTS) if s["t"][0] <= t + 1e-6)
    t0, t1 = SHOTS[idx]["t"]
    nxt = idx + 1 if idx + 1 < len(SHOTS) else None
    # outgoing half of the next transition
    if nxt is not None:
        tr = SHOTS[nxt]["tr"]
        h = TW[tr]
        if tr in ("redwipe", "slices", "bloom") and t > t1 - h:
            return blend_trans(tr, idx, nxt, t, (t - (t1 - h)) / (2 * h))
        if tr == "spin" and t > t1 - h:
            p = (t - (t1 - h)) / h
            img = frame_for_shot(idx, t, 1 + 0.25 * p ** 2, 10 * p ** 2)
            return zoom_blur(img, 0.12 * p, angle=8 * p) + 0.25 * p ** 3
    tr = SHOTS[idx]["tr"]
    h = TW[tr]
    d = t - t0
    if tr in ("redwipe", "slices", "bloom") and d < h and idx > 0:
        return blend_trans(tr, idx - 1, idx, t, (d + h) / (2 * h))
    if tr == "spin" and d < h:
        p = 1 - d / h
        img = frame_for_shot(idx, t, 1 + 0.25 * p ** 2, -10 * p ** 2)
        return zoom_blur(img, 0.12 * p, angle=-8 * p) + 0.25 * p ** 3
    if tr == "iris":
        img = frame_for_shot(idx, t)
        p = ease_in_out(d / h)
        R = p * math.hypot(W, H) / 2 * 1.02
        dist = np.sqrt((xx - W / 2) ** 2 + (yy - H / 2) ** 2)
        m = np.clip((R - dist) / 3 + 0.5, 0, 1)[..., None]
        ring = np.exp(-((dist - R) / 4) ** 2)[..., None] * (1 - ease((d - h * 0.8) / (h * 0.2)))
        img = img * m + PAPER * 0.02 * (1 - m)
        return img * (1 - ring) + RED * ring
    img = frame_for_shot(idx, t)
    if tr == "cut" and idx > 0 and d < 0.18:  # punch-in accent on hard cuts
        p = 1 - d / 0.18
        img = frame_for_shot(idx, t, 1 + 0.06 * p ** 2) + 0.06 * p ** 2
    return img


def blend_trans(tr, a, b, t, p):
    p = clamp(p)
    A = frame_for_shot(a, t)
    B = frame_for_shot(b, t)
    if tr == "bloom":
        w = ease(p)
        glow = math.sin(math.pi * p) ** 2
        return A * (1 - w) + B * w + glow * 0.55 * (0.4 + (A * (1 - w) + B * w))
    if tr == "slices":
        n = 4
        out = A.copy()
        for k in range(n):
            q = ease_out((p - k * 0.1) / 0.6, 3)
            x0, x1 = k * W // n, (k + 1) * W // n
            off = int((1 - q) * H * (1 if k % 2 == 0 else -1))
            if q <= 0:
                continue
            col = np.roll(B[:, x0:x1], off, axis=0)
            if off > 0:
                col[:off] = A[:off, x0:x1]
            elif off < 0:
                col[off:] = A[off:, x0:x1]
            out[:, x0:x1] = col
            # thin red seam on the moving edge
            edge = off if off > 0 else H + off
            if 0 < edge < H and q < 1:
                out[max(edge - 3, 0):edge + 3, x0:x1] = RED
        return out
    # redwipe: diagonal brand-red band sweeps; new shot is revealed behind it
    diag = (xx * 0.55 + (H - yy)) / (W * 0.55 + H)  # 0 bottom-left -> 1 top-right
    pos = lerp(-0.35, 1.35, ease_in_out(p))
    band = 0.22
    newm = np.clip((pos - band / 2 - diag) * 200, 0, 1)[..., None]
    redm = np.clip((pos + band / 2 - diag) * 200, 0, 1)[..., None] * (1 - newm)
    out = A * (1 - newm) + B * newm
    shade = 0.88 + 0.12 * np.clip((pos + band / 2 - diag) / band, 0, 1)[..., None]
    return out * (1 - redm) + RED * shade * redm


# ----------------------------------------------------------------- typography & graphics
_fonts = {}


def font(p, s):
    if (p, s) not in _fonts:
        _fonts[(p, s)] = ImageFont.truetype(p, s)
    return _fonts[(p, s)]


def over(img, mask, color, alpha=1.0):
    m = np.asarray(mask).astype(np.float32)[..., None] / 255 * alpha
    return img * (1 - m) + np.asarray(color, np.float32) * m


def over_sh(img, mask, color, alpha=1.0, sh=0.45, r=10):
    """composite with a soft contact shadow so light type reads on bright footage"""
    small = mask.resize((W // 2, H // 2), Image.BILINEAR).filter(ImageFilter.GaussianBlur(r / 2))
    sm = np.asarray(small.resize((W, H), Image.BILINEAR)).astype(np.float32)[..., None] / 255
    sm = np.roll(sm, 5, axis=0)
    img = img * (1 - sh * alpha * np.clip(sm * 1.6, 0, 1))
    return over(img, mask, color, alpha)


def chapter(img, t, t0, num, label):
    u = t - t0
    if u < 0 or u > 2.0:
        return img
    out_p = ease((u - 1.55) / 0.4)
    # big outlined numeral rising from a clip line, drifting (parallax) slower than footage
    f = font(F_THIN, 280)
    m = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(m)
    x, base = 78, 560 - u * 22
    for n, ch in enumerate(num):
        p = ease_out((u - 0.05 - n * 0.08) / 0.55, 4)
        lay = Image.new("L", (240, 330), 0)
        ImageDraw.Draw(lay).text((4, 0), ch, font=f, fill=255)
        win = Image.new("L", lay.size, 0)
        win.paste(lay, (0, int((1 - p) * 330 - out_p * -330 * 0) + int(out_p * -330)))
        m.paste(win, (int(x), int(base - 330)), win)
        x += f.getlength(ch) + 6
    img = over_sh(img, m, (1, 1, 1), 0.95, 0.4, 18)
    # red bar + label
    pb = ease_out((u - 0.25) / 0.45, 4) * (1 - out_p)
    m2 = Image.new("L", (W, H), 0)
    d2 = ImageDraw.Draw(m2)
    by = int(base + 34)
    if pb > 0:
        d2.rectangle([84, by, 84 + int(74 * pb), by + 12], fill=255)
    img = over(img, m2, RED, 1.0)
    m3 = Image.new("L", (W, H), 0)
    f2 = font(F_SEMI, 34)
    x = 180
    for n, ch in enumerate(label):
        p = ease_out((u - 0.4 - n * 0.03) / 0.35) * (1 - ease((u - 1.5 - n * 0.015) / 0.25))
        if p > 0:
            ImageDraw.Draw(m3).text((x + (1 - p) * 30, by - 10), ch, font=f2, fill=int(255 * p))
        x += f2.getlength(ch) + 34 * 0.42
    return over_sh(img, m3, (1, 1, 1), 1.0, 0.5, 6)


def frame_ui(img, t):
    """Swiss editorial frame: hairlines, ticks and a red progress index."""
    a = ease(t / 0.8) * (1 - ease((t - (END_T - 0.3)) / 0.3))
    if a <= 0:
        return img
    m = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(m)
    y1, y2, mx = 150, H - 170, 64
    d.line([(mx, y1), (W - mx, y1)], fill=110, width=2)
    d.line([(mx, y2), (W - mx, y2)], fill=110, width=2)
    for k in range(0, 21):
        x = mx + k * (W - 2 * mx) / 20
        d.line([(x, y2), (x, y2 + (14 if k % 5 == 0 else 7))], fill=150, width=2)
    img = over(img, m, (1, 1, 1), 0.5 * a)
    m2 = Image.new("L", (W, H), 0)
    px = mx + (W - 2 * mx) * clamp(t / END_T)
    ImageDraw.Draw(m2).rectangle([mx, y2 - 2, px, y2 + 2], fill=255)
    ImageDraw.Draw(m2).rectangle([px - 5, y2 - 9, px + 5, y2 + 9], fill=255)
    return over(img, m2, RED, 0.95 * a)


# ----------------------------------------------------------------- end card
_logo = {}


def logo():
    if not _logo:
        for n in ("bar", "orchid", "spare"):
            _logo[n] = np.asarray(Image.open(os.path.join(LOGO, n + ".png"))).astype(np.float32) / 255
        o = _logo["orchid"]
        cols = np.where((o > 0.1).any(0))[0]
        segs, s0 = [], cols[0]
        for a, b in zip(cols[:-1], cols[1:]):
            if b - a > 1:
                segs.append((s0, a + 1)); s0 = b
        segs.append((s0, cols[-1] + 1))
        _logo["letters"] = segs
        _logo["base"] = np.where((o > 0.1).any(1))[0].max() + 2
    return _logo


def rounded_mask(w, h, r):
    m = Image.new("L", (w * 2, h * 2), 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, w * 2 - 1, h * 2 - 1], r * 2, fill=255)
    return np.asarray(m.resize((w, h), Image.LANCZOS)).astype(np.float32)[..., None] / 255


def end_frame(t):
    u = t - END_T
    last = len(SHOTS) - 1
    p = ease_in_out(u / 0.9)
    # panel geometry: full frame -> card in the upper part
    x0, y0 = lerp(0, 90, p), lerp(0, 250, p)
    x1, y1 = lerp(W, W - 90, p), lerp(H, 1250, p)
    pw, ph = int(x1 - x0), int(y1 - y0)
    # product keeps living inside the card: slow continued push, framed to the part
    sh = SHOTS[last]
    a, b = sh["src"]
    src_t = lerp(b - 0.55, b, clamp(u / 4.3))  # slow continuation; never reaches the source's own end slate
    fr = sample(last, src_t)
    aspect = pw / ph
    s_full = lerp(1.42, 1.0, p) * 1.0
    # source crop matching card aspect, centred on the part
    ch_ = SH / lerp(1.42, 1.62, p)
    cw_ = min(SW, ch_ * aspect)
    ch_ = cw_ / aspect
    cxs, cys = SW / 2, SH / 2 + lerp(150, 175, p)
    cys = min(max(cys, ch_ / 2), SH - ch_ / 2)
    k = 0.03 * (1 - p) + 0.012 * math.sin(u * 0.9)
    q = [(cxs - cw_ / 2 * (1 + k), cys - ch_ / 2), (cxs - cw_ / 2 * (1 - k), cys + ch_ / 2),
         (cxs + cw_ / 2 * (1 - k), cys + ch_ / 2), (cxs + cw_ / 2 * (1 + k), cys - ch_ / 2)]
    card = Image.fromarray(fr).transform((pw, ph), Image.QUAD, [c for pt in q for c in pt], Image.BICUBIC)
    card = grade(np.asarray(card).astype(np.float32) / 255)
    img = np.empty((H, W, 3), np.float32)
    img[:] = PAPER
    img = img - 0.04 * np.clip(RAD - 0.6, 0, 1)[..., None]
    # card shadow
    if p > 0.02:
        sm = Image.new("L", (W // 4, H // 4), 0)
        ImageDraw.Draw(sm).rounded_rectangle([x0 / 4, (y0 + 26) / 4, x1 / 4, (y1 + 26) / 4], 8, fill=255)
        sm = np.asarray(sm.filter(ImageFilter.GaussianBlur(9)).resize((W, H), Image.BILINEAR)).astype(np.float32)[..., None] / 255
        img = img * (1 - 0.22 * p * sm)
    rm = rounded_mask(pw, ph, int(28 * p) + 1)
    X0, Y0 = int(x0), int(y0)
    reg = img[Y0:Y0 + ph, X0:X0 + pw]
    img[Y0:Y0 + ph, X0:X0 + pw] = reg * (1 - rm) + card * rm
    # red hairline under the card + index ticks
    pl = ease_out((u - 0.7) / 0.6, 4)
    m = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(m)
    if pl > 0:
        d.rectangle([90, 1290, 90 + int((W - 180) * pl), 1293], fill=255)
    img = over(img, m, RED, 1.0)
    # logo build
    L = logo()
    lw, lh = L["bar"].shape[1], L["bar"].shape[0]
    bar = L["bar"].copy()
    pb = ease_out((u - 0.95) / 0.5, 4)
    bx = np.where((bar > 0.05).any(0))[0]
    bar[:, int(bx[0] + (bx[-1] - bx[0] + 2) * pb):] = 0
    orc = np.zeros_like(L["orchid"])
    for n, (a_, b_) in enumerate(L["letters"]):
        q_ = ease_out((u - 1.15 - n * 0.055) / 0.55, 4)
        if q_ <= 0:
            continue
        dy = int((1 - q_) * 110)
        col = L["orchid"][:, a_:b_]
        shf = np.zeros_like(col)
        shf[dy:] = col[:lh - dy] if dy > 0 else col
        shf[L["base"]:] = 0
        orc[:, a_:b_] = shf
    spr = np.zeros_like(L["spare"])
    ps = ease_out((u - 1.7) / 0.6)
    if ps > 0:
        dx = int((1 - ps) * -60)
        src = L["spare"]
        if dx < 0:
            spr[:, :dx] = src[:, -dx:]
        else:
            spr = src.copy()
        spr[:, :np.where((src > 0.05).any(0))[0][0] - 4] = 0
        spr *= ps
    sc = lerp(0.88, 0.92, ease(u / 4))
    tw_, th_ = int(lw * sc), int(lh * sc)
    ox, oy = (W - tw_) // 2, 1480 - th_ // 2

    def up(a_):
        return np.asarray(Image.fromarray((a_ * 255).astype(np.uint8)).resize((tw_, th_), Image.LANCZOS)).astype(np.float32)[..., None] / 255
    mb, ink = up(bar), np.clip(up(orc) + up(spr), 0, 1)
    gx = np.arange(tw_, dtype=np.float32)[None, :] + np.arange(th_, dtype=np.float32)[:, None] * 0.6
    gl = (np.exp(-((gx - lerp(-200, tw_ + 200, ease((u - 2.4) / 0.9))) / 40.0) ** 2) * 0.4)[..., None]
    reg = img[oy:oy + th_, ox:ox + tw_]
    reg = reg * (1 - ink) + (INK + gl) * ink
    reg = reg * (1 - mb) + (RED + gl * 0.6) * mb
    img[oy:oy + th_, ox:ox + tw_] = reg
    img = img * (1 - ease((u - (END_BEATS * BEAT - 0.4)) / 0.4))
    return img


# ----------------------------------------------------------------- frame assembly
def render_frame(n):
    t = n / FPS
    if t < END_T:
        img = footage(t)
        for t0, num, lab in CHAPTERS:
            img = chapter(img, t, t0 + (0.12 if t0 > 0 else 0.35), num, lab)
        img = frame_ui(img, t)
        img = img * VIGN
    else:
        img = end_frame(t)
    g = np.asarray(Image.fromarray(((GRAIN[n % 5] * 0.16 + 0.5).clip(0, 1) * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR))
    img = img + (g.astype(np.float32) / 255 - 0.5)[..., None] * 0.05
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def worker(job):
    a, b, path = job
    load_all()
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                          "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "14",
                          "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
    for n in range(a, b):
        p.stdin.write(render_frame(n).tobytes())
    p.stdin.close()
    p.wait()
    return path


if __name__ == "__main__":
    os.makedirs(WORK, exist_ok=True)
    load_all()
    print(f"duration {DUR:.2f}s, end card at {END_T:.2f}s, frames {NF}")
    if len(sys.argv) > 6 and sys.argv[5] == "preview":
        for tt in [float(x) for x in sys.argv[6].split(",")]:
            Image.fromarray(render_frame(int(round(tt * FPS)))).save(os.path.join(WORK, f"prev_{tt:05.2f}.jpg"), quality=88)
        sys.exit(0)
    nw = 4
    bounds = np.linspace(0, NF, nw + 1).astype(int)
    jobs = [(bounds[i], bounds[i + 1], os.path.join(WORK, f"chunk{i}.mp4")) for i in range(nw)]
    with Pool(nw) as pool:
        parts = pool.map(worker, jobs)
    lst = os.path.join(WORK, "chunks.txt")
    open(lst, "w").write("".join(f"file '{p}'\n" for p in parts))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", OUT], check=True)
    print("done", OUT)
