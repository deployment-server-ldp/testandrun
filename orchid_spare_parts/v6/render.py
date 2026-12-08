#!/usr/bin/env python3
"""Orchid Spare Parts - spot #5 "Noir Rouge" (toothed bar for high-speed cigarette machines).

Cinematic black & white with selective brand red, film halation/grain/gate weave,
chapter words as giant knockout windows the camera flies through, 3D card-push /
projector-flicker / red light-burn transitions locked to an 88 BPM noir score,
and a knockout-to-solid logo reveal. Human shots and reflections are cut or cropped out.
usage: render.py SOURCE.mp4 WORKDIR OUT_SILENT.mp4 LOGO_DIR [preview t,..]
"""
import math, os, subprocess, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SRC, WORK, OUT, LOGO = sys.argv[1:5]
W, H, FPS = 1080, 1920, 30
SW, SH = 720, 1280
BEAT = 60 / 88
RED = np.array([196, 22, 28], np.float32) / 255
F_BIG = "/usr/share/fonts/opentype/inter/InterDisplay-Bold.otf"
F_TAG = "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf"

C = dict
# (beats, src_a, src_b, transition_in, chapter_word, camera)
SHOT_LIST = [
    (4, 0.30, 2.60, "word", "CAD DESIGN", C(s=(1.70, 1.85), cx=(-60, -50), cy=(110, 100), r=(-1.2, 0.4), k=(0.03, 0.0))),
    (2, 3.00, 4.80, "flicker", None, C(s=(1.50, 1.62), cx=(0, 10), cy=(-60, -70), r=(0.8, -0.4), kx=(0.03, 0.0))),
    (3, 15.00, 16.60, "word", "CNC MILLING", C(s=(1.30, 1.45), cx=(0, 0), cy=(140, 160), r=(-0.8, 0.6), k=(0.03, 0.0))),
    (3, 19.00, 21.60, "card", None, C(s=(1.15, 1.30), cx=(0, 0), cy=(40, 60), r=(1.0, -0.6), kx=(0.03, -0.01))),
    (2, 25.30, 26.90, "burn", None, C(s=(1.45, 1.35), cx=(0, 0), cy=(170, 170), r=(-0.6, 0.6))),
    (2, 16.70, 18.20, "flicker", None, C(s=(1.45, 1.58), cx=(10, 0), cy=(150, 160), r=(0.8, -0.4), k=(0.02, 0.0))),
    (3, 38.60, 40.30, "word", "TOOTH PROFILE", C(s=(1.35, 1.50), cx=(0, 0), cy=(150, 170), r=(-0.8, 0.6), kx=(-0.02, 0.02))),
    (3, 40.50, 42.80, "card", None, C(s=(1.40, 1.25), cx=(0, 0), cy=(140, 140), r=(1.0, -0.6), k=(0.03, -0.01))),
    (4, 43.00, 46.20, "word", "FINISHED", C(s=(1.20, 1.36), cx=(0, 0), cy=(60, 80), r=(-1.5, 0.5), k=(0.03, 0.0))),
    (3, 46.30, 49.40, "burn", None, C(s=(1.25, 1.40), cx=(0, 0), cy=(40, 60), r=(1.2, -0.6), kx=(0.03, 0.0))),
    (3, 53.20, 55.05, "flicker", None, C(s=(1.20, 1.34), cx=(0, 0), cy=(40, 60), r=(-0.8, 0.4), k=(0.02, 0.0))),
]
END_BEATS = 7
SHOTS, t = [], 0.0
for beats, a, b, tr, word, cam in SHOT_LIST:
    SHOTS.append(dict(t=(t, t + beats * BEAT), src=(a, b), tr=tr, word=word, cam=cam))
    t += beats * BEAT
END_T = t
DUR = END_T + END_BEATS * BEAT
NF = int(round(DUR * FPS))
HITS = [s["t"][0] for s in SHOTS if s["word"]][1:] + [END_T]


def clamp(x, a=0.0, b=1.0): return min(max(x, a), b)
def ease(x): x = clamp(x); return x * x * (3 - 2 * x)
def ease_out(x, p=3): return 1 - (1 - clamp(x)) ** p
def ease_in(x, p=3): return clamp(x) ** p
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
    src_t = min(max(src_t, a), b)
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


def weave(t):
    """film gate weave + impact shake"""
    dx = 1.2 * math.sin(t * 7.3) + 0.8 * math.sin(t * 13.1 + 1)
    dy = 1.5 * math.sin(t * 5.1 + 2) + 0.7 * math.sin(t * 17.3)
    for ti in HITS:
        d = t - ti
        if 0 <= d < 0.45:
            a = math.exp(-d * 9); dx += a * 6 * math.sin(d * 85); dy += a * 8 * math.sin(d * 66 + 1)
    return dx, dy


def render_shot(i, t, extra_s=1.0):
    sh = SHOTS[i]; t0, t1 = sh["t"]
    u = (t - t0) / (t1 - t0)
    a, b = sh["src"]
    frame = sample(i, a + (b - a) * u)
    e = ease(u) * 0.5 + u * 0.5
    cam = sh["cam"]
    g = {k: lerp(*cam.get(k, (0, 0)), e) for k in ("cx", "cy", "r", "k", "kx")}
    dx, dy = weave(t)
    q = quad(lerp(*cam["s"], e) * extra_s, g["cx"] + dx, g["cy"] + dy, g["r"], g["k"], g["kx"])
    im = Image.fromarray(frame).transform((W, H), Image.QUAD, [c for p in q for c in p], Image.BICUBIC)
    return np.asarray(im).astype(np.float32) / 255


# ----------------------------------------------------------------- look: noir with selective red
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
RAD = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 * 0.8 + ((yy - H / 2) / (H / 2)) ** 2)
VIGN = (1 - 0.6 * np.clip(RAD - 0.35, 0, 1) ** 1.5)[..., None].astype(np.float32)
GRAIN = [np.random.default_rng(s).normal(0, 1, (H // 2, W // 2)).astype(np.float32) for s in range(6)]


def grade(img):
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    y = r * 0.3 + g * 0.6 + b * 0.1
    y = np.clip((y - 0.06) * 1.18, 0, 1)
    y = y * y * (3 - 2 * y) * 0.55 + y * 0.45            # strong filmic S
    redness = np.clip((r - np.maximum(g, b) - 0.12) * 4.5, 0, 1)
    mono = np.stack([y * 1.0, y * 0.985, y * 0.96], -1)  # faint warm silver tone
    keep = RED * (0.5 + 0.9 * y[..., None]) * 1.2
    return np.clip(mono * (1 - redness[..., None]) + keep * redness[..., None], 0, 1)


def halation(img, k=0.3):
    s = np.asarray(Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((270, 480), Image.BILINEAR)).astype(np.float32) / 255
    hl = np.clip((s.max(2, keepdims=True) - 0.78) / 0.22, 0, 1) ** 2
    bl = Image.fromarray((hl[..., 0] * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(7)).resize((W, H), Image.BILINEAR)
    return img + (np.asarray(bl).astype(np.float32) / 255)[..., None] * k * np.array([1.0, 0.55, 0.45], np.float32)


def frame_for(i, t, extra_s=1.0):
    return halation(grade(render_shot(i, t, extra_s)))


# ----------------------------------------------------------------- chapter word: knockout window + fly-through
_fonts, _wordmask = {}, {}


def font(p, s):
    if (p, s) not in _fonts: _fonts[(p, s)] = ImageFont.truetype(p, s)
    return _fonts[(p, s)]


def word_mask(word):
    """full-frame mask: word stacked one per line, filling ~88% of width"""
    if word not in _wordmask:
        lines = word.split()
        f = font(F_BIG, 400)
        imgs = []
        for ln in lines:
            l, tp, r, bt = f.getbbox(ln)
            im = Image.new("L", (r - l, bt - tp), 0)
            ImageDraw.Draw(im).text((-l, -tp), ln, font=f, fill=255)
            imgs.append(im.resize((int(W * 0.88), int((bt - tp) * W * 0.88 / (r - l))), Image.LANCZOS))
        gap = 40
        total = sum(i.height for i in imgs) + gap * (len(imgs) - 1)
        m = Image.new("L", (W, H), 0)
        y = (H - total) // 2
        for im in imgs:
            m.paste(im, ((W - im.width) // 2, y))
            y += im.height + gap
        _wordmask[word] = m
    return _wordmask[word]


WORD_T = 1.2  # seconds of the knockout phase at the start of a chapter


def chapter_in(i, t):
    """First WORD_T s of a chapter: footage only inside the letters on black; letters grow,
    then the camera flies through a letter into the full frame."""
    sh = SHOTS[i]; d = t - sh["t"][0]
    img = frame_for(i, t)
    m = word_mask(sh["word"])
    grow = lerp(0.92, 1.0, ease_out(d / 0.7))
    fly = ease_in((d - 0.72) / (WORD_T - 0.72), 3)
    sc = grow * (1 + 14 * fly)
    w2, h2 = int(W * sc), int(H * sc)
    mm = m.resize((w2, h2), Image.BILINEAR)
    # fly toward the centre of the word
    mm = mm.crop(((w2 - W) // 2, (h2 - H) // 2, (w2 - W) // 2 + W, (h2 - H) // 2 + H))
    a = np.asarray(mm).astype(np.float32)[..., None] / 255
    a = np.maximum(a, fly ** 1.5)  # by the end of the fly, the frame is fully open
    appear = ease_out(d / 0.35)
    bg = np.zeros_like(img) + 0.02
    out = bg * (1 - a * appear) + img * a * appear
    # thin red keyline around the letters while they're a window
    if fly < 0.5:
        edge = np.asarray(mm.filter(ImageFilter.FIND_EDGES).filter(ImageFilter.MaxFilter(3))).astype(np.float32)[..., None] / 255
        out = out * (1 - edge * 0.8 * (1 - fly * 2)) + RED * edge * 0.8 * (1 - fly * 2) * appear
    return out


def tag(img, t, t0, t1, word):
    """small red tag that stays for the chapter after the fly-through"""
    u = t - t0
    if u < 0 or t > t1: return img
    a = ease_out(u / 0.4) * (1 - ease((t - (t1 - 0.3)) / 0.3))
    f = font(F_TAG, 50)
    trk = 50 * 0.4
    widths = [f.getlength(c) for c in word]
    total = sum(widths) + trk * (len(word) - 1)
    m = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(m)
    x = W / 2 - total / 2
    y = H - 300
    for n, ch in enumerate(word):
        lp = ease_out((u - n * 0.025) / 0.3)
        d.text((x, y + (1 - lp) * 14), ch, font=f, fill=int(255 * lp * a))
        x += widths[n] + trk
    sm = np.asarray(m.resize((W // 4, H // 4)).filter(ImageFilter.GaussianBlur(4)).resize((W, H))).astype(np.float32)[..., None] / 255
    img = img * (1 - 0.55 * np.clip(sm * 2, 0, 1))
    mm = np.asarray(m).astype(np.float32)[..., None] / 255
    img = img * (1 - mm) + mm * np.array([0.97, 0.96, 0.94], np.float32)
    # red rule above
    rl = 46 * ease_out((u - 0.1) / 0.4) * a
    ln = Image.new("L", (W, H), 0)
    if rl > 1:
        ImageDraw.Draw(ln).rectangle([W / 2 - rl, y - 26, W / 2 + rl, y - 21], fill=255)
    l2 = np.asarray(ln).astype(np.float32)[..., None] / 255
    return img * (1 - l2) + RED * l2


# ----------------------------------------------------------------- transitions
TW = {"flicker": 0.14, "card": 0.32, "burn": 0.3, "word": 0.0}


def footage(t):
    idx = max(i for i, s in enumerate(SHOTS) if s["t"][0] <= t + 1e-6)
    t0, t1 = SHOTS[idx]["t"]
    d = t - t0
    if idx + 1 < len(SHOTS):
        tr = SHOTS[idx + 1]["tr"]; h = TW[tr]
        if h and t > t1 - h:
            return trans(tr, idx, idx + 1, t, (t - (t1 - h)) / (2 * h))
        if tr == "word" and t > t1 - 0.18:  # dim out into the black of the next chapter card
            return frame_for(idx, t) * (1 - ease((t - (t1 - 0.18)) / 0.18))
    tr = SHOTS[idx]["tr"]; h = TW[tr]
    if tr == "word" and d < WORD_T:
        return chapter_in(idx, t)
    if h and d < h and idx > 0:
        return trans(tr, idx - 1, idx, t, (d + h) / (2 * h))
    return frame_for(idx, t)


def trans(tr, a, b, t, p):
    p = clamp(p)
    if tr == "flicker":  # projector flicker: alternating exposure frames around the cut
        k = int(p * 8)
        img = frame_for(a, t) if p < 0.5 else frame_for(b, t)
        gain = [1.0, 1.6, 0.4, 2.2, 0.15, 1.8, 0.7, 1.2][min(k, 7)]
        return img * gain + (0.25 if gain > 1.5 else 0)
    if tr == "card":  # B slides in from the right as a 3D card; A recedes and darkens
        q = ease_io(p)
        A = Image.fromarray((np.clip(frame_for(a, t), 0, 1) * 255).astype(np.uint8))
        B = Image.fromarray((np.clip(frame_for(b, t), 0, 1) * 255).astype(np.uint8))
        out = Image.new("RGB", (W, H), (4, 4, 4))
        sa = lerp(1.0, 0.82, q)
        Aw = A.resize((int(W * sa), int(H * sa)), Image.BILINEAR)
        Aw = Image.eval(Aw, lambda v: int(v * lerp(1.0, 0.35, q)))
        out.paste(Aw, (int((W - Aw.width) / 2 - q * 140), (H - Aw.height) // 2))
        # card B with perspective (right edge taller at start)
        k = 0.12 * (1 - q)
        x0 = lerp(W * 1.02, 0, q)
        card = B
        sc = lerp(0.9, 1.0, q)
        cw, ch = int(W * sc), int(H * sc)
        card = card.resize((cw, ch), Image.BILINEAR)
        # fake perspective: squeeze the left edge
        squeeze = int(ch * k)
        card = card.transform((cw, ch), Image.QUAD, [0, -squeeze, 0, ch + squeeze, cw, ch, cw, 0], Image.BILINEAR)
        mask = Image.new("L", (cw, ch), 255).transform((cw, ch), Image.QUAD, [0, -squeeze, 0, ch + squeeze, cw, ch, cw, 0], Image.BILINEAR)
        out.paste(card, (int(x0 + (W - cw) / 2), (H - ch) // 2), mask)
        o = np.asarray(out).astype(np.float32) / 255
        # thin red leading edge
        X = int(x0 + (W - cw) / 2)
        if 0 < X < W - 3 and q < 0.98:
            o[:, X:X + 3] = o[:, X:X + 3] * 0.2 + RED
        return o
    if tr == "burn":  # red light burn rolls across from the top-left and hides the cut
        A, B = frame_for(a, t), frame_for(b, t)
        w = ease((p - 0.35) / 0.3)
        base = A * (1 - w) + B * w
        cx, cy = lerp(-300, W * 0.7, p), lerp(-300, H * 0.45, p)
        dd = np.sqrt((xx - cx) ** 2 + ((yy - cy) * 0.6) ** 2)
        inten = math.sin(math.pi * p) ** 1.2
        burn = np.exp(-(dd / 520) ** 2)[..., None] * inten
        core = np.exp(-(dd / 220) ** 2)[..., None] * inten
        return base * (1 - 0.3 * burn) + burn * RED * 1.4 + core * np.array([1.0, 0.75, 0.6], np.float32) * 0.9
    return frame_for(b, t)


# ----------------------------------------------------------------- end card: knockout logo -> solid
_logo = {}


def logo():
    if not _logo:
        for n in ("bar", "orchid", "spare"):
            _logo[n] = np.asarray(Image.open(os.path.join(LOGO, n + ".png"))).astype(np.float32) / 255
    return _logo


def end_frame(t):
    u = t - END_T
    last = len(SHOTS) - 1
    a, b = SHOTS[last]["src"]
    fr = sample(last, lerp(b - 0.5, b, clamp(u / 4.8)))
    q = quad(lerp(1.34, 1.5, clamp(u / 4.8)), 0, 60, lerp(0.4, -0.6, clamp(u / 4.8)), 0.02, 0)
    im = Image.fromarray(fr).transform((W, H), Image.QUAD, [c for pt in q for c in pt], Image.BICUBIC)
    foot = halation(grade(np.asarray(im).astype(np.float32) / 255))
    L = logo()
    lh, lw = L["bar"].shape
    sc = lerp(1.0, 1.04, ease(u / 4.8)) * 1.08
    tw_, th_ = int(lw * sc), int(lh * sc)
    tw_ = min(tw_, W - 40)
    ox, oy = (W - tw_) // 2, int(H * 0.47) - th_ // 2

    def up(a_):
        return np.asarray(Image.fromarray((np.clip(a_, 0, 1) * 255).astype(np.uint8)).resize((tw_, th_), Image.LANCZOS)).astype(np.float32)[..., None] / 255
    mt = np.clip(up(L["orchid"]) + up(L["spare"]), 0, 1)
    mb = up(L["bar"])
    # phase 1 (0-1.3s): the full frame collapses into the letters (footage only inside them)
    p1 = ease_io(u / 1.1)
    letters = np.zeros((H, W, 1), np.float32)
    letters[oy:oy + th_, ox:ox + tw_] = mt
    full = np.ones_like(letters)
    # grow letters from huge (covering frame) down to final size
    s_big = lerp(9.0, 1.0, p1)
    lim = Image.fromarray((letters[..., 0] * 255).astype(np.uint8))
    if s_big > 1.001:
        w2, h2 = int(W * s_big), int(H * s_big)
        cx_, cy_ = W / 2, oy + th_ * 0.55
        lim = lim.resize((w2, h2), Image.BILINEAR)
        left, top = int(cx_ * s_big - cx_), int(cy_ * s_big - cy_)
        lim = lim.crop((left, top, left + W, top + H))
    win = np.asarray(lim).astype(np.float32)[..., None] / 255
    win = np.maximum(win, (1 - p1) ** 6)
    img = 0.02 + (foot - 0.02) * win
    # phase 2: letters fill to solid white left->right, red bar wipes in
    p2 = ease_io((u - 1.35) / 0.8)
    xs = np.arange(tw_, dtype=np.float32)[None, :, None]
    fill = np.clip((p2 * (tw_ + 80) - xs) / 40, 0, 1)
    reg = img[oy:oy + th_, ox:ox + tw_]
    reg = reg * (1 - mt * fill) + np.array([0.97, 0.97, 0.95], np.float32) * mt * fill
    pb = ease_out((u - 1.2) / 0.5, 4)
    bx = np.where((mb[..., 0] > 0.05).any(0))[0]
    bm = mb.copy()
    if len(bx):
        bm[:, int(bx[0] + (bx[-1] - bx[0] + 2) * pb):] = 0
    gx = xs + np.arange(th_, dtype=np.float32)[:, None, None] * 0.6
    gl = np.exp(-((gx - lerp(-200, tw_ + 200, ease((u - 2.5) / 0.9))) / 40) ** 2) * 0.35
    reg = reg + gl * mt * fill
    reg = reg * (1 - bm) + (RED + gl * 0.5) * bm
    img[oy:oy + th_, ox:ox + tw_] = reg
    ln = Image.new("L", (W, H), 0)
    rl = 300 * ease_out((u - 2.1) / 0.7)
    if rl > 1:
        ImageDraw.Draw(ln).rectangle([W / 2 - rl, oy + th_ + 50, W / 2 + rl, oy + th_ + 51], fill=255)
    l2 = np.asarray(ln).astype(np.float32)[..., None] / 255
    img = img * (1 - l2 * 0.7) + l2 * 0.7 * RED
    return img * (1 - ease((u - (END_BEATS * BEAT - 0.5)) / 0.5))


# ----------------------------------------------------------------- assembly
TAGS = []
for i, s in enumerate(SHOTS):
    if s["word"]:
        nxt = [o["t"][0] for o in SHOTS[i + 1:] if o["word"]]
        TAGS.append((s["t"][0] + WORD_T + 0.05, (nxt[0] if nxt else END_T) - 0.2, s["word"]))


def render_frame(n):
    t = n / FPS
    if t < END_T:
        img = footage(t)
        for t0, t1, w in TAGS:
            img = tag(img, t, t0, t1, w)
        img = img * VIGN
    else:
        img = end_frame(t) * (0.5 + 0.5 * VIGN)
    g = np.asarray(Image.fromarray(((GRAIN[n % 6] * 0.18 + 0.5).clip(0, 1) * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR))
    img = img + (g.astype(np.float32) / 255 - 0.5)[..., None] * 0.09
    img = img * (1 + 0.025 * math.sin(n * 2.7) * math.sin(n * 0.9))  # subtle projector flicker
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
