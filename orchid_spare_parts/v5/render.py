#!/usr/bin/env python3
"""Orchid Spare Parts - spot #4 "Polar Tech" (Shunt for GD packer).

Icy blue-white grade, big kinetic process words that collapse into a corner tag,
a split-screen multi-angle moment, glass-refraction / vertical push / white-flash transitions
locked to a 124 BPM score, 2.5D camera moves, product hero on black and a 3D letter-flip logo.
Human shots excluded. usage: render.py SOURCE.mp4 WORKDIR OUT_SILENT.mp4 LOGO_DIR [preview t,..]
"""
import math, os, subprocess, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SRC, WORK, OUT, LOGO = sys.argv[1:5]
W, H, FPS = 1080, 1920, 30
SW, SH = 720, 1280
BEAT = 60 / 124
ICE = np.array([0.62, 0.86, 1.0], np.float32)
RED = np.array([196, 22, 28], np.float32) / 255
F_BIG = "/usr/share/fonts/opentype/inter/InterDisplay-Bold.otf"
F_TAG = "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf"

C = dict
# (beats, src_a, src_b, transition_in, label, camera[, split_src])
SHOT_LIST = [
    (4, 1.30, 2.20, "fadein", "CAD DESIGN", C(s=(1.42, 1.55), cx=(20, 40), cy=(70, 60), r=(-1.4, 0.4), k=(0.04, 0.0))),
    (4, 2.30, 3.65, "glass", None, C(s=(1.30, 1.45), cx=(0, 20), cy=(20, 0), r=(1.0, -0.6), kx=(0.03, 0.0))),
    (2, 3.80, 4.45, "push", None, C(s=(1.45, 1.55), cx=(40, 50), cy=(-20, -30), r=(0, -0.8))),
    (4, 6.10, 8.10, "flash", "SETUP", C(s=(1.12, 1.28), cx=(0, 0), cy=(40, 80), r=(-0.8, 0.6), k=(0.03, 0.0))),
    (2, 17.45, 18.85, "push", None, C(s=(1.25, 1.15), cx=(0, 0), cy=(60, 60), r=(1.0, -0.4), kx=(0.02, -0.02))),
    (4, 8.30, 9.75, "glass", "CNC MILLING", C(s=(1.15, 1.25), cx=(0, 0), cy=(60, 80), r=(0, 0)), (12.85, 14.30)),
    (2, 9.90, 11.25, "flash", None, C(s=(1.30, 1.15), cx=(0, 0), cy=(40, 60), r=(-1.0, 0.6), k=(0.02, -0.02))),
    (2, 20.50, 21.90, "push", None, C(s=(1.15, 1.30), cx=(0, 0), cy=(0, 40), r=(0.8, -0.6), kx=(-0.03, 0.0))),
    (2, 25.10, 26.40, "glass", "PROFILE MILLING", C(s=(1.20, 1.32), cx=(-20, 0), cy=(40, 60), r=(-0.6, 0.6), k=(0.0, 0.03))),
    (2, 28.15, 29.50, "flash", None, C(s=(1.18, 1.30), cx=(0, 0), cy=(60, 60), r=(1.0, -0.4))),
    (1, 29.65, 30.80, "cut", None, C(s=(1.30, 1.22), cx=(0, 0), cy=(60, 60), r=(0, 0))),
    (2, 32.55, 34.05, "push", None, C(s=(1.15, 1.28), cx=(0, 0), cy=(40, 60), r=(-0.8, 0.6), kx=(0.03, -0.01))),
    (2, 37.25, 38.55, "glass", None, C(s=(1.28, 1.16), cx=(0, 0), cy=(60, 60), r=(0.6, -0.6), k=(0.02, 0.0))),
    (2, 41.80, 43.20, "flash", "FINISHED", C(s=(1.20, 1.36), cx=(0, 0), cy=(60, 80), r=(-0.6, 0.6))),
    (2, 43.30, 44.75, "push", None, C(s=(1.30, 1.42), cx=(20, 0), cy=(120, 140), r=(0.8, -0.4), k=(0.03, 0.0))),
    (4, 44.90, 46.00, "glass", None, C(s=(1.20, 1.38), cx=(0, 10), cy=(60, 50), r=(-2.0, 0.5), k=(0.03, -0.01))),
    (4, 46.10, 47.25, "flash", None, C(s=(1.20, 1.34), cx=(0, 0), cy=(40, 30), r=(1.5, -0.5), kx=(0.03, 0.0))),
]
END_BEATS = 8
SHOTS, t = [], 0.0
for row in SHOT_LIST:
    beats, a, b, tr, lab, cam = row[:6]
    SHOTS.append(dict(t=(t, t + beats * BEAT), src=(a, b), tr=tr, label=lab, cam=cam, split=row[6] if len(row) > 6 else None))
    t += beats * BEAT
END_T = t
DUR = END_T + END_BEATS * BEAT
NF = int(round(DUR * FPS))
HITS = [SHOTS[3]["t"][0], SHOTS[5]["t"][0], SHOTS[8]["t"][0], SHOTS[13]["t"][0], END_T]


def clamp(x, a=0.0, b=1.0): return min(max(x, a), b)
def ease(x): x = clamp(x); return x * x * (3 - 2 * x)
def ease_out(x, p=3): return 1 - (1 - clamp(x)) ** p
def ease_io(x): x = clamp(x); return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2
def back_out(x, s=1.6): x = clamp(x) - 1; return 1 + (s + 1) * x ** 3 + s * x ** 2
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


CLIPS, SPLITS = [], {}


def load_all():
    CLIPS.clear()
    for i, s in enumerate(SHOTS):
        CLIPS.append(decode(*s["src"], f"s{i:02d}"))
        if s["split"]:
            SPLITS[i] = decode(*s["split"], f"s{i:02d}b")


def sample_clip(clip, a, b, src_t):
    arr, start = clip
    src_t = min(max(src_t, a), b)
    f = min(max((src_t - start) * FPS, 0), len(arr) - 1.001)
    i0 = int(f); w = f - i0
    if w < 0.1: return np.asarray(arr[i0])
    if w > 0.9: return np.asarray(arr[i0 + 1])
    return (arr[i0] * (1 - w) + arr[i0 + 1] * w).astype(np.uint8)


def quad(s, cx, cy, r, k, kx, sw=SW, sh=SH):
    for _ in range(50):
        hw, hh = sw / 2 / s, sh / 2 / s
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
        if 0 <= d < 0.4:
            a = math.exp(-d * 10); dx += a * 5 * math.sin(d * 90); dy += a * 7 * math.sin(d * 70 + 1)
    return dx, dy


def cam_at(i, t):
    sh = SHOTS[i]; t0, t1 = sh["t"]
    u = (t - t0) / (t1 - t0)
    e = ease(u) * 0.5 + u * 0.5
    cam = sh["cam"]
    g = {k: lerp(*cam.get(k, (0, 0)), e) for k in ("cx", "cy", "r", "k", "kx")}
    g["s"] = lerp(*cam["s"], e)
    return u, g


def render_shot(i, t, extra_s=1.0):
    sh = SHOTS[i]
    u, g = cam_at(i, t)
    a, b = sh["src"]
    dx, dy = shake(t)
    if sh["split"]:  # split-screen: two angles stacked, panels drift in opposite directions
        out = np.zeros((H, W, 3), np.float32)
        a2, b2 = sh["split"]
        gap = 10
        ph = (H - gap) // 2
        for k, (clip, aa, bb) in enumerate(((CLIPS[i], a, b), (SPLITS[i], a2, b2))):
            fr = sample_clip(clip, aa, bb, aa + (bb - aa) * u)
            drift = (1 if k == 0 else -1) * lerp(-30, 30, ease(u))
            ent = (1 - ease_out((t - sh["t"][0]) / 0.5, 4)) * (W if k == 0 else -W)
            s = 1.05 * extra_s
            # crop a panel-shaped window (W x ph aspect) from the source
            cw = SW / s; chh = cw * ph / W
            cy = SH / 2 + (60 if k == 0 else 40)
            box = (SW / 2 - cw / 2 + drift * 0.3, cy - chh / 2, SW / 2 + cw / 2 + drift * 0.3, cy + chh / 2)
            im = Image.fromarray(fr).transform((W, ph), Image.EXTENT, box, Image.BICUBIC)
            y0 = 0 if k == 0 else ph + gap
            arr = np.asarray(im).astype(np.float32) / 255
            x0 = int(ent)
            if x0 >= 0:
                out[y0:y0 + ph, x0:] = arr[:, :W - x0] if x0 < W else out[y0:y0 + ph, x0:]
            else:
                out[y0:y0 + ph, :W + x0] = arr[:, -x0:]
        out[ph:ph + gap] = 0.97  # white hairline divider
        return out
    frame = sample_clip(CLIPS[i], a, b, a + (b - a) * u)
    q = quad(g["s"] * extra_s, g["cx"] + dx, g["cy"] + dy, g["r"], g["k"], g["kx"])
    im = Image.fromarray(frame).transform((W, H), Image.QUAD, [c for p in q for c in p], Image.BICUBIC)
    return np.asarray(im).astype(np.float32) / 255


# ----------------------------------------------------------------- look
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
RAD = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 * 0.8 + ((yy - H / 2) / (H / 2)) ** 2)
VIGN = (1 - 0.38 * np.clip(RAD - 0.45, 0, 1) ** 1.6)[..., None].astype(np.float32)
GRAIN = [np.random.default_rng(s).normal(0, 1, (H // 2, W // 2)).astype(np.float32) for s in range(5)]


def grade(img):
    """polar: crisp whites, cool steel, saturated machine-blue, gentle filmic contrast"""
    y = (img[..., 0] * 0.2126 + img[..., 1] * 0.7152 + img[..., 2] * 0.0722)[..., None]
    blue = np.clip((img[..., 2:3] - img[..., 0:1] - 0.15) * 3, 0, 1)
    img = y + (img - y) * (0.7 + 0.5 * blue)
    img = img + (img - 0.5) * 0.14
    img = img * img * (3 - 2 * img) * 0.3 + img * 0.7
    img = img + (1 - y) ** 2 * np.array([-0.03, 0.0, 0.035], np.float32) + y ** 3 * np.array([-0.01, 0.01, 0.025], np.float32)
    return np.clip(img, 0, 1)


def halation(img, k=0.28):
    s = np.asarray(Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((270, 480), Image.BILINEAR)).astype(np.float32) / 255
    hl = np.clip((s.max(2, keepdims=True) - 0.8) / 0.2, 0, 1) ** 2 * ICE
    bl = Image.fromarray((hl * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(8)).resize((W, H), Image.BILINEAR)
    return img + np.asarray(bl).astype(np.float32) / 255 * k


def frame_for(i, t, extra_s=1.0):
    return halation(grade(render_shot(i, t, extra_s)))


def vblur(img, L):
    L = int(L)
    if L < 2: return img
    p = np.pad(img, ((L, L), (0, 0), (0, 0)), mode="edge")
    c = np.cumsum(p, axis=0, dtype=np.float32)
    return (c[L + L // 2:L + L // 2 + H] - c[L // 2:L // 2 + H]) / L


# ----------------------------------------------------------------- transitions
TW = {"glass": 0.24, "push": 0.2, "flash": 0.12, "cut": 0.0, "fadein": 0.0}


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
    if tr == "fadein":
        img = img * ease(d / 0.7) + (1 - ease(d / 0.7)) * 0.0
    if tr == "cut" and d < 0.15:
        img = frame_for(idx, t, 1 + 0.06 * (1 - d / 0.15) ** 2)
    return img


def trans(tr, a, b, t, p):
    p = clamp(p)
    if tr == "flash":
        img = frame_for(a, t) if p < 0.5 else frame_for(b, t, 1 + 0.05 * (1 - p) ** 2)
        f = math.exp(-((p - 0.5) / 0.18) ** 2)
        return img * (1 - 0.6 * f) + f * (0.9 * ICE * 0.25 + 0.95)
    if tr == "push":  # vertical push: A leaves upward, B arrives from below, speed-blurred
        q = ease_io(p)
        off = int(q * H)
        A, B = frame_for(a, t), frame_for(b, t)
        out = np.empty_like(A)
        out[:H - off] = A[off:]
        out[H - off:] = B[:off]
        v = math.sin(math.pi * p)
        return vblur(out, 160 * v)
    if tr == "glass":  # a thick glass bar sweeps left->right refracting; B revealed behind it
        A, B = frame_for(a, t), frame_for(b, t)
        q = ease_io(p)
        bx = lerp(-260, W + 260, q)
        bw = 230
        x = xx - bx
        inside = np.clip(1 - np.abs(x) / bw, 0, 1)
        newm = np.clip((bx - xx) / 6, 0, 1)[..., None]
        base = A * (1 - newm) + B * newm
        # refraction: sample shifted columns inside the bar (lens-like displacement)
        disp = (np.sin(np.clip(x / bw, -1, 1) * math.pi) * 70 * inside).astype(np.int32)
        cols = np.clip(np.arange(W)[None, :] + disp, 0, W - 1)
        rows = np.arange(H)[:, None]
        refr = base[rows, cols]
        m = (inside > 0)[..., None]
        out = np.where(m, refr, base)
        edge = (np.exp(-((np.abs(x) - bw) / 3) ** 2) * 0.6 + inside ** 2 * 0.12)[..., None]
        return out * (1 - 0.06 * inside[..., None]) + edge * ICE
    return frame_for(b, t)


# ----------------------------------------------------------------- kinetic labels
_fonts, _words = {}, {}


def font(p, s):
    if (p, s) not in _fonts: _fonts[(p, s)] = ImageFont.truetype(p, s)
    return _fonts[(p, s)]


def word_img(w):
    if w not in _words:
        f = font(F_BIG, 210)
        l, tp, r, bt = f.getbbox(w)
        im = Image.new("L", (r - l + 20, bt - tp + 20), 0)
        ImageDraw.Draw(im).text((10 - l, 10 - tp), w, font=f, fill=255)
        _words[w] = im
    return _words[w]


def label(img, t, t0, t1, text):
    """Big kinetic word(s) centre-screen -> collapse into a corner tag that rides the chapter."""
    u = t - t0
    if u < 0 or t > t1: return img
    words = text.split()
    big_h = 150
    # big layout: words stacked, centred
    imgs = [word_img(w) for w in words]
    maxw = max(i.width for i in imgs)
    big_scale = min(1.0, 940 / maxw)
    stack_h = sum(i.height * big_scale for i in imgs) - 20 * len(imgs) * big_scale
    y = H * 0.44 - stack_h / 2
    big_pos = []
    for im in imgs:
        big_pos.append((W / 2 - im.width * big_scale / 2, y, big_scale))
        y += (im.height - 24) * big_scale
    # tag layout: one line bottom-left
    tag_scale = 0.22
    x = 92
    tag_pos = []
    for im in imgs:
        tag_pos.append((x, H - 330, tag_scale))
        x += im.width * tag_scale + 16
    m = Image.new("L", (W, H), 0)
    collapse = ease_io((u - 0.75) / 0.45)
    out_p = ease((t - (t1 - 0.3)) / 0.3)
    for n, im in enumerate(imgs):
        appear = back_out((u - n * 0.12) / 0.45, 1.3)
        a_ = clamp((u - n * 0.12) / 0.2)
        if a_ <= 0: continue
        bx, by, bs = big_pos[n]
        tx, ty, ts = tag_pos[n]
        s = lerp(bs * lerp(1.35, 1.0, appear), ts, collapse)
        px = lerp(bx + im.width * (bs - bs * lerp(1.35, 1.0, appear)) / 2, tx, collapse)
        py = lerp(by + (1 - appear) * 40, ty, collapse)
        sw, sh_ = max(int(im.width * s), 1), max(int(im.height * s), 1)
        w_ = im.resize((sw, sh_), Image.BILINEAR)
        if collapse < 0.05 and appear < 0.6:
            w_ = w_.filter(ImageFilter.GaussianBlur((0.6 - appear) * 12))
        w_ = w_.point(lambda v: int(v * a_ * (1 - out_p)))
        # wipe-out: tag erased left->right at the end of the chapter
        if out_p > 0:
            arr = np.asarray(w_).copy()
            cut = int(arr.shape[1] * out_p)
            arr[:, :cut] = 0
            w_ = Image.fromarray(arr)
        m.paste(w_, (int(px), int(py)), w_)
    # legibility shadow, then white type
    sm = np.asarray(m.resize((W // 4, H // 4)).filter(ImageFilter.GaussianBlur(5)).resize((W, H))).astype(np.float32)[..., None] / 255
    img = img * (1 - 0.45 * np.clip(sm * 2, 0, 1))
    mm = np.asarray(m).astype(np.float32)[..., None] / 255
    img = img * (1 - mm) + mm * np.array([1, 1, 1], np.float32)
    # icy accent line next to the tag once it has landed
    if collapse > 0.6:
        la = ease((collapse - 0.6) / 0.4) * (1 - out_p)
        ln = Image.new("L", (W, H), 0)
        ImageDraw.Draw(ln).rectangle([92, H - 352, 92 + int(70 * la), H - 346], fill=255)
        l2 = np.asarray(ln).astype(np.float32)[..., None] / 255
        img = img * (1 - l2) + l2 * ICE
    return img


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
            if b - a > 1: segs.append((s0, a + 1)); s0 = b
        segs.append((s0, cols[-1] + 1))
        _logo["letters"] = segs
    return _logo


def end_frame(t):
    u = t - END_T
    last = len(SHOTS) - 1
    a, b = SHOTS[last]["src"]
    # product keeps floating on black, moving up to make room for the mark
    fr = sample_clip(CLIPS[last], a, b, lerp(b - 0.35, b, clamp(u / 3.9)))
    p = ease_io(u / 1.0)
    s = lerp(1.34, 1.15, p)
    q = quad(s, 0, lerp(30, 230, p), lerp(-0.5, 0.6, clamp(u / 3.9)), lerp(0.0, 0.02, p), 0)
    im = Image.fromarray(fr).transform((W, H), Image.QUAD, [c for pt in q for c in pt], Image.BICUBIC)
    img = halation(grade(np.asarray(im).astype(np.float32) / 255))
    img = img * (1 - 0.9 * np.clip((yy[..., None] - H * 0.58) / (H * 0.12), 0, 1) * p)  # fade product bottom into black
    L = logo()
    lh, lw = L["bar"].shape
    sc = lerp(0.9, 0.94, ease(u / 3.9))
    tw_, th_ = int(lw * sc), int(lh * sc)
    ox, oy = (W - tw_) // 2, int(H * 0.73) - th_ // 2
    # red bar grows from centre
    bar = L["bar"].copy()
    bx = np.where((bar > 0.05).any(0))[0]
    pb = ease_out((u - 0.7) / 0.5, 4)
    mid, half = (bx[0] + bx[-1]) / 2, (bx[-1] - bx[0]) / 2 + 1
    cols = np.arange(lw)
    bar[:, np.abs(cols - mid) > half * pb] = 0
    # ORCHID letters flip in (vertical squash about their centre line, staggered)
    orc = np.zeros_like(L["orchid"])
    rows = np.where((L["orchid"] > 0.1).any(1))[0]
    cyl = (rows[0] + rows[-1]) / 2
    for n, (a_, b_) in enumerate(L["letters"]):
        q_ = back_out((u - 0.9 - n * 0.07) / 0.45, 1.2)
        if q_ <= 0: continue
        col = Image.fromarray((L["orchid"][:, a_:b_] * 255).astype(np.uint8))
        hgt = max(1, int(lh * abs(q_)))
        sq = col.resize((b_ - a_, hgt), Image.BILINEAR)
        canvas = Image.new("L", (b_ - a_, lh), 0)
        canvas.paste(sq, (0, int(cyl - cyl * hgt / lh)))
        orc[:, a_:b_] = np.asarray(canvas).astype(np.float32) / 255 * clamp(q_ * 1.5)
    spr = L["spare"] * ease((u - 1.6) / 0.5)
    sx = int((1 - ease_out((u - 1.6) / 0.5)) * -40)
    spr = np.roll(spr, sx, axis=1)

    def up(a_):
        return np.asarray(Image.fromarray((np.clip(a_, 0, 1) * 255).astype(np.uint8)).resize((tw_, th_), Image.LANCZOS)).astype(np.float32)[..., None] / 255
    mb, mt = up(bar), np.clip(up(orc) + up(spr), 0, 1)
    gx = np.arange(tw_, dtype=np.float32)[None, :, None] + np.arange(th_, dtype=np.float32)[:, None, None] * 0.6
    gl = np.exp(-((gx - lerp(-200, tw_ + 200, ease((u - 2.3) / 0.9))) / 40) ** 2) * 0.45
    reg = img[oy:oy + th_, ox:ox + tw_]
    reg = reg * (1 - mt) + (np.array([0.97, 0.98, 1.0], np.float32) + gl * ICE) * mt
    reg = reg * (1 - mb) + (RED + gl * 0.5) * mb
    img[oy:oy + th_, ox:ox + tw_] = reg
    # icy hairline under the mark
    ln = Image.new("L", (W, H), 0)
    rl = 330 * ease_out((u - 1.9) / 0.7)
    if rl > 1:
        ImageDraw.Draw(ln).rectangle([W / 2 - rl, oy + th_ + 46, W / 2 + rl, oy + th_ + 47], fill=255)
    l2 = np.asarray(ln).astype(np.float32)[..., None] / 255
    img = img * (1 - l2 * 0.8) + l2 * 0.8 * ICE
    img = img + 0.8 * math.exp(-(u / 0.07) ** 2)
    return img * (1 - ease((u - (END_BEATS * BEAT - 0.45)) / 0.45))


# ----------------------------------------------------------------- assembly
LABELS = []
for i, s in enumerate(SHOTS):
    if s["label"]:
        nxt = [o["t"][0] for o in SHOTS[i + 1:] if o["label"]]
        LABELS.append((s["t"][0] + 0.12, (nxt[0] if nxt else END_T) - 0.12, s["label"]))


def render_frame(n):
    t = n / FPS
    if t < END_T:
        img = footage(t)
        for t0, t1, lab in LABELS:
            img = label(img, t, t0, t1, lab)
        img = img * VIGN
    else:
        img = end_frame(t) * (0.6 + 0.4 * VIGN)
    g = np.asarray(Image.fromarray(((GRAIN[n % 5] * 0.16 + 0.5).clip(0, 1) * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR))
    img = img + (g.astype(np.float32) / 255 - 0.5)[..., None] * 0.04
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
