"""Render picture for v4 "BLUEPRINT".  usage: python3 render_video.py FRAMES_DIR OUT.mp4 [--frames a,b]"""
import math
import os
import subprocess
import sys
from functools import lru_cache
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import edit as E

W, H, FPS = E.W, E.H, E.FPS
SW, SH = 720, 1280
NSRC = 1272
NFRAMES = int(round(E.TOTAL * FPS))
CYAN = np.array(E.CYAN, np.float32)
NAVY = np.array(E.NAVY, np.float32)
WHITE = np.array([0.97, 0.98, 1.0], np.float32)
F_BRAND = "/usr/share/fonts/opentype/inter/InterDisplay-SemiBold.otf"
F_THIN = "/usr/share/fonts/opentype/inter/InterDisplay-Light.otf"
F_MONO = "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf"
F_MONO_B = "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-ExtraBold.ttf"
FRAMES_DIR = None
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def lerp(a, b, t):
    return a + (b - a) * t


def prog(t, a, b):
    return clamp((t - a) / (b - a))


def eo(t):
    t = clamp(t)
    return 1.0 if t >= 1 else 1 - 2 ** (-10 * t)


def eio(t):
    t = clamp(t)
    return 0.5 - 0.5 * math.cos(math.pi * t)


def eoc(t):
    t = clamp(t)
    return 1 - (1 - t) ** 3


def ei3(t):
    t = clamp(t)
    return t ** 3


# ------------------------------------------------------------ source / camera

@lru_cache(maxsize=40)
def load_src(i):
    i = int(max(0, min(NSRC - 1, i)))
    return np.asarray(Image.open(os.path.join(FRAMES_DIR, f"{i:05d}.jpg")).convert("RGB"))


def src_frame(t):
    f = t * FPS
    i0 = math.floor(f)
    a = f - i0
    if a < 0.1:
        return load_src(i0).astype(np.float32) / 255
    if a > 0.9:
        return load_src(i0 + 1).astype(np.float32) / 255
    return (load_src(i0) * (1 - a) + load_src(i0 + 1) * a).astype(np.float32) / 255


def cam_matrix(cx, cy, z, r, yaw, pitch, dx=0.0, dy=0.0):
    s0 = W / SW
    T_src = np.array([[1, 0, -cx * SW], [0, 1, -cy * SH], [0, 0, 1]], np.float64)
    S = np.diag([s0 * z, s0 * z, 1.0])
    c, s = math.cos(math.radians(r)), math.sin(math.radians(r))
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    P = np.array([[1, 0, 0], [0, 1, 0], [yaw, pitch, 1]])
    T_out = np.array([[1, 0, W / 2 + dx], [0, 1, H / 2 + dy], [0, 0, 1]])
    return T_out @ P @ R @ S @ T_src


def covers(M):
    Mi = np.linalg.inv(M)
    for X, Y in ((0, 0), (W, 0), (0, H), (W, H)):
        p = Mi @ np.array([X, Y, 1.0])
        sx, sy = p[0] / p[2], p[1] / p[2]
        if sx < 0 or sy < 0 or sx > SW - 1 or sy > SH - 1:
            return False
    return True


def cam_at(cam, u):
    e = eio(u) * 0.6 + u * 0.4
    g = lambda k, d0: lerp(cam.get(k, (d0, d0))[0], cam.get(k, (d0, d0))[1], e)
    c = cam.get("c", (0.5, 0.5))
    return dict(cx=c[0], cy=c[1], z=g("z", 1.0), r=g("r", 0.0), yaw=g("yaw", 0.0), pitch=g("pitch", 0.0))


_fix = {}


def zoom_fix(i, cam):
    if i in _fix:
        return _fix[i]
    need = 1.0
    for u in np.linspace(-0.1, 1.1, 13):
        p = cam_at(cam, u)
        m = 1.0
        while not covers(cam_matrix(p["cx"], p["cy"], p["z"] * m, p["r"], p["yaw"], p["pitch"])) and m < 2.5:
            m *= 1.01
        need = max(need, m)
    _fix[i] = need * 1.03
    return _fix[i]


def warp(img, p, fix, extra_z=1.0, dx=0.0, dy=0.0):
    M = cam_matrix(p["cx"], p["cy"], p["z"] * fix * extra_z, p["r"], p["yaw"], p["pitch"], dx, dy)
    Mi = np.linalg.inv(M)
    Mi = Mi / Mi[2, 2]
    pil = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    out = pil.transform((W, H), Image.PERSPECTIVE, tuple(Mi.flatten()[:8]), resample=Image.BICUBIC)
    out = out.filter(ImageFilter.UnsharpMask(radius=2.0, percent=65, threshold=2))
    return np.asarray(out, np.float32) / 255.0


# ------------------------------------------------------------ look: clean bright natural

_rad = np.sqrt(((XX - W / 2) / (W * 0.62)) ** 2 + ((YY - H / 2) / (H * 0.62)) ** 2)
VIGNETTE = np.clip(1.0 - 0.3 * np.clip(_rad - 0.4, 0, None) ** 1.6, 0.4, 1.0)[..., None].astype(np.float32)
del _rad
_rng = np.random.default_rng(12)
GRAIN = [_rng.standard_normal((H // 2, W // 2)).astype(np.float32) for _ in range(6)]


def grade(x):
    x = np.clip(x, 0, 1)
    # crisp, airy commercial look: lifted mids, clean whites, rich (not neon) machine green, warm tobacco
    x = x ** 0.97
    sm = x * x * (3 - 2 * x)
    x = x + (sm - x) * 0.32
    lum = x[..., 0:1] * 0.2126 + x[..., 1:2] * 0.7152 + x[..., 2:3] * 0.0722
    x = lum + (x - lum) * 1.08
    x = x + (1 - lum) ** 3 * np.array([-0.01, 0.0, 0.025], np.float32)   # cool clean shadows
    x = x * np.array([1.0, 0.995, 0.985], np.float32)
    x = np.clip(x, 0, 1)
    x = np.minimum(x, 0.965 + (x - 0.965) * 0.4)  # highlight shoulder
    s = Image.fromarray((x * 255).astype(np.uint8)).resize((W // 4, H // 4), Image.BILINEAR)
    sa = np.asarray(s, np.float32) / 255.0
    hi = np.clip((sa.mean(2, keepdims=True) - 0.78) / 0.22, 0, 1) * sa
    hb = Image.fromarray((hi * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(10)).resize((W, H), Image.BILINEAR)
    x = x + np.asarray(hb, np.float32) / 255.0 * 0.12
    return np.clip(x * VIGNETTE, 0, 1)


def add_grain(img, fi):
    g = np.roll(GRAIN[fi % 6], (fi * 29) % (H // 2), axis=0)
    g = np.asarray(Image.fromarray(g).resize((W, H), Image.BILINEAR))[..., None]
    return np.clip(img + g * 0.014, 0, 1)


def blur(img, r):
    if r < 0.3:
        return img
    p = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    return np.asarray(p.filter(ImageFilter.GaussianBlur(r)), np.float32) / 255.0


# ------------------------------------------------------------ blueprint pieces

def grid_alpha(off=0.0):
    minor = ((np.mod(XX + off, 27) < 1) | (np.mod(YY + off * 0.5, 27) < 1)).astype(np.float32) * 0.18
    major = ((np.mod(XX + off, 135) < 1.6) | (np.mod(YY + off * 0.5, 135) < 1.6)).astype(np.float32) * 0.42
    return np.maximum(minor, major)[..., None]


GRID = None


def edges(img):
    """Glowing technical line drawing from the footage."""
    g = img.mean(2)
    small = Image.fromarray((g * 255).astype(np.uint8)).resize((W // 2, H // 2), Image.BILINEAR)
    small = small.filter(ImageFilter.GaussianBlur(1.0))
    a = np.asarray(small, np.float32) / 255
    gx = np.zeros_like(a)
    gy = np.zeros_like(a)
    gx[:, 1:-1] = a[:, 2:] - a[:, :-2]
    gy[1:-1] = a[2:] - a[:-2]
    mag = np.sqrt(gx ** 2 + gy ** 2)
    mag = np.clip((mag - 0.035) / 0.12, 0, 1)
    e = Image.fromarray((mag * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)
    core = np.asarray(e, np.float32)[..., None] / 255
    glow = np.asarray(e.filter(ImageFilter.GaussianBlur(6)), np.float32)[..., None] / 255
    return core, glow


def blueprint_of(img, gq=1.0):
    core, glow = edges(img)
    bp = NAVY + GRID * 0.35 * gq * CYAN
    bp = bp + glow * 0.9 * CYAN + core * (0.6 * CYAN + 0.5 * WHITE)
    return np.clip(bp, 0, 1)


def rulers(img, t, a=0.4):
    """Tick rulers along the left and bottom edges that slide with time."""
    m = np.zeros((H, W, 1), np.float32)
    off = (t * 60) % 27
    for k in range(-1, H // 27 + 2):
        y = int(k * 27 + off)
        if 0 <= y < H:
            ln = 26 if k % 5 == 0 else 12
            m[y:y + 2, 34:34 + ln] = 1
    for k in range(-1, W // 27 + 2):
        x = int(k * 27 - off)
        if 0 <= x < W:
            ln = 26 if k % 5 == 0 else 12
            m[H - 34 - ln:H - 34, x:x + 2] = 1
    m[0:H, 34:36] = np.maximum(m[0:H, 34:36], 0.6)
    m[H - 36:H - 34, :] = np.maximum(m[H - 36:H - 34, :], 0.6)
    return img * (1 - m * a) + CYAN * m * a


# ------------------------------------------------------------ text

@lru_cache(maxsize=16)
def font(path, size):
    return ImageFont.truetype(path, size)


def comp(img, a, col):
    return img * (1 - a) + col * a


GLYPHS = "ABCDEFGHJKLMNPRSTUVWXYZ0123456789#/%+<>"


def scramble(text, q, seed):
    """Decode effect: characters resolve left to right as q goes 0 -> 1."""
    rng = np.random.default_rng(seed)
    out = []
    n = len(text)
    for i, ch in enumerate(text):
        if ch == " ":
            out.append(" ")
            continue
        st = 0.7 * i / n
        if q >= st + 0.3:
            out.append(ch)
        elif q >= st:
            out.append(GLYPHS[int(rng.integers(len(GLYPHS)))])
        else:
            out.append(" ")
    return "".join(out)


def text_alpha(text, path, size, x, yb, tracking=0, anchor="ls"):
    L = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(L)
    f = font(path, size)
    if tracking == 0:
        d.text((x, yb), text, font=f, fill=255, anchor=anchor)
        w = f.getlength(text)
    else:
        adv = [f.getlength(c) for c in text]
        w = sum(adv) + tracking * (len(text) - 1)
        cx = x - w / 2 if anchor[0] == "m" else x
        for c, a in zip(text, adv):
            d.text((cx, yb), c, font=f, fill=255, anchor="l" + anchor[1])
            cx += a + tracking
    return np.asarray(L, np.float32)[..., None] / 255, w


def callout(img, g):
    """Label: target ring on the machine + elbow leader line + decoded mono text."""
    for b0, b1, text, (tx, ty) in E.LABELS:
        t0, t1 = b0 * E.BEAT + 0.3, b1 * E.BEAT - 0.25
        if not (t0 <= g < t1 + 0.3):
            continue
        t = g - t0
        out = prog(g, t1 - 0.1, t1 + 0.25)
        vis = 1 - eio(out)
        px, py = tx * W, ty * H
        a = np.zeros((H, W, 1), np.float32)
        # target ring + crosshair
        r = lerp(70, 34, eo(prog(t, 0.0, 0.4)))
        d = np.sqrt((XX - px) ** 2 + (YY - py) ** 2)[..., None]
        ring = np.clip(1 - np.abs(d - r) / 1.6, 0, 1) * eo(prog(t, 0.0, 0.25))
        dot = (d < 6).astype(np.float32) * eo(prog(t, 0.1, 0.3))
        a = np.maximum(a, ring + dot)
        # leader: diagonal to elbow, then horizontal under the label
        lx0, ly0 = px - r * 0.7, py + r * 0.7
        ex, ey = 120, H * 0.80 - 60
        q1 = eo(prog(t, 0.15, 0.45))
        q2 = eo(prog(t, 0.35, 0.7))
        L = Image.new("L", (W, H), 0)
        dr = ImageDraw.Draw(L)
        mx, my = lerp(lx0, ex + 300, q1), lerp(ly0, ey, q1)
        dr.line([(lx0, ly0), (mx, my)], fill=255, width=3)
        if q2 > 0:
            dr.line([(ex + 300, ey), (lerp(ex + 300, ex - 40, q2), ey)], fill=255, width=3)
        a = np.maximum(a, np.asarray(L, np.float32)[..., None] / 255)
        # decoded label
        s = scramble(text, prog(t, 0.45, 1.05), int(g * 30))
        size = 74 if len(text) <= 12 else 62
        ta, w = text_alpha(s, F_MONO_B, size, ex - 40, ey - 22)
        # translucent navy plate behind the text for legibility
        plate = np.zeros((H, W, 1), np.float32)
        pw = (w + 40) * eo(prog(t, 0.4, 0.75))
        plate[int(ey - 22 - size * 0.95):int(ey - 6), int(ex - 56):int(ex - 56 + pw)] = 1
        img = comp(img, plate * 0.55 * vis, NAVY)
        img = comp(img, a * 0.95 * vis, CYAN)
        img = comp(img, ta * vis, WHITE)
    return img


# ------------------------------------------------------------ shots

def src_time(sh, tl):
    span = sh["e"] - sh["s"] - 1.0 / FPS
    d = sh["d"]
    if span >= d:
        st = sh["s"] + (span - d) / 2
        return min(max(st + tl, sh["s"]), sh["e"] - 1.0 / FPS)
    return min(sh["s"] + clamp(tl / d, 0, 1.0) * span, sh["e"] - 1.0 / FPS)


def footage(sh, tl, extra_z=1.0, dx=0.0, dy=0.0):
    u = tl / sh["d"]
    p = cam_at(sh["cam"], clamp(u, -0.1, 1.1))
    t = min(max(src_time(sh, tl), 0), (NSRC - 1) / FPS)
    return grade(warp(src_frame(t), p, zoom_fix(sh["i"], sh["cam"]), extra_z, dx, dy))


def shot_img(sh, tl):
    k = tl * FPS
    ez, dx, dy = 1.0, 0.0, 0.0
    if sh["tin"] == "cut" and k < 6:
        a = (1 - k / 6) ** 2
        ez = 1 + 0.05 * a
        dx, dy = 12 * a * math.sin(k * 2.4), 9 * a * math.cos(k * 3.0)
    return footage(sh, tl, ez, dx, dy)


def intro(sh, tl):
    lock = E.TITLE_LOCK
    bg = blur(footage(sh, tl), lerp(10, 4, prog(tl, 0, 3)))
    core, glow = edges(blur(bg, 5))
    bp = NAVY + GRID * 0.35 * CYAN + (glow * 0.35 + core * 0.18) * CYAN
    # blueprint first, footage bleeds in under the title
    mix = 0.22 * eio(prog(tl, 1.5, 3.5))
    img = bp * (1 - mix) + bg * 0.4 * mix
    img = img * eio(prog(tl, 0.0, 0.5))
    hit = math.exp(-max(0, tl - lock) * 5) if tl >= lock else 0
    # construction lines
    yb = H * 0.47
    gl = np.zeros((H, W, 1), np.float32)
    for yy, st in ((yb, 0.2), (yb - 118, 0.3), (yb + 150, 0.4)):
        q = eo(prog(tl, st, st + 0.8))
        gl[int(yy):int(yy) + 2, 0:int(W * q)] = 1
    for xx, st in ((90, 0.35), (W - 90, 0.45)):
        q = eo(prog(tl, st, st + 0.8))
        gl[0:int(H * q), int(xx):int(xx) + 2] = 1
    img = comp(img, gl * 0.45 * (1 - 0.6 * prog(tl, lock, lock + 1)), CYAN)
    # brand: outline drawn by a wipe, filled on the lock
    f = font(F_BRAND, 132)
    L1 = Image.new("L", (W, H), 0)
    L2 = Image.new("L", (W, H), 0)
    d1, d2 = ImageDraw.Draw(L1), ImageDraw.Draw(L2)
    d1.text((W / 2, yb), "GENERAL", font=f, fill=255, anchor="ms", stroke_width=3, stroke_fill=255)
    d2.text((W / 2, yb), "GENERAL", font=f, fill=255, anchor="ms")
    d1.text((W / 2, yb + 150), "TOBACCO", font=f, fill=255, anchor="ms", stroke_width=3, stroke_fill=255)
    d2.text((W / 2, yb + 150), "TOBACCO", font=f, fill=255, anchor="ms")
    outer = np.asarray(L1, np.float32)[..., None] / 255
    inner = np.asarray(L2, np.float32)[..., None] / 255
    line = np.clip(outer - inner, 0, 1)
    wipe = np.clip((lerp(-50, W + 50, eio(prog(tl, 0.5, lock))) - XX) / 30, 0, 1)[..., None]
    fill = eoc(prog(tl, lock - 0.1, lock + 0.25))
    img = comp(img, line * wipe * 0.95, CYAN)
    img = comp(img, inner * fill, WHITE)
    img = img + hit * 0.12 * CYAN
    ka, _ = text_alpha(scramble("KARACHI", prog(tl, lock + 0.1, lock + 0.8), int(tl * 30)), F_MONO, 40,
                       W / 2, yb + 250, tracking=20, anchor="ms")
    img = comp(img, ka * 0.9, CYAN)
    # exit: blueprint lines take over
    return np.clip(img, 0, 1)


def outro(sh, tl):
    g = sh["t0"] + tl
    hit = E.LOGO_HIT
    ft = footage(sh, tl)
    dq = eio(prog(tl, 0.5, 1.4))
    bp = blueprint_of(blur(ft, 1.5), dq)
    img = ft * (1 - dq) + (bp * 0.75 + ft * 0.08) * dq
    yb = H * 0.46
    hq = math.exp(-max(0, g - hit) * 4.5) if g >= hit else 0
    # dimension line with arrows across the brand width
    f = font(F_BRAND, 150)
    bw = max(f.getlength("GENERAL"), f.getlength("TOBACCO"))
    x0, x1 = W / 2 - bw / 2, W / 2 + bw / 2
    dl = np.zeros((H, W, 1), np.float32)
    q = eo(prog(g, hit - 1.3, hit - 0.5))
    yd = yb - 170
    cx = W / 2
    dl[int(yd):int(yd) + 2, int(lerp(cx, x0, q)):int(lerp(cx, x1, q))] = 1
    for xe in (x0, x1):
        if q > 0.95:
            dl[int(yd - 18):int(yd + 20), int(xe):int(xe) + 2] = 1
    img = comp(img, dl * 0.8, CYAN)
    L1 = Image.new("L", (W, H), 0)
    L2 = Image.new("L", (W, H), 0)
    for d, sw in ((ImageDraw.Draw(L1), 3), (ImageDraw.Draw(L2), 0)):
        d.text((W / 2, yb), "GENERAL", font=f, fill=255, anchor="ms", stroke_width=sw, stroke_fill=255)
        d.text((W / 2, yb + 165), "TOBACCO", font=f, fill=255, anchor="ms", stroke_width=sw, stroke_fill=255)
    outer = np.asarray(L1, np.float32)[..., None] / 255
    inner = np.asarray(L2, np.float32)[..., None] / 255
    line = np.clip(outer - inner, 0, 1)
    wipe = np.clip((YY - lerp(yb + 220, yb - 160, eio(prog(g, hit - 1.2, hit - 0.2)))) / 30, 0, 1)[..., None]
    fill = eoc(prog(g, hit - 0.12, hit + 0.2))
    img = comp(img, line * (1 - wipe) * 0.95, CYAN)
    shadow = np.asarray(Image.fromarray((inner[..., 0] * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(18)), np.float32)[..., None] / 255
    img = img * (1 - shadow * 0.5 * fill)
    img = comp(img, inner * fill, WHITE)
    img = img + hq * 0.14 * CYAN
    ka, _ = text_alpha(scramble("KARACHI", prog(g, hit + 0.15, hit + 0.9), int(g * 30)), F_MONO, 44,
                       W / 2, yb + 270, tracking=24, anchor="ms")
    img = comp(img, ka * 0.92, CYAN)
    # scan line sweeping over the finished logo
    sy = lerp(yb - 250, yb + 330, prog(g, hit + 0.6, hit + 1.5))
    band = np.exp(-((YY - sy) / 8.0) ** 2)[..., None] * (prog(g, hit + 0.6, hit + 0.7) - prog(g, hit + 1.4, hit + 1.5))
    img = np.clip(img + band * 0.5 * CYAN, 0, 1)
    fade = 1 - eio(prog(g, E.TOTAL - 0.9, E.TOTAL - 0.05))
    return np.clip(img * fade, 0, 1)


def core(idx, tl):
    sh = E.SHOTS[idx]
    if sh["intro"]:
        return intro(sh, tl)
    if sh["outro"]:
        return outro(sh, tl)
    return shot_img(sh, tl)


# ------------------------------------------------------------ transitions

TDUR = {"lineart": 9, "scan": 12, "slide": 11, "cut": 0}
PRE = {"lineart": 7}  # frames of the outgoing shot that already turn into line-art


def transition(kind, A, B, k):
    n = TDUR[kind]
    q = prog(k, 0, n)
    if kind == "lineart":
        e = eio(q)
        bp = blueprint_of(B, 1.0)
        return np.clip(bp * (1 - e) + B * e + np.sin(math.pi * e) * 0.05 * CYAN, 0, 1)
    if kind == "scan":
        sy = lerp(-20, H + 20, eio(q))
        m = (YY < sy)[..., None].astype(np.float32)
        band = np.exp(-((YY - sy) / 10.0) ** 2)[..., None]
        glow = np.exp(-((YY - sy) / 90.0) ** 2)[..., None]
        out = A * (1 - m) + B * m
        # just above the line the new shot is still a drawing
        bpm = np.clip(1 - (sy - YY) / 220, 0, 1)[..., None] * m
        out = out * (1 - bpm * 0.7) + blueprint_of(B, 0.5) * bpm * 0.7 if k % 1 == 0 else out
        return np.clip(out + band * 0.9 * WHITE + glow * 0.25 * CYAN, 0, 1)
    if kind == "slide":
        e = eio(q)
        off = int((1 - e) * H)
        out = A.copy()
        half = W // 2
        # left half of B drops from above, right half rises from below
        if off < H:
            out[: H - off, :half] = B[off:, :half]
            out[off:, half:] = B[: H - off, half:]
        seam = np.zeros((H, W, 1), np.float32)
        seam[:, half - 1:half + 1] = 1 - q
        return comp(out, seam * 0.9, CYAN)
    return B


def pre_lineart(img, k_out):
    e = eio(1 - k_out / PRE["lineart"])
    return np.clip(img * (1 - e) + blueprint_of(img, 1.0) * e, 0, 1)


# ------------------------------------------------------------ frame

def render_frame(fi):
    t = (fi + 0.5) / FPS
    idx = max(i for i, s in enumerate(E.SHOTS) if s["t0"] <= t)
    sh = E.SHOTS[idx]
    tl = t - sh["t0"]
    k = tl * FPS
    img = core(idx, tl)
    nxt = E.SHOTS[idx + 1] if idx + 1 < len(E.SHOTS) else None
    k_out = (sh["d"] - tl) * FPS
    if nxt is not None and nxt["tin"] == "lineart" and k_out < PRE["lineart"]:
        img = pre_lineart(img, k_out)
    tin = sh["tin"]
    if tin and TDUR.get(tin, 0) and k < TDUR[tin] + 1 and idx > 0:
        if tin == "lineart":
            img = transition(tin, None, img, k)
        else:
            prev = E.SHOTS[idx - 1]
            A = core(idx - 1, prev["d"] + tl)
            img = transition(tin, A, img, k)
    if not sh["intro"] and not sh["outro"]:
        img = rulers(img, t, 0.35)
        img = callout(img, t)
    img = add_grain(img, fi)
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8).tobytes()


def init(fd):
    global FRAMES_DIR, GRID
    FRAMES_DIR = fd
    GRID = grid_alpha()


def main():
    fd, out = sys.argv[1], sys.argv[2]
    if "--frames" in sys.argv:
        init(fd)
        for f in [int(x) for x in sys.argv[sys.argv.index("--frames") + 1].split(",")]:
            Image.frombytes("RGB", (W, H), render_frame(f)).save(f"{out}_{f:04d}.jpg", quality=90)
        return
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "15",
                           "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    with Pool(4, initializer=init, initargs=(fd,)) as pool:
        for n, buf in enumerate(pool.imap(render_frame, range(NFRAMES), chunksize=2)):
            ff.stdin.write(buf)
            if n % 60 == 0:
                print(f"frame {n}/{NFRAMES}", flush=True)
    ff.stdin.close()
    ff.wait()


if __name__ == "__main__":
    main()
