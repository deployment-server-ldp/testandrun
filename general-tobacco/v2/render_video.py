"""Render picture for v2 "SILVER LINE".  usage: python3 render_video.py FRAMES_DIR OUT.mp4 [--frames a,b,c]"""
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
NSRC = 419
NFRAMES = int(round(E.TOTAL * FPS))
GOLD = np.array(E.GOLD, np.float32)
IVORY = np.array([0.96, 0.95, 0.92], np.float32)
SERIF = "/usr/share/fonts/truetype/crosextra/Caladea-Regular.ttf"
SERIF_I = "/usr/share/fonts/truetype/crosextra/Caladea-Italic.ttf"
MONO = "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Light.ttf"
FRAMES_DIR = None

YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)


# ---------------------------------------------------------------- easing

def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def lerp(a, b, t):
    return a + (b - a) * t


def prog(t, a, b):
    return clamp((t - a) / (b - a))


def eo(t):  # ease out expo
    t = clamp(t)
    return 1.0 if t >= 1 else 1 - 2 ** (-10 * t)


def eio(t):  # ease in-out sine
    t = clamp(t)
    return 0.5 - 0.5 * math.cos(math.pi * t)


def eoc(t):  # ease out cubic
    t = clamp(t)
    return 1 - (1 - t) ** 3


# ---------------------------------------------------------------- source + camera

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


def cam_matrix(cx, cy, z, r, yaw, pitch):
    s0 = W / SW
    T_src = np.array([[1, 0, -cx * SW], [0, 1, -cy * SH], [0, 0, 1]], np.float64)
    S = np.diag([s0 * z, s0 * z, 1.0])
    c, s = math.cos(math.radians(r)), math.sin(math.radians(r))
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    P = np.array([[1, 0, 0], [0, 1, 0], [yaw, pitch, 1]])
    T_out = np.array([[1, 0, W / 2], [0, 1, H / 2], [0, 0, 1]])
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


def zoom_fix(key, cam):
    if key in _fix:
        return _fix[key]
    need = 1.0
    for u in np.linspace(0, 1, 13):
        p = cam_at(cam, u)
        m = 1.0
        while not covers(cam_matrix(p["cx"], p["cy"], p["z"] * m, p["r"], p["yaw"], p["pitch"])) and m < 2.5:
            m *= 1.01
        need = max(need, m)
    _fix[key] = need * 1.01
    return _fix[key]


def warp(img, p, fix=1.0, extra_z=1.0):
    M = cam_matrix(p["cx"], p["cy"], p["z"] * fix * extra_z, p["r"], p["yaw"], p["pitch"])
    Mi = np.linalg.inv(M)
    Mi = Mi / Mi[2, 2]
    pil = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    out = pil.transform((W, H), Image.PERSPECTIVE, tuple(Mi.flatten()[:8]), resample=Image.BICUBIC)
    out = out.filter(ImageFilter.UnsharpMask(radius=2.2, percent=70, threshold=2))
    return np.asarray(out, np.float32) / 255.0


# ---------------------------------------------------------------- look: silver + selective red

_rad = np.sqrt(((XX - W / 2) / (W * 0.62)) ** 2 + ((YY - H / 2) / (H * 0.62)) ** 2)
VIGNETTE = np.clip(1.0 - 0.5 * np.clip(_rad - 0.3, 0, None) ** 1.5, 0.2, 1.0)[..., None].astype(np.float32)
del _rad
_rng = np.random.default_rng(3)
GRAIN = [_rng.standard_normal((H // 2, W // 2)).astype(np.float32) for _ in range(6)]


def grade(x):
    x = np.clip(x, 0, 1)
    lum = x[..., 0:1] * 0.2126 + x[..., 1:2] * 0.7152 + x[..., 2:3] * 0.0722
    # selective colour mask: reds / magentas of the packs
    red = x[..., 0:1] - np.maximum(x[..., 1:2], x[..., 2:3])
    m = np.clip((red - 0.06) / 0.14, 0, 1)
    small = Image.fromarray((m[..., 0] * 255).astype(np.uint8)).resize((W // 6, H // 6), Image.BILINEAR)
    small = small.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(1.5))
    m = np.asarray(small.resize((W, H), Image.BILINEAR), np.float32)[..., None] / 255.0
    mono = lum * np.array([0.96, 0.99, 1.04], np.float32)
    col = lum + (x - lum) * 1.18
    sat = 0.1 + 0.9 * m
    y = mono + (col - mono) * sat
    # silver contrast curve: crisp mids, deep blacks, soft shoulder
    y = np.clip(y, 0, 1) ** 1.12
    sm = y * y * (3 - 2 * y)
    y = y + (sm - y) * 0.55
    y = np.clip((y - 0.03) / 0.95, 0, 1)
    y = 1 - (1 - y) ** 1.05
    y = y * 0.93 - 0.06 * y ** 4  # tame the white factory floor
    # soft bloom
    s = Image.fromarray((y * 255).astype(np.uint8)).resize((W // 4, H // 4), Image.BILINEAR)
    sa = np.asarray(s, np.float32) / 255.0
    hi = np.clip((sa.mean(2, keepdims=True) - 0.7) / 0.3, 0, 1) * sa
    hb = Image.fromarray((hi * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(10)).resize((W, H), Image.BILINEAR)
    y = y + np.asarray(hb, np.float32) / 255.0 * np.array([0.22, 0.21, 0.2], np.float32)
    return np.clip(y * VIGNETTE, 0, 1)


def add_grain(img, fi):
    g = np.roll(GRAIN[fi % 6], (fi * 53) % (H // 2), axis=0)
    g = np.asarray(Image.fromarray(g).resize((W, H), Image.BILINEAR))[..., None]
    return np.clip(img + g * 0.016, 0, 1)


def blur(img, r):
    if r < 0.3:
        return img
    p = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    return np.asarray(p.filter(ImageFilter.GaussianBlur(r)), np.float32) / 255.0


# ---------------------------------------------------------------- drawing helpers

@lru_cache(maxsize=16)
def font(path, size):
    return ImageFont.truetype(path, size)


def comp(img, a, col):
    return img * (1 - a) + col * a


def rect(a, x0, y0, x1, y1, v=1.0):
    x0, x1 = int(max(0, min(x0, x1))), int(min(W, max(x0, x1)))
    y0, y1 = int(max(0, min(y0, y1))), int(min(H, max(y0, y1)))
    if x1 > x0 and y1 > y0:
        a[y0:y1, x0:x1] = np.maximum(a[y0:y1, x0:x1], v)


def ring(cx, cy, r, th, frac=1.0, start=-90):
    """Alpha of a circle stroke drawn `frac` of the way round."""
    lay = Image.new("L", (W * 2, H * 2), 0)  # 2x supersample
    if frac > 0.002 and r > 1:
        ImageDraw.Draw(lay).arc((2 * (cx - r), 2 * (cy - r), 2 * (cx + r), 2 * (cy + r)),
                                start, start + 360 * frac, fill=255, width=int(2 * th))
    lay = lay.resize((W, H), Image.LANCZOS)
    return np.asarray(lay, np.float32)[..., None] / 255.0


def text_layer(text, path, size, tracking, y_base, letter=None, cx=W / 2):
    """Alpha layer; letter(i) -> (dy, alpha). Centred on cx with baseline y_base."""
    f = font(path, size)
    adv = [f.getlength(ch) for ch in text]
    total = sum(adv) + tracking * (len(text) - 1)
    x = cx - total / 2
    acc = np.zeros((H, W), np.float32)
    for i, ch in enumerate(text):
        dy, a = (0.0, 1.0) if letter is None else letter(i)
        if a > 0.004 and ch != " ":
            lay = Image.new("L", (W, H), 0)
            ImageDraw.Draw(lay).text((x, y_base + dy), ch, font=f, fill=255, anchor="ls")
            acc = np.maximum(acc, np.asarray(lay, np.float32) / 255.0 * a)
        x += adv[i] + tracking
    return acc[..., None], (cx - total / 2, cx + total / 2)


def plus_marks(img, q, alpha=0.55):
    """Gold registration '+' marks on the thirds grid; q = scale-in progress."""
    if q <= 0:
        return img
    a = np.zeros((H, W, 1), np.float32)
    L = 22 * q
    for x in (W / 3, 2 * W / 3):
        for y in (H * 0.18, H * 0.82):
            rect(a, x - L, y - 1, x + L, y + 1)
            rect(a, x - 1, y - L, x + 1, y + L)
    cols = np.zeros((H, W, 1), np.float32)
    rect(cols, W / 3 - 0.5, 0, W / 3 + 0.5, H)
    rect(cols, 2 * W / 3 - 0.5, 0, 2 * W / 3 + 0.5, H)
    img = comp(img, cols * 0.07 * q, IVORY)
    return comp(img, a * alpha * q, GOLD)


# ---------------------------------------------------------------- shot cores

def shot_src_time(sh, tl):
    d, s, e = sh["d"], sh["s"], sh["e"] - 1.0 / FPS
    fz = sh.get("freeze")
    if fz:
        f0, fd = fz
        run = d - fd
        v = (e - s) / run
        if tl < f0:
            return s + tl * v
        if tl < f0 + fd:
            return s + f0 * v
        return s + (tl - fd) * v
    return s + clamp(tl / d, 0, 1.15) * (e - s)


def footage(sh, tl, extra_z=1.0):
    u = tl / sh["d"]
    p = cam_at(sh["cam"], clamp(u, 0, 1.1))
    img = warp(src_frame(min(shot_src_time(sh, tl), (NSRC - 1) / FPS)), p, zoom_fix(sh["name"], sh["cam"]), extra_z)
    return grade(img)


def core_open(sh, tl):
    img = footage(sh, tl)
    k = tl
    # grid 6 x 10 drawing on black, then cells open on the footage
    cols, rows = 6, 10
    cw, ch = W / cols, H / rows
    mask = np.zeros((H, W, 1), np.float32)
    rng = np.random.default_rng(5)
    order = rng.random((rows, cols))
    for r in range(rows):
        for c in range(cols):
            dist = math.hypot(c + 0.5 - cols / 2, (r + 0.5 - rows / 2) * 0.6)
            st = 0.95 + dist * 0.09 + order[r, c] * 0.18
            q = eoc(prog(k, st, st + 0.42))
            if q > 0:
                x0, y0 = c * cw, r * ch
                hw, hh = cw * q / 2, ch * q / 2
                rect(mask, x0 + cw / 2 - hw, y0 + ch / 2 - hh, x0 + cw / 2 + hw, y0 + ch / 2 + hh)
    out = img * mask
    lines = np.zeros((H, W, 1), np.float32)
    for c in range(1, cols):
        q = eo(prog(k, 0.05 + c * 0.07, 0.75 + c * 0.07))
        rect(lines, c * cw - 0.6, 0, c * cw + 0.6, H * q) if c % 2 else rect(lines, c * cw - 0.6, H * (1 - q), c * cw + 0.6, H)
    for r in range(1, rows):
        q = eo(prog(k, 0.15 + r * 0.05, 0.85 + r * 0.05))
        rect(lines, 0, r * ch - 0.6, W * q, r * ch + 0.6) if r % 2 else rect(lines, W * (1 - q), r * ch - 0.6, W, r * ch + 0.6)
    la = lerp(0.55, 0.0, prog(k, 1.3, 2.3))
    out = comp(out, lines * la, GOLD)
    # registration circle that collapses as the grid opens
    rr = lerp(150, 6, eio(prog(k, 1.0, 1.6)))
    ra = ring(W / 2, H / 2, rr, 2.0, eo(prog(k, 0.2, 1.0)))
    cross = np.zeros((H, W, 1), np.float32)
    cl = 34 * eo(prog(k, 0.3, 0.8)) * (1 - prog(k, 1.3, 1.6))
    rect(cross, W / 2 - cl, H / 2 - 1, W / 2 + cl, H / 2 + 1)
    rect(cross, W / 2 - 1, H / 2 - cl, W / 2 + 1, H / 2 + cl)
    out = comp(out, np.clip(ra * (1 - prog(k, 1.5, 1.7)) + cross, 0, 1) * 0.9, GOLD)
    return out


def core_tri(sh, tl):
    prev = E.SHOTS[1]
    bg = footage(prev, prev["d"] + tl) * lerp(0.55, 0.0, prog(tl, 0.0, 0.7))
    gap = 10
    pw = (W - 2 * gap) / 3
    img = bg
    for i, (s, e, cam) in enumerate(TRI_SH):
        st = i * 0.11
        q = eo(prog(tl, st, st + 0.65))
        if q <= 0:
            continue
        sub = dict(name=f"tri{i}", d=sh["d"], s=s, e=e, cam=cam)
        f = footage(sub, tl)
        x0 = int(round(i * (pw + gap)))
        x1 = int(round(x0 + pw))
        cx0 = W // 2 - (x1 - x0) // 2
        panel = f[:, cx0:cx0 + (x1 - x0)]
        off = int((1 - q) * H) * (-1 if i % 2 == 0 else 1)
        panel = np.roll(panel, off, axis=0)
        rows = np.arange(H)
        valid = ((rows - off) >= 0) & ((rows - off) < H)
        img[:, x0:x1] = np.where(valid[:, None, None], panel, img[:, x0:x1])
    # brand title over the triptych
    dim = lerp(1.0, 0.42, eio(prog(tl, 0.5, 1.0))) * lerp(1.0, 1 / 0.42, eio(prog(tl, 3.3, 3.9)))
    img = img * dim
    g = tl + sh["t0"]
    img = brand_mid(img, g)
    return img


def brand_mid(img, g):
    t = g - E.BRAND_IN
    if t < 0 or g > E.SHOTS[3]["t0"]:
        return img
    out_f = 1 - eio(prog(g, E.SHOTS[3]["t0"] - 0.75, E.SHOTS[3]["t0"] - 0.2))
    yb = H / 2 + 40
    trk = lerp(1, 9, prog(t, 0.0, 3.2))
    text = "General Tobacco"
    def let(i):
        q = eoc(prog(t, i * 0.035, i * 0.035 + 0.5))
        return (lerp(18, 0, q), q)
    ta, (xa, xb) = text_layer(text, SERIF_I, 128, trk, yb, let)
    bl = lerp(10, 0, eoc(prog(t, 0.1, 0.8)))
    if bl > 0.3:
        ta = np.asarray(Image.fromarray((ta[..., 0] * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(bl)), np.float32)[..., None] / 255
    hit = math.exp(-max(0.0, g - E.BRAND_HIT) * 5) if g >= E.BRAND_HIT else 0.0
    ln = np.zeros((H, W, 1), np.float32)
    half = 260 * eo(prog(g, E.BRAND_HIT - 0.35, E.BRAND_HIT + 0.1))
    rect(ln, W / 2 - half, yb - 150, W / 2 + half, yb - 148)
    rect(ln, W / 2 - half, yb + 52, W / 2 + half, yb + 54)
    dm = 9 * eo(prog(g, E.BRAND_HIT, E.BRAND_HIT + 0.3))
    if dm > 0.5:  # small gold diamond on the upper rule
        d = (np.abs(XX - W / 2) + np.abs(YY - (yb - 149))) < dm
        ln = np.maximum(ln, d[..., None].astype(np.float32))
    ka, _ = text_layer("KARACHI", MONO, 32, lerp(20, 30, prog(t, 0.8, 3.2)), yb + 118,
                       lambda i: (0.0, eio(prog(g, E.BRAND_HIT + 0.15 + i * 0.06, E.BRAND_HIT + 0.45 + i * 0.06))))
    img = img + hit * 0.10 * GOLD
    img = comp(img, ta * out_f, IVORY)
    img = comp(img, ln * out_f * (0.9 + 0.1 * hit), GOLD + (1 - GOLD) * hit * 0.6)
    img = comp(img, ka * out_f * 0.9, IVORY)
    return img


def core_packs(sh, tl):
    f0, fd = sh["freeze"]
    inf = prog(tl, f0, f0 + 0.08) * (1 - prog(tl, f0 + fd, f0 + fd + 0.1))
    bump = 1 + 0.03 * math.exp(-max(0, tl - f0) * 8) if tl >= f0 else 1.0
    img = footage(sh, tl, bump)
    if tl >= f0:
        k = tl - f0
        img = img + math.exp(-k * 14) * 0.45
        a = np.zeros((H, W, 1), np.float32)
        q = eo(prog(k, 0.0, 0.35))
        x0, y0, x1, y1 = 150, 560, W - 150, H - 560
        per = 2 * (x1 - x0) + 2 * (y1 - y0)
        L = per * q
        segs = [(x1 - x0, lambda l: rect(a, x0, y0, x0 + l, y0 + 3)),
                (y1 - y0, lambda l: rect(a, x1 - 3, y0, x1, y0 + l)),
                (x1 - x0, lambda l: rect(a, x1 - l, y1 - 3, x1, y1)),
                (y1 - y0, lambda l: rect(a, x0, y1 - l, x0 + 3, y1))]
        for ln, fn in segs:
            if L <= 0:
                break
            fn(min(L, ln))
            L -= ln
        fade = 1 - prog(k, fd + 0.2, fd + 0.7)
        # outside the frame dims while frozen: frame-in-frame
        outside = np.ones((H, W, 1), np.float32)
        outside[y0:y1, x0:x1] = 0
        img = img * (1 - outside * 0.45 * inf)
        img = comp(img, a * 0.95 * fade, GOLD)
    return img


def core_outro(sh, tl):
    g = sh["t0"] + tl
    dimq = eio(prog(tl, 0.55, 1.3))
    img = blur(footage(sh, tl), 7 * dimq) * lerp(1.0, 0.3, dimq)
    # grid lines draw in
    gl = np.zeros((H, W, 1), np.float32)
    for c in range(1, 6):
        q = eo(prog(tl, 0.7 + c * 0.06, 1.5 + c * 0.06))
        rect(gl, c * W / 6 - 0.6, 0, c * W / 6 + 0.6, H * q)
    for yy in (0.36, 0.64):
        q = eo(prog(tl, 0.9, 1.7))
        rect(gl, 0, H * yy - 0.6, W * q, H * yy + 0.6)
    img = comp(img, gl * 0.16, GOLD)
    hit_t = E.OUTRO_HIT
    hit = math.exp(-max(0.0, g - hit_t) * 4.5) if g >= hit_t else 0.0
    breathe = lerp(1.0, 1.03, prog(tl, 1.0, sh["d"]))
    cy = H / 2 - 30
    # circle seal
    rr = 330 * breathe
    ra = ring(W / 2, cy + 10, rr, 1.6 + 2.5 * hit, eo(prog(tl, 0.9, 2.4)), start=-90 + 40 * tl)
    img = comp(img, ra * 0.75, GOLD + (1 - GOLD) * hit * 0.5)

    def rise(base):
        return lambda i: (lerp(46, 0, eoc(prog(tl, base + i * 0.05, base + i * 0.05 + 0.55))),
                          eoc(prog(tl, base + i * 0.05, base + i * 0.05 + 0.45)))
    a1, _ = text_layer("General", SERIF_I, int(170 * breathe), 4, cy - 10, rise(1.2))
    a2, _ = text_layer("Tobacco", SERIF, int(170 * breathe), 6, cy + 150, rise(1.45))
    ta = np.clip(a1 + a2, 0, 1)
    img = img + hit * 0.12 * GOLD
    img = comp(img, ta, IVORY)
    ln = np.zeros((H, W, 1), np.float32)
    half = 230 * eo(prog(g, hit_t - 0.3, hit_t + 0.15))
    rect(ln, W / 2 - half, cy + 196, W / 2 + half, cy + 198.5)
    img = comp(img, ln, GOLD + (1 - GOLD) * hit * 0.6)
    # KARACHI typed on with a gold cursor
    word = "KARACHI"
    tstart = hit_t + 0.25
    n = int(clamp((g - tstart) / 0.07, 0, len(word)))
    if g >= tstart - 0.2:
        ka, (xa, xb) = text_layer(word, MONO, 40, 26, cy + 268, lambda i: (0.0, 1.0 if i < n else 0.0))
        img = comp(img, ka * 0.92, IVORY)
        f = font(MONO, 40)
        adv = [f.getlength(c) for c in word]
        cx = xa + sum(adv[:n]) + 26 * n
        blink = 1.0 if (n < len(word) or int(g * 3) % 2 == 0) and g < tstart + 1.6 else 0.0
        cur = np.zeros((H, W, 1), np.float32)
        rect(cur, cx + 2, cy + 236, cx + 20, cy + 272)
        img = comp(img, cur * blink * 0.85, GOLD)
    fade = 1 - eio(prog(tl, sh["d"] - 0.8, sh["d"] - 0.05))
    return np.clip(img * fade, 0, 1)


TRI_SH = E.TRI


def core(sh, tl):
    n = sh["name"]
    if n == "open":
        return core_open(sh, tl)
    if n == "tri":
        return core_tri(sh, tl)
    if n == "packs":
        return core_packs(sh, tl)
    if sh.get("outro"):
        return core_outro(sh, tl)
    return footage(sh, tl)


# ---------------------------------------------------------------- transitions

TDUR = {"slats_v": 16, "slats_h": 16, "iris": 15, "iris_gold": 16, "push_up": 13, "dissolve": 16, "triptych": 0}


def transition(kind, A, B, k):
    """k = frames since cut. Returns composite."""
    n = TDUR[kind]
    edge = np.zeros((H, W, 1), np.float32)
    if kind in ("slats_v", "slats_h"):
        ns = 8 if kind == "slats_v" else 10
        m = np.zeros((H, W, 1), np.float32)
        size = (W if kind == "slats_v" else H) / ns
        for j in range(ns):
            q = eoc(prog(k, j * 1.1, j * 1.1 + 8))
            if kind == "slats_v":
                x0 = j * size
                rect(m, x0, 0, x0 + size * q, H)
                if 0 < q < 1:
                    rect(edge, x0 + size * q - 1.5, 0, x0 + size * q + 1.5, H)
            else:
                y0 = j * size
                rect(m, 0, y0, W, y0 + size * q)
                if 0 < q < 1:
                    rect(edge, 0, y0 + size * q - 1.5, W, y0 + size * q + 1.5)
        out = A * (1 - m) + B * m
        return comp(out, edge * 0.9, GOLD)
    if kind in ("iris", "iris_gold"):
        cx, cy = (W / 2, H * 0.46) if kind == "iris" else (W / 3, H * 0.18)
        far = max(math.hypot(cx - x, cy - y) for x in (0, W) for y in (0, H))
        r = far * eo(prog(k, 0, n)) ** 1.0 if k > 0 else 0
        d = np.sqrt((XX - cx) ** 2 + (YY - cy) ** 2)[..., None]
        m = np.clip((r - d) / 2.0 + 0.5, 0, 1)
        out = A * (1 - m) + B * m
        ring_a = np.clip(1 - np.abs(d - r) / 2.5, 0, 1) * (1 - prog(k, n - 4, n))
        return comp(out, ring_a * 0.9, GOLD)
    if kind == "push_up":
        q = eio(prog(k, 0, n))
        off = int(q * H)
        out = np.empty_like(A)
        out[: H - off] = A[off:]
        out[H - off:] = B[: off]
        if 0 < off < H:
            rect(edge, 0, H - off - 1.5, W, H - off + 1.5)
        return comp(out, edge * 0.9, GOLD)
    if kind == "dissolve":
        q = eio(prog(k, 0, n))
        lift = math.sin(math.pi * q) * 0.35
        return np.clip(A * (1 - q) + B * q + lift, 0, 1)
    return B


# ---------------------------------------------------------------- frame

def render_frame(fi):
    t = (fi + 0.5) / FPS
    idx = max(i for i, s in enumerate(E.SHOTS) if s["t0"] <= t)
    sh = E.SHOTS[idx]
    tl = t - sh["t0"]
    k = tl * FPS
    img = core(sh, tl)
    tin = sh.get("tin")
    if tin and TDUR.get(tin, 0) and k < TDUR[tin] + 1 and idx > 0:
        prev = E.SHOTS[idx - 1]
        A = core(prev, prev["d"] + tl)
        img = transition(tin, A, img, k)
    # thirds marks on footage shots (not on title cards)
    if sh["name"] not in ("open", "tri") and not sh.get("outro"):
        img = plus_marks(img, eo(k / 8))
    elif sh.get("outro") and tl < 0.6:
        img = plus_marks(img, 1 - prog(tl, 0.3, 0.6))
    img = add_grain(img, fi)
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8).tobytes()


def init(fd):
    global FRAMES_DIR
    FRAMES_DIR = fd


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
