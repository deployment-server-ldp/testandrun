"""Render picture for v3 "AMBER CIRCUIT".  usage: python3 render_video.py FRAMES_DIR OUT.mp4 [--frames a,b]"""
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
NSRC = 1454
NFRAMES = int(round(E.TOTAL * FPS))
AMBER = np.array(E.AMBER, np.float32)
IVORY = np.array([0.97, 0.96, 0.93], np.float32)
FONT_B = "/usr/share/fonts/opentype/inter/InterDisplay-ExtraBoldItalic.otf"
FONT_M = "/usr/share/fonts/opentype/inter/InterDisplay-MediumItalic.otf"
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


def ei3(t):
    t = clamp(t)
    return t ** 3


def eoc(t):
    t = clamp(t)
    return 1 - (1 - t) ** 3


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
    for u in np.linspace(0, 1.1, 13):
        p = cam_at(cam, u)
        m = 1.0
        while not covers(cam_matrix(p["cx"], p["cy"], p["z"] * m, p["r"], p["yaw"], p["pitch"])) and m < 2.5:
            m *= 1.01
        need = max(need, m)
    _fix[i] = need * 1.03
    return _fix[i]


def warp(img, p, fix, extra_z=1.0, extra_r=0.0, dx=0.0, dy=0.0):
    z = p["z"] * fix * extra_z
    if abs(extra_r) > 0.01:  # spin needs extra coverage
        z *= 1 + abs(math.sin(math.radians(extra_r))) * 0.9
    M = cam_matrix(p["cx"], p["cy"], z, p["r"] + extra_r, p["yaw"], p["pitch"], dx, dy)
    Mi = np.linalg.inv(M)
    Mi = Mi / Mi[2, 2]
    pil = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    out = pil.transform((W, H), Image.PERSPECTIVE, tuple(Mi.flatten()[:8]), resample=Image.BICUBIC)
    out = out.filter(ImageFilter.UnsharpMask(radius=2.0, percent=60, threshold=2))
    return np.asarray(out, np.float32) / 255.0


# ------------------------------------------------------------ look: teal / amber

_rad = np.sqrt(((XX - W / 2) / (W * 0.6)) ** 2 + ((YY - H / 2) / (H * 0.6)) ** 2)
VIGNETTE = np.clip(1.0 - 0.45 * np.clip(_rad - 0.32, 0, None) ** 1.5, 0.22, 1.0)[..., None].astype(np.float32)
del _rad
_rng = np.random.default_rng(9)
GRAIN = [_rng.standard_normal((H // 2, W // 2)).astype(np.float32) for _ in range(6)]
# low-frequency noise field for the film-burn transition
_n = sum(np.asarray(Image.fromarray((np.random.default_rng(s).random((4 * 2 ** o, 4 * 2 ** o)) * 255).astype(np.uint8))
                    .resize((W // 4, H // 4), Image.BICUBIC), np.float32) / 255 / 2 ** o for o, s in zip(range(4), (1, 2, 3, 4)))
_n = (_n - _n.min()) / (_n.max() - _n.min())
BURN = np.asarray(Image.fromarray((_n * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC), np.float32)[..., None] / 255
del _n


def grade(x):
    x = np.clip(x, 0, 1)
    lum = x[..., 0:1] * 0.2126 + x[..., 1:2] * 0.7152 + x[..., 2:3] * 0.0722
    # protect product reds from the teal push
    red = np.clip((x[..., 0:1] - np.maximum(x[..., 1:2], x[..., 2:3]) - 0.06) / 0.15, 0, 1)
    x = x ** 1.06
    sm = x * x * (3 - 2 * x)
    x = x + (sm - x) * 0.4
    teal = (1 - lum) ** 2 * np.array([-0.035, 0.012, 0.04], np.float32)
    amber = lum ** 2 * np.array([0.05, 0.018, -0.045], np.float32)
    x = x + (teal + amber) * (1 - red * 0.8)
    l2 = x[..., 0:1] * 0.2126 + x[..., 1:2] * 0.7152 + x[..., 2:3] * 0.0722
    x = l2 + (x - l2) * (1.12 + 0.12 * red)
    x = np.clip(x, 0, 1) * 0.95
    s = Image.fromarray((x * 255).astype(np.uint8)).resize((W // 4, H // 4), Image.BILINEAR)
    sa = np.asarray(s, np.float32) / 255.0
    hi = np.clip((sa.mean(2, keepdims=True) - 0.7) / 0.3, 0, 1) * sa
    hb = Image.fromarray((hi * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(11)).resize((W, H), Image.BILINEAR)
    x = x + np.asarray(hb, np.float32) / 255.0 * np.array([0.3, 0.2, 0.1], np.float32)
    return np.clip(x * VIGNETTE, 0, 1)


def add_grain(img, fi):
    g = np.roll(GRAIN[fi % 6], (fi * 41) % (H // 2), axis=0)
    g = np.asarray(Image.fromarray(g).resize((W, H), Image.BILINEAR))[..., None]
    return np.clip(img + g * 0.018, 0, 1)


def god_rays(t, amt, src=(0.85, -0.05)):
    """Volumetric light streaming from a point above the frame."""
    if amt <= 0.002:
        return 0.0
    sx, sy = src[0] * W, src[1] * H
    ang = np.arctan2(YY - sy, XX - sx)
    dist = np.sqrt((XX - sx) ** 2 + (YY - sy) ** 2)
    rays = (0.5 + 0.5 * np.sin(ang * 11 + t * 0.7)) * (0.6 + 0.4 * np.sin(ang * 17 - t * 1.1 + 1.3))
    fall = np.exp(-dist / (H * 0.55))
    return (rays ** 1.5 * fall)[..., None] * AMBER * amt


def flare(img, x, y, amt):
    if amt <= 0.01:
        return img
    d2 = ((XX - x) ** 2 + (YY - y) ** 2)
    core = np.exp(-d2 / (2 * 40 ** 2))[..., None] * 1.0
    halo = np.exp(-d2 / (2 * 220 ** 2))[..., None] * 0.25
    streak = (np.exp(-((YY - y) ** 2) / (2 * 4 ** 2)) * np.exp(-((XX - x) ** 2) / (2 * (W * 0.5) ** 2)))[..., None] * 0.6
    add = (core + streak) * np.array([1.0, 0.92, 0.8], np.float32) + halo * AMBER
    # ghosts mirrored through centre
    for k, s in ((0.6, 70), (1.4, 40), (1.8, 120)):
        gx, gy = W / 2 + (W / 2 - x) * k, H / 2 + (H / 2 - y) * k
        g = np.exp(-(((XX - gx) ** 2 + (YY - gy) ** 2) / (2 * s ** 2)))[..., None] * 0.12
        add = add + g * np.array([0.4, 0.8, 1.0], np.float32)
    return np.clip(img + add * amt, 0, 1)


def blur(img, r):
    if r < 0.3:
        return img
    p = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    return np.asarray(p.filter(ImageFilter.GaussianBlur(r)), np.float32) / 255.0


# ------------------------------------------------------------ shots

def src_time(sh, tl):
    span = sh["e"] - sh["s"] - 1.0 / FPS
    d = sh["d"]
    if span >= d:  # real-time, centred in the clip
        st = sh["s"] + (span - d) / 2
        return min(st + tl, sh["e"] - 1.0 / FPS)
    # never run past the shot's safe out-point (beyond it the source has cuts / operator hands)
    return min(sh["s"] + clamp(tl / d, 0, 1.2) * span, sh["e"] - 1.0 / FPS)


def footage(sh, tl, extra_z=1.0, extra_r=0.0, dx=0.0, dy=0.0):
    u = tl / sh["d"]
    p = cam_at(sh["cam"], clamp(u, -0.1, 1.15))
    t = min(max(src_time(sh, tl), 0), (NSRC - 1) / FPS)
    return grade(warp(src_frame(t), p, zoom_fix(sh["i"], sh["cam"]), extra_z, extra_r, dx, dy))


SPIN = 14.0


def shot_img(sh, tl, nxt):
    """Footage with in/out camera moves for spin + cut-kicks."""
    k_in, k_out = tl * FPS, (sh["d"] - tl) * FPS
    ez, er, dx, dy = 1.0, 0.0, 0.0, 0.0
    if sh["tin"] == "cut" and k_in < 6:
        a = (1 - k_in / 6) ** 2
        ez *= 1 + 0.045 * a
        dx, dy = 14 * a * math.sin(k_in * 2.5), 10 * a * math.cos(k_in * 3.1)
    spin_out = nxt is not None and nxt["tin"] == "spin" and k_out < 6
    spin_in = sh["tin"] == "spin" and k_in < 7
    if spin_out or spin_in:
        # rotational motion blur from sub-frame samples
        acc = 0
        n = 5
        for j in range(n):
            if spin_out:
                q = ei3(1 - (k_out - j / n) / 6)
                r, z = SPIN * q, 1 + 0.25 * q
            else:
                q = 1 - eoc((k_in + j / n) / 7)
                r, z = -SPIN * q, 1 + 0.25 * q
            acc = acc + footage(sh, tl, ez * z, r, dx, dy)
        return acc / n
    return footage(sh, tl, ez, er, dx, dy)


# ------------------------------------------------------------ typography

@lru_cache(maxsize=16)
def font(path, size):
    return ImageFont.truetype(path, size)


def comp(img, a, col):
    return img * (1 - a) + col * a


def fit_size(text, path, maxw, start):
    s = start
    while font(path, s).getlength(text) + 8 * len(text) > maxw and s > 40:
        s -= 4
    return s


def letters_layer(text, path, size, tracking, x0, yb, fx, outline=False, align="left"):
    """fx(i) -> (dx, dy, alpha, fill). Returns (fill_alpha, outline_alpha)."""
    f = font(path, size)
    adv = [f.getlength(c) for c in text]
    total = sum(adv) + tracking * (len(text) - 1)
    x = x0 if align == "left" else x0 - total / 2
    fill_a = np.zeros((H, W), np.float32)
    line_a = np.zeros((H, W), np.float32)
    sw = max(2, size // 40)
    for i, ch in enumerate(text):
        dx, dy, a, fill = fx(i)
        if a > 0.004 and ch != " ":
            if fill > 0.004:
                L = Image.new("L", (W, H), 0)
                ImageDraw.Draw(L).text((x + dx, yb + dy), ch, font=f, fill=255, anchor="ls")
                fill_a = np.maximum(fill_a, np.asarray(L, np.float32) / 255 * a * fill)
            if outline and fill < 0.999:
                L = Image.new("L", (W, H), 0)
                d = ImageDraw.Draw(L)
                d.text((x + dx, yb + dy), ch, font=f, fill=255, anchor="ls", stroke_width=sw, stroke_fill=255)
                inner = Image.new("L", (W, H), 0)
                ImageDraw.Draw(inner).text((x + dx, yb + dy), ch, font=f, fill=255, anchor="ls")
                o = np.clip(np.asarray(L, np.float32) - np.asarray(inner, np.float32), 0, 255) / 255
                line_a = np.maximum(line_a, o * a * (1 - fill))
        x += adv[i] + tracking
    return fill_a[..., None], line_a[..., None], total


def label(img, g):
    for b0, b1, text in E.LABELS:
        t0, t1 = b0 * E.BEAT + 0.15, b1 * E.BEAT - 0.35
        if not (t0 <= g < t1 + 0.4):
            continue
        t = g - t0
        out = prog(g, t1 - 0.05, t1 + 0.35)
        size = fit_size(text, FONT_B, W - 180, 112)
        yb = H * 0.83
        x0 = 92

        def fx(i):
            q = eo(prog(t, i * 0.03, i * 0.03 + 0.45))
            fill = eoc(prog(t, 0.35 + i * 0.03, 0.7 + i * 0.03))
            dx = lerp(-60, 0, q) + ei3(out) * (180 + i * 10)
            return (dx, 0.0, q * (1 - ei3(out)), fill)
        fa, la, total = letters_layer(text, FONT_B, size, 4, x0, yb, fx, outline=True)
        # amber bar that grows then sweeps
        bar = np.zeros((H, W, 1), np.float32)
        bq = eo(prog(t, 0.0, 0.35)) * (1 - eio(out))
        bh = size * 0.75 * bq
        bar[int(yb - bh):int(yb), 60:68] = 1.0
        ul = eo(prog(t, 0.25, 0.8)) * (1 - eio(out))
        bar[int(yb + 22):int(yb + 26), x0:int(x0 + total * ul)] = 1.0
        # light sweep across the filled letters
        sweep = np.exp(-(((XX + 0.35 * YY) - lerp(-300, W + 800, prog(t, 0.6, 1.3))) / 60.0) ** 2)[..., None]
        shadow = np.asarray(Image.fromarray((fa[..., 0] * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(14)), np.float32)[..., None] / 255
        img = img * (1 - shadow * 0.55)
        img = comp(img, fa, IVORY)
        img = np.clip(img + fa * sweep * 0.8 * AMBER, 0, 1)
        img = comp(img, la * 0.95, AMBER)
        img = comp(img, bar, AMBER)
    return img


# ------------------------------------------------------------ intro / outro

def intro(sh, tl):
    bg = blur(footage(sh, tl), lerp(14, 6, prog(tl, 0, 2.2))) * lerp(0.0, 0.33, prog(tl, 0.0, 0.6))
    bg = np.clip(bg + god_rays(tl, lerp(0.0, 0.45, prog(tl, 0.1, 0.9))), 0, 1)
    lock = E.TITLE_LOCK
    hit = math.exp(-max(0, tl - lock) * 5) if tl >= lock else 0
    yb1, yb2 = H * 0.47, H * 0.47 + 150
    def fx1(i):
        q = eo(prog(tl, 0.15 + i * 0.04, 0.6 + i * 0.04))
        fill = eoc(prog(tl, lock - 0.25 + i * 0.015, lock + 0.05 + i * 0.015))
        return (lerp(-90, 0, q), 0.0, q, fill)
    def fx2(i):
        q = eo(prog(tl, 0.35 + i * 0.04, 0.8 + i * 0.04))
        fill = eoc(prog(tl, lock - 0.2 + i * 0.015, lock + 0.1 + i * 0.015))
        return (lerp(90, 0, q), 0.0, q, fill)
    f1, l1, w1 = letters_layer("GENERAL", FONT_B, 150, 6, W / 2, yb1, fx1, outline=True, align="center")
    f2, l2, w2 = letters_layer("TOBACCO", FONT_B, 150, 6, W / 2, yb2, fx2, outline=True, align="center")
    fa, la = np.clip(f1 + f2, 0, 1), np.clip(l1 + l2, 0, 1)
    k = np.zeros((H, W, 1), np.float32)
    ka, _, _ = letters_layer("KARACHI", FONT_M, 40, 26, W / 2, yb2 + 95,
                             lambda i: (0.0, 0.0, eio(prog(tl, lock + 0.15 + i * 0.05, lock + 0.45 + i * 0.05)), 1.0),
                             align="center")
    bar = np.zeros((H, W, 1), np.float32)
    bw = 210 * eo(prog(tl, lock, lock + 0.4))
    bar[int(yb2 + 40):int(yb2 + 45), int(W / 2 - bw):int(W / 2 + bw)] = 1
    img = bg + hit * 0.12 * AMBER
    sweep = np.exp(-(((XX - 0.4 * YY) - lerp(-900, W + 400, prog(tl, lock + 0.1, lock + 0.9))) / 70.0) ** 2)[..., None]
    img = comp(img, fa, IVORY)
    img = np.clip(img + fa * sweep * 0.9 * AMBER, 0, 1)
    img = comp(img, la, AMBER)
    img = comp(img, bar, AMBER)
    img = comp(img, ka * 0.92, IVORY)
    img = flare(img, lerp(-100, W + 100, prog(tl, lock + 0.05, lock + 0.9)), yb1 - 110, 0.7 * math.sin(math.pi * prog(tl, lock + 0.05, lock + 0.9)))
    return np.clip(img, 0, 1)


def extruded_logo(tl, g):
    """3D extruded 'GENERAL / TOBACCO' that swings in from a yaw and locks on the hit."""
    hit = E.LOGO_HIT
    q = eo(prog(g, hit - 1.1, hit))
    yaw = lerp(75, 0, q) + 3 * math.sin(max(0, g - hit) * 0.9) * prog(g, hit, hit + 1.5)
    pitch = lerp(-18, 0, q)
    scale = lerp(0.7, 1.0, q) * lerp(1.0, 1.04, prog(g, hit, E.TOTAL))
    lay_w, lay_h = 1000, 520
    f = font(FONT_B, 168)
    face = Image.new("L", (lay_w, lay_h), 0)
    d = ImageDraw.Draw(face)
    d.text((lay_w / 2, 220), "GENERAL", font=f, fill=255, anchor="ms")
    d.text((lay_w / 2, 400), "TOBACCO", font=f, fill=255, anchor="ms")
    fa = np.asarray(face, np.float32) / 255
    # extrusion: stacked copies offset along a depth axis that follows the yaw
    depth = 26
    rgba = np.zeros((lay_h, lay_w, 4), np.float32)
    yr, pr = math.radians(yaw), math.radians(pitch)
    for j in range(depth, 0, -1):
        ox = int(round(-j * 1.1 * math.sin(yr) + j * 0.35))
        oy = int(round(j * 0.9 * math.cos(yr) * 0.55 - j * 0.6 * math.sin(pr)))
        sh = np.roll(np.roll(fa, oy, 0), ox, 1)
        shade = lerp(0.42, 0.10, j / depth)
        col = np.array([shade * 1.0, shade * 0.62, shade * 0.22], np.float32)
        a = sh[..., None]
        rgba[..., :3] = rgba[..., :3] * (1 - a) + col * a
        rgba[..., 3:] = np.maximum(rgba[..., 3:], a)
    grad = np.linspace(1.0, 0.82, lay_h)[:, None, None]
    front = IVORY * grad
    a = fa[..., None]
    rgba[..., :3] = rgba[..., :3] * (1 - a) + front * a
    rgba[..., 3:] = np.maximum(rgba[..., 3:], a)
    # light sweep on the face
    yy, xx = np.mgrid[0:lay_h, 0:lay_w].astype(np.float32)
    sw = np.exp(-(((xx + 0.5 * yy) - lerp(-400, lay_w + 400, prog(g, hit + 0.3, hit + 1.2))) / 50.0) ** 2)[..., None]
    rgba[..., :3] = np.clip(rgba[..., :3] + sw * a * 0.9 * AMBER, 0, 1)
    pil = Image.fromarray((np.clip(rgba, 0, 1) * 255).astype(np.uint8), "RGBA")
    # perspective of a plane rotated by yaw/pitch, projected into the frame
    cx, cy = W / 2, H * 0.46
    fpx = 1400.0
    corners = []
    for (u, v) in ((-lay_w / 2, -lay_h / 2), (lay_w / 2, -lay_h / 2), (lay_w / 2, lay_h / 2), (-lay_w / 2, lay_h / 2)):
        X, Y, Z = u * scale, v * scale, 0.0
        X, Z = X * math.cos(yr), X * math.sin(yr)
        Y, Z = Y * math.cos(pr) - Z * math.sin(pr), Y * math.sin(pr) + Z * math.cos(pr)
        s = fpx / (fpx + Z)
        corners.append((cx + X * s, cy + Y * s))
    src = [(0, 0), (lay_w, 0), (lay_w, lay_h), (0, lay_h)]
    A = []
    bvec = []
    for (x, y), (u, v) in zip(corners, src):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); bvec.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); bvec.append(v)
    coeffs = np.linalg.solve(np.array(A), np.array(bvec))
    out = pil.transform((W, H), Image.PERSPECTIVE, tuple(coeffs), resample=Image.BICUBIC)
    arr = np.asarray(out, np.float32) / 255
    return arr, q


def outro(sh, tl, prev_img=None):
    g = sh["t0"] + tl
    dim = eio(prog(tl, 0.9, 1.8))
    img = blur(footage(sh, tl), 8 * dim) * lerp(1.0, 0.3, dim)
    img = np.clip(img + god_rays(g, 0.4 * dim, src=(0.5, -0.08)), 0, 1)
    hit = E.LOGO_HIT
    hq = math.exp(-max(0, g - hit) * 4) if g >= hit else 0
    if g > hit - 1.2:
        lg, q = extruded_logo(tl, g)
        shadow = np.asarray(Image.fromarray((lg[..., 3] * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(24)), np.float32)[..., None] / 255
        img = img * (1 - shadow * 0.6 * q)
        img = img * (1 - lg[..., 3:]) + lg[..., :3] * lg[..., 3:]
    img = img + hq * 0.15 * AMBER
    yk = H * 0.46 + 330
    ka, _, _ = letters_layer("KARACHI", FONT_M, 44, 30, W / 2, yk,
                             lambda i: (0.0, lerp(16, 0, eoc(prog(g, hit + 0.2 + i * 0.05, hit + 0.5 + i * 0.05))),
                                        eoc(prog(g, hit + 0.2 + i * 0.05, hit + 0.5 + i * 0.05)), 1.0), align="center")
    bar = np.zeros((H, W, 1), np.float32)
    bw = 240 * eo(prog(g, hit, hit + 0.45))
    bar[int(yk - 70):int(yk - 65), int(W / 2 - bw):int(W / 2 + bw)] = 1
    img = comp(img, bar, AMBER)
    img = comp(img, ka * 0.92, IVORY)
    img = flare(img, lerp(-150, W + 150, prog(g, hit, hit + 1.1)), H * 0.46 - 170, 0.8 * math.sin(math.pi * prog(g, hit, hit + 1.1)))
    fade = 1 - eio(prog(g, E.TOTAL - 0.9, E.TOTAL - 0.05))
    return np.clip(img * fade, 0, 1)


def core(idx, tl):
    sh = E.SHOTS[idx]
    nxt = E.SHOTS[idx + 1] if idx + 1 < len(E.SHOTS) else None
    if sh["intro"]:
        return intro(sh, tl)
    if sh["outro"]:
        return outro(sh, tl)
    return shot_img(sh, tl, nxt)


# ------------------------------------------------------------ transitions

TDUR = {"light_wipe": 12, "luma": 12, "focus": 14, "diag": 11, "spin": 0, "cut": 0}


def transition(kind, A, B, k):
    n = TDUR[kind]
    q = prog(k, 0, n)
    if kind == "light_wipe":
        pos = lerp(-0.4, 1.45, eio(q)) * (W + 0.5 * H)
        s = XX + 0.5 * YY
        m = np.clip((pos - s) / 40 + 0.5, 0, 1)[..., None]
        band = np.exp(-((s - pos) / 70.0) ** 2)[..., None]
        out = A * (1 - m) + B * m
        return np.clip(out + band * (0.9 * IVORY * 0.5 + AMBER * 0.6), 0, 1)
    if kind == "luma":
        lb = B.mean(2, keepdims=True)
        th = lerp(1.05, -0.1, eio(q))
        m = np.clip((lb - th) / 0.12, 0, 1)
        return A * (1 - m) + B * m
    if kind == "focus":  # rack-focus: A drifts out of focus while B pulls in
        e = eio(q)
        a = blur(A, 22 * min(1, e * 1.6))
        b = blur(B, 22 * (1 - e) ** 1.3)
        return np.clip(a * (1 - e) + b * e + math.sin(math.pi * e) * 0.06, 0, 1)
    if kind == "diag":
        e = eio(q)
        s = (XX - W / 2) - 0.55 * (YY - H / 2)  # split line through centre
        off = e * W * 0.9
        out = B.copy()
        # upper-left half slides up-left, lower-right half slides down-right
        ox, oy = int(off * 0.5), int(off * 0.85)
        A1 = np.roll(np.roll(A, -oy, 0), -ox, 1)
        A2 = np.roll(np.roll(A, oy, 0), ox, 1)
        s1 = np.roll(np.roll(s, -oy, 0), -ox, 1)[..., None]
        s2 = np.roll(np.roll(s, oy, 0), ox, 1)[..., None]
        y1 = (YY < H - oy)[..., None] & (XX < W - ox)[..., None]
        y2 = (YY >= oy)[..., None] & (XX >= ox)[..., None]
        m1 = (s1 < 0) & y1
        m2 = (s2 >= 0) & y2
        out = np.where(m1, A1, out)
        out = np.where(m2, A2, out)
        # amber seams
        seam = (np.exp(-(s1 / 3.0) ** 2) * y1 + np.exp(-(s2 / 3.0) ** 2) * y2) * (1 - prog(k, n - 3, n))
        return comp(out, np.clip(seam, 0, 1) * 0.9, AMBER)
    return B


# ------------------------------------------------------------ frame

def render_frame(fi):
    t = (fi + 0.5) / FPS
    idx = max(i for i, s in enumerate(E.SHOTS) if s["t0"] <= t)
    sh = E.SHOTS[idx]
    tl = t - sh["t0"]
    k = tl * FPS
    img = core(idx, tl)
    tin = sh["tin"]
    if tin and TDUR.get(tin, 0) and k < TDUR[tin] + 1 and idx > 0:
        prev = E.SHOTS[idx - 1]
        A = core(idx - 1, prev["d"] + tl)
        img = transition(tin, A, img, k)
    if tin == "cut" and k < 2:
        img = np.clip(img + 0.08 * (1 - k / 2), 0, 1)
    if not sh["intro"] and not sh["outro"]:
        img = label(img, t)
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
