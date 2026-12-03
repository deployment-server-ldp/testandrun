"""Render picture for the General Tobacco Karachi commercial (theme: CRIMSON PRECISION).

usage: python3 render_video.py FRAMES_DIR OUT.mp4 [--preview N]
FRAMES_DIR holds the source clip as 00000.jpg ... at 30 fps (ffmpeg -q:v 2).
"""
import math
import os
import subprocess
import sys
from functools import lru_cache
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import timeline as TL

W, H, FPS = TL.W, TL.H, TL.FPS
SW, SH = 720, 1280
FONT_DIR = "/usr/share/fonts/opentype/inter/"
CRIMSON = np.array([0.86, 0.07, 0.11], np.float32)
IVORY = np.array([0.97, 0.95, 0.91], np.float32)

SEGS, TOTAL = TL.build()
NFRAMES = int(round(TOTAL * FPS))
FRAMES_DIR = None

INTRO_HIT = 1.75
OUTRO_HIT = 1.6

# ---------------------------------------------------------------- helpers

def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def lerp(a, b, t):
    return a + (b - a) * t


def ease_out_expo(t):
    t = clamp(t)
    return 1.0 if t >= 1 else 1 - 2 ** (-10 * t)


def ease_in_cubic(t):
    t = clamp(t)
    return t * t * t


def ease_io(t):
    t = clamp(t)
    return 0.5 - 0.5 * math.cos(math.pi * t)


def prog(t, a, b):
    return clamp((t - a) / (b - a))


@lru_cache(maxsize=48)
def load_src(i):
    i = int(max(0, min(1547, i)))
    return np.asarray(Image.open(os.path.join(FRAMES_DIR, f"{i:05d}.jpg")).convert("RGB"), np.float32) / 255.0


def src_frame(t):
    f = t * FPS
    i0 = math.floor(f)
    a = f - i0
    if a < 0.08:
        return load_src(i0)
    if a > 0.92:
        return load_src(i0 + 1)
    return load_src(i0) * (1 - a) + load_src(i0 + 1) * a


@lru_cache(maxsize=32)
def font(name, size):
    return ImageFont.truetype(FONT_DIR + name, size)


# ---------------------------------------------------------------- camera

def cam_matrix(z, x, y, r, yaw, pitch):
    """3x3 homography mapping source pixels -> output pixels."""
    s0 = W / SW
    T_src = np.array([[1, 0, -SW / 2], [0, 1, -SH / 2], [0, 0, 1]], np.float64)
    S = np.diag([s0 * z, s0 * z, 1.0])
    c, s = math.cos(math.radians(r)), math.sin(math.radians(r))
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    P = np.array([[1, 0, 0], [0, 1, 0], [yaw, pitch, 1]])
    T_out = np.array([[1, 0, W / 2 + x * W], [0, 1, H / 2 + y * H], [0, 0, 1]])
    return T_out @ P @ R @ S @ T_src


def covers(M):
    Mi = np.linalg.inv(M)
    for X, Y in ((0, 0), (W, 0), (0, H), (W, H)):
        p = Mi @ np.array([X, Y, 1.0])
        sx, sy = p[0] / p[2], p[1] / p[2]
        if sx < 0 or sy < 0 or sx > SW - 1 or sy > SH - 1:
            return False
    return True


def cam_params(cam, u):
    e = ease_io(u) * 0.7 + u * 0.3
    g = lambda k, d0: lerp(cam.get(k, (d0, d0))[0], cam.get(k, (d0, d0))[1], e)
    return dict(z=g("z", 1.0), x=g("x", 0.0), y=g("y", 0.0), r=g("r", 0.0),
                yaw=g("yaw", 0.0), pitch=g("pitch", 0.0))


@lru_cache(maxsize=64)
def shot_zoom_fix(idx):
    """Uniform zoom multiplier so the moving camera never reveals frame edges."""
    cam = TL.SHOTS[idx]["cam"] if idx >= 0 else INTRO_CAM
    need = 1.0
    for u in np.linspace(0, 1, 13):
        p = cam_params(cam, u)
        m = 1.0
        while not covers(cam_matrix(p["z"] * m, p["x"], p["y"], p["r"], p["yaw"], p["pitch"])) and m < 2:
            m *= 1.01
        need = max(need, m)
    return need * 1.025  # headroom for shake


def warp(img, p, extra_z=1.0, dx=0.0, dy=0.0, fix=1.0):
    M = cam_matrix(p["z"] * fix * extra_z, p["x"] + dx / W, p["y"] + dy / H, p["r"], p["yaw"], p["pitch"])
    Mi = np.linalg.inv(M)
    Mi = Mi / Mi[2, 2]
    pil = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    out = pil.transform((W, H), Image.PERSPECTIVE, tuple(Mi.flatten()[:8]), resample=Image.BICUBIC)
    return np.asarray(out, np.float32) / 255.0


def ramp(u, kind):
    if kind == "out":   # fast in, glides into slow motion
        return 0.3 * u + 0.7 * (1 - (1 - u) ** 2.4)
    if kind == "in":    # slow motion that accelerates into the cut
        return 0.3 * u + 0.7 * u ** 2.4
    return u


# ---------------------------------------------------------------- look

YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
_rad = np.sqrt(((XX - W / 2) / (W * 0.62)) ** 2 + ((YY - H / 2) / (H * 0.6)) ** 2)
VIGNETTE = np.clip(1.0 - 0.42 * np.clip(_rad - 0.35, 0, None) ** 1.6, 0.25, 1.0)[..., None].astype(np.float32)
del _rad
_rng = np.random.default_rng(7)
GRAIN = [(_rng.standard_normal((H // 2, W // 2)).astype(np.float32)) for _ in range(6)]


def grade(img):
    x = np.clip(img, 0, 1)
    # gentle exposure pull + filmic S-curve with deep blacks
    x = x ** 1.08
    sm = x * x * (3 - 2 * x)
    x = x + (sm - x) * 0.45
    x = np.clip((x - 0.025) / 0.975, 0, 1)
    lum = (x[..., 0:1] * 0.2126 + x[..., 1:2] * 0.7152 + x[..., 2:3] * 0.0722)
    # split tone: steel shadows, warm highlights
    x = x + (1 - lum) ** 2 * np.array([-0.012, 0.004, 0.022], np.float32)
    x = x + lum ** 2 * np.array([0.035, 0.012, -0.03], np.float32)
    # saturation and crimson emphasis (product packs pop, machines stay neutral)
    x = lum + (x - lum) * 1.1
    red = np.clip(x[..., 0:1] - np.maximum(x[..., 1:2], x[..., 2:3]) - 0.08, 0, 1)
    x = x + red * np.array([0.18, -0.06, -0.04], np.float32)
    x = np.clip(x, 0, 1)
    # halation / bloom on bright metal and lights
    small = Image.fromarray((x * 255).astype(np.uint8)).resize((W // 4, H // 4), Image.BILINEAR)
    sa = np.asarray(small, np.float32) / 255.0
    sl = sa.mean(axis=2, keepdims=True)
    hi = np.clip((sl - 0.72) / 0.28, 0, 1) * sa
    hb = Image.fromarray((hi * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(9)).resize((W, H), Image.BILINEAR)
    x = x + np.asarray(hb, np.float32) / 255.0 * np.array([0.32, 0.16, 0.1], np.float32)
    return np.clip(x * VIGNETTE, 0, 1)


def add_grain(img, fi):
    g = GRAIN[fi % 6]
    g = np.roll(g, (fi * 37) % (H // 2), axis=0)
    g = np.asarray(Image.fromarray(g).resize((W, H), Image.BILINEAR))[..., None]
    lum = img.mean(axis=2, keepdims=True)
    return np.clip(img + g * 0.022 * (0.4 + 0.6 * (1 - lum)), 0, 1)


def streak(img, t, y_frac, amt):
    """Anamorphic horizontal light streak (hero shots)."""
    if amt <= 0.001:
        return img
    yc = H * y_frac
    xc = W * lerp(-0.2, 1.2, t)
    vy = np.exp(-((YY[:, :1] - yc) / 5.0) ** 2)[..., None][:, :, :]
    vy2 = np.exp(-((YY[:, :1] - yc) / 40.0) ** 2)[..., None]
    hx = np.exp(-((XX[:1, :] - xc) / (W * 0.45)) ** 2)[..., None]
    core = vy * hx
    glow = vy2 * hx
    add = core * np.array([0.9, 0.85, 1.0], np.float32) + glow * np.array([0.35, 0.12, 0.08], np.float32)
    flare = np.exp(-(((XX - xc) / 70) ** 2 + ((YY - yc) / 70) ** 2))[..., None] * 0.5
    return np.clip(img + (add[:, :, :] if add.ndim == 3 else add) * amt + flare * amt, 0, 1)


# ---------------------------------------------------------------- transitions

def motion_blur_shift(img, ox, oy, blur_x, blur_y, n=12):
    acc = np.zeros_like(img)
    for k in range(n):
        f = (k / (n - 1) - 0.5)
        acc += np.roll(img, (int(round(oy + f * blur_y)), int(round(ox + f * blur_x))), axis=(0, 1))
    return acc / n


def zoom_blur(img, strength, n=7):
    if strength < 0.004:
        return img
    pil = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    acc = np.zeros_like(img)
    for k in range(n):
        s = 1 + strength * k / (n - 1)
        cw, ch = W / s, H / s
        box = ((W - cw) / 2, (H - ch) / 2, (W + cw) / 2, (H + ch) / 2)
        acc += np.asarray(pil.resize((W, H), Image.BILINEAR, box=box), np.float32) / 255.0
    return acc / n


WHIP_DIR = {"whip_l": (-1, 0), "whip_r": (1, 0), "whip_u": (0, -1)}


def leak_layer(p, seed):
    cx = lerp(-0.3, 1.3, p) * W
    cy = H * (0.35 + 0.3 * math.sin(seed))
    d = ((XX - cx) / (W * 0.55)) ** 2 + ((YY - cy) / (H * 0.45)) ** 2
    blob = np.exp(-d)[..., None]
    return blob * np.array([1.0, 0.42, 0.18], np.float32)


def glitch(img, fi, amt):
    out = img.copy()
    sh = int(26 * amt)
    out[..., 0] = np.roll(img[..., 0], sh, axis=1)
    out[..., 2] = np.roll(img[..., 2], -sh, axis=1)
    rng = np.random.default_rng(fi)
    for _ in range(int(9 * amt)):
        y0 = rng.integers(0, H - 80)
        hgt = rng.integers(12, 90)
        out[y0:y0 + hgt] = np.roll(out[y0:y0 + hgt], int(rng.integers(-90, 90) * amt), axis=1)
    return out


# ---------------------------------------------------------------- typography

def word_layer(text, fname, size, tracking, color, alpha=1.0, letter_fx=None, anchor_y=0):
    """Draw text centred on x=W/2 with baseline at anchor_y. letter_fx(i)->(dy, a)."""
    f = font(fname, size)
    advs = [f.getlength(ch) for ch in text]
    total = sum(advs) + tracking * (len(text) - 1)
    x = W / 2 - total / 2
    lay = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(lay)
    for i, ch in enumerate(text):
        dy, a = (0.0, 1.0) if letter_fx is None else letter_fx(i)
        if a > 0.003:
            if a >= 0.999:
                d.text((x, anchor_y + dy), ch, font=f, fill=255, anchor="ls")
            else:
                tmp = Image.new("L", (W, H), 0)
                ImageDraw.Draw(tmp).text((x, anchor_y + dy), ch, font=f, fill=int(255 * a), anchor="ls")
                lay = Image.fromarray(np.maximum(np.asarray(lay), np.asarray(tmp)))
                d = ImageDraw.Draw(lay)
        x += advs[i] + tracking
    a = np.asarray(lay, np.float32)[..., None] / 255.0 * alpha
    return a, color


def comp(img, alpha, color):
    return img * (1 - alpha) + color * alpha


def glint(alpha, pos):
    band = np.exp(-(((XX + 0.45 * YY) - pos) / 55.0) ** 2)[..., None]
    return alpha * band


def transform_layer(rgba, scale, blur=0.0, cy=H / 2):
    """Scale an RGBA float layer about (W/2, cy), with optional blur."""
    pil = Image.fromarray((np.clip(rgba, 0, 1) * 255).astype(np.uint8), "RGBA")
    if abs(scale - 1) > 1e-3:
        a = 1 / scale
        pil = pil.transform((W, H), Image.AFFINE, (a, 0, W / 2 - a * W / 2, 0, a, cy - a * cy), resample=Image.BICUBIC)
    if blur > 0.3:
        pil = pil.filter(ImageFilter.GaussianBlur(blur))
    return np.asarray(pil, np.float32) / 255.0


def blur_img(img, r):
    if r < 0.3:
        return img
    pil = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    return np.asarray(pil.filter(ImageFilter.GaussianBlur(r)), np.float32) / 255.0


def hline(alpha_arr, y, half, thick, cx=W / 2):
    if half < 1:
        return alpha_arr
    x0, x1 = int(max(0, cx - half)), int(min(W, cx + half))
    alpha_arr[int(y - thick / 2):int(y + thick / 2 + 0.5), x0:x1] = 1.0
    return alpha_arr


# ---------------------------------------------------------------- segments

INTRO_CAM = dict(z=(1.40, 1.15), r=(-1.2, 0.6), y=(0.01, -0.01), yaw=(0.00008, -0.00008))


def render_intro(t, fi):
    u = t / TL.INTRO
    src_t = 0.02 + u * 1.50
    p = cam_params(INTRO_CAM, u)
    img = warp(src_frame(src_t), p, fix=shot_zoom_fix(-1))
    img = grade(img)
    bright = lerp(0, 0.32, prog(t, 0.35, 1.2)) + lerp(0, 0.68, ease_in_cubic(prog(t, 2.95, 3.5)))
    blur = lerp(16, 3, prog(t, 0.4, 2.2)) * (1 - prog(t, 2.9, 3.3))
    img = blur_img(img, blur) * bright

    ly = 930
    # crimson line drawing out from centre
    la = np.zeros((H, W, 1), np.float32)
    half = 400 * ease_out_expo(prog(t, 0.3, 1.0))
    hit = math.exp(-max(0, t - INTRO_HIT) * 7) if t >= INTRO_HIT else 0
    hline(la, ly, half, 3 + 5 * hit)
    lcol = CRIMSON + (1 - CRIMSON) * hit * 0.8

    # GENERAL rises out of the line (masked above it)
    trk = lerp(70, 24, ease_out_expo(prog(t, 0.6, 1.7)))
    def fx_g(i):
        q = ease_out_expo(prog(t, 0.7 + i * 0.05, 1.25 + i * 0.05))
        return (lerp(120, 0, q), 1.0 if q > 0 else 0.0)
    ga, _ = word_layer("GENERAL", "InterDisplay-Light.otf", 112, trk, IVORY, letter_fx=fx_g, anchor_y=ly - 26)
    ga[ly - 6:] = 0
    # TOBACCO drops out of the line (masked below it)
    def fx_t(i):
        q = ease_out_expo(prog(t, 0.95 + i * 0.05, 1.5 + i * 0.05))
        return (lerp(-170, 0, q), 1.0 if q > 0 else 0.0)
    ta, _ = word_layer("TOBACCO", "InterDisplay-Black.otf", 150, lerp(40, 10, ease_out_expo(prog(t, 0.9, 1.8))), IVORY,
                       letter_fx=fx_t, anchor_y=ly + 26 + 112)
    ta[:ly + 6] = 0
    ka, _ = word_layer("KARACHI", "InterDisplay-Medium.otf", 38, lerp(22, 36, prog(t, 2.0, 3.0)), IVORY,
                       alpha=ease_io(prog(t, 2.0, 2.6)), anchor_y=ly + 26 + 112 + 92)

    text_a = np.clip(ga + ta, 0, 1)
    g = glint(text_a, lerp(-300, 2300, prog(t, 1.85, 2.5))) * 0.9
    # build RGBA text group so it can zoom-through on exit
    rgb = IVORY * text_a + 1.0 * g
    rgb = rgb * (1 - la) + lcol * la
    rgb = rgb * (1 - ka) + IVORY * ka
    a = 1 - (1 - text_a) * (1 - la) * (1 - ka)
    rgb = np.where(a > 1e-4, rgb / np.maximum(a, 1e-4), 0)
    rgba = np.concatenate([np.clip(rgb, 0, 1), a], axis=2)
    ex = ease_in_cubic(prog(t, 3.0, 3.5))
    if ex > 0:
        rgba = transform_layer(rgba, 1 + 1.6 * ex, blur=14 * ex, cy=ly)
        rgba[..., 3:] *= (1 - ex)
        img = zoom_blur(img, 0.18 * ex)
    # shake on the title hit
    if hit > 0.05:
        rgba = np.roll(rgba, (int(9 * hit * math.sin(fi * 2.3)), int(7 * hit * math.cos(fi * 3.1))), axis=(0, 1))
    img = img * (1 - rgba[..., 3:]) + rgba[..., :3] * rgba[..., 3:]
    return img


def render_stamp(t, fi):
    k = t * FPS  # 0..15
    d = np.sqrt(((XX - W / 2) / (W * 0.7)) ** 2 + ((YY - H / 2) / (H * 0.5)) ** 2)[..., None]
    bg = lerp(np.array([0.62, 0.04, 0.07], np.float32), np.array([0.07, 0.0, 0.01], np.float32), np.clip(d, 0, 1) ** 1.2)
    q = ease_out_expo(k / 4.5)
    scale = lerp(1.9, 1.0, q) * lerp(1.0, 0.94, prog(k, 4, 15))
    ga, _ = word_layer("GT", "InterDisplay-Black.otf", 520, -14, IVORY, anchor_y=H / 2 + 190)
    rgba = np.concatenate([np.broadcast_to(IVORY, (H, W, 3)), ga], axis=2)
    rgba = transform_layer(rgba, scale, blur=lerp(22, 0, q))
    rgba[..., 3:] *= clamp(k / 2.5)
    img = comp(bg, rgba[..., 3:], rgba[..., :3])
    # square frame drawing on
    sq = np.zeros((H, W, 1), np.float32)
    pr = ease_out_expo(prog(k, 3, 10))
    s2, th = 360, 4
    x0, x1, y0, y1 = W // 2 - s2, W // 2 + s2, H // 2 - s2, H // 2 + s2
    L = 2 * s2
    segs = [(0, L), (L, 2 * L), (2 * L, 3 * L), (3 * L, 4 * L)]
    total = 4 * L * pr
    for j, (a0, a1) in enumerate(segs):
        ln = clamp((total - a0) / L) * L
        if ln <= 0:
            continue
        ln = int(ln)
        if j == 0: sq[y0:y0 + th, x0:x0 + ln] = 1
        if j == 1: sq[y0:y0 + ln, x1 - th:x1] = 1
        if j == 2: sq[y1 - th:y1, x1 - ln:x1] = 1
        if j == 3: sq[y1 - ln:y1, x0:x0 + th] = 1
    img = comp(img, sq * 0.9, IVORY)
    na, _ = word_layer("GENERAL TOBACCO", "InterDisplay-Medium.otf", 34, 14, IVORY,
                       alpha=ease_io(prog(k, 5, 9)), anchor_y=y1 + 80)
    img = comp(img, na, IVORY)
    hit = math.exp(-max(0, k - 4) / 2.0) if k >= 4 else 0
    if hit > 0.05:
        img = np.roll(img, (int(10 * hit * math.sin(k * 2.1)), int(8 * hit * math.cos(k * 2.9))), axis=(0, 1))
    # exit into the next shot
    ex = prog(k, 12, 15)
    if ex > 0:
        img = zoom_blur(img, 0.25 * ex) + ex ** 2 * 0.6
    return np.clip(img * VIGNETTE ** 0.5, 0, 1)


def render_shot(seg, tl, fi, nxt):
    sh = seg
    d = sh["d"]
    u = clamp(tl / d)
    span = sh["e"] - sh["s"] - 1.0 / FPS
    src_t = sh["s"] + ramp(u, sh["ramp"]) * span
    p = cam_params(sh["cam"], u)
    fix = shot_zoom_fix(sh["idx"])
    k_in = tl * FPS                     # frames since start
    k_out = (d - tl) * FPS              # frames until end (>= ~1)
    tin = sh["tin"]
    tout = nxt.get("tin") if nxt and nxt["kind"] == "shot" else ("stamp" if nxt else None)

    extra_z, dx, dy = 1.0, 0.0, 0.0
    if tin == "zoom" and k_in < 7:
        extra_z *= lerp(1.32, 1.0, ease_out_expo(k_in / 7))
    if tin == "stamp_out" and k_in < 7:
        extra_z *= lerp(1.4, 1.0, ease_out_expo(k_in / 7))
    if tout in ("zoom", "stamp") and k_out < 5:
        extra_z *= lerp(1.0, 1.45, ease_in_cubic(1 - k_out / 5))
    if tin in ("cut", "glitch") and k_in < 7:
        amp = (1 - k_in / 7) ** 2
        dx += 16 * amp * math.sin(k_in * 2.7)
        dy += 12 * amp * math.cos(k_in * 3.3)
        extra_z *= 1 + 0.035 * amp

    img = warp(src_frame(src_t), p, extra_z, dx, dy, fix)
    img = grade(img)

    if sh.get("hero"):
        img = streak(img, u, 0.42 if sh["idx"] != 5 else 0.55, 0.55 * math.sin(math.pi * u) ** 2)

    # outgoing transition tail
    if tout in ("zoom", "stamp") and k_out < 5:
        img = zoom_blur(img, 0.22 * ease_in_cubic(1 - k_out / 5))
    if tout in WHIP_DIR and k_out < 4.01:
        pz = (4.5 - k_out) / 4
        vx, vy = WHIP_DIR[tout]
        img = motion_blur_shift(img, vx * W * 0.45 * pz ** 2, vy * H * 0.3 * pz ** 2, abs(vx) * W * 0.3 * pz, abs(vy) * H * 0.22 * pz)
    if tout == "flash" and k_out < 3.01:
        img = img + (1 - k_out / 3.5) ** 2 * 0.9
    if tout == "leak" and k_out < 6.01:
        pl = 1 - k_out / 6
        img = img + leak_layer(0.5 * pl, fi) * pl * 0.9
    if tout == "glitch" and k_out < 2.01:
        img = glitch(img, fi, 0.6)

    # incoming transition head
    if tin == "zoom" and k_in < 6:
        img = zoom_blur(img, 0.2 * (1 - k_in / 6) ** 2)
    if tin in WHIP_DIR and k_in < 4:
        pz = (4 - k_in) / 4
        vx, vy = WHIP_DIR[tin]
        img = motion_blur_shift(img, -vx * W * 0.45 * pz ** 2, -vy * H * 0.3 * pz ** 2, abs(vx) * W * 0.3 * pz, abs(vy) * H * 0.22 * pz)
    if tin == "flash" and k_in < 6:
        img = img + math.exp(-k_in / 1.6) * 0.9 * np.array([1.0, 0.95, 0.88], np.float32)
    if tin == "stamp_out" and k_in < 6:
        img = img + math.exp(-k_in / 1.4) * 0.6 * np.array([1.0, 0.5, 0.45], np.float32)
        img = zoom_blur(img, 0.2 * (1 - k_in / 6) ** 2)
    if tin == "leak" and k_in < 9:
        pl = 1 - k_in / 9
        img = img + leak_layer(0.5 + 0.5 * (1 - pl), fi) * pl * 0.9
    if tin == "glitch" and k_in < 3:
        img = glitch(img, fi, 1 - k_in / 3)

    img = np.clip(img, 0, 1)
    if sh.get("outro"):
        img = outro_fx(img, tl, fi)
    else:
        img = brackets(img, k_in)
    return img


def brackets(img, k_in):
    """Thin viewfinder corner marks that snap in on every cut."""
    q = ease_out_expo(k_in / 6)
    m = int(lerp(105, 72, q))
    L, th = 54, 3
    a = np.zeros((H, W, 1), np.float32)
    for (cx, sx) in ((m, 1), (W - m, -1)):
        for (cy, sy) in ((m + 40, 1), (H - m - 40, -1)):
            xs = sorted((cx, cx + sx * L)); ys = sorted((cy, cy + sy * L))
            a[cy - (th if sy < 0 else 0):cy + (th if sy > 0 else 0), xs[0]:xs[1]] = 1
            a[ys[0]:ys[1], cx - (th if sx < 0 else 0):cx + (th if sx > 0 else 0)] = 1
    return comp(img, a * 0.42 * q, IVORY)


def outro_fx(img, tl, fi):
    dim = lerp(1.0, 0.34, ease_io(prog(tl, 1.0, 1.5)))
    img = blur_img(img, 9 * ease_io(prog(tl, 1.0, 1.6))) * dim
    if tl < 1.0:
        img = brackets(img, tl * FPS)
    ly = 1010
    q = ease_out_expo(prog(tl, 1.05, 1.6))
    trk = lerp(130, 12, q)
    bl = lerp(16, 0, q)
    breathe = lerp(1.0, 1.045, prog(tl, 1.0, 4.0))
    ga, _ = word_layer("GENERAL", "InterDisplay-Black.otf", 132, trk, IVORY, alpha=q, anchor_y=ly - 160)
    ta, _ = word_layer("TOBACCO", "InterDisplay-Black.otf", 132, trk, IVORY, alpha=q, anchor_y=ly - 22)
    text_a = np.clip(ga + ta, 0, 1)
    la = np.zeros((H, W, 1), np.float32)
    hit = math.exp(-max(0, tl - OUTRO_HIT) * 6) if tl >= OUTRO_HIT else 0
    hline(la, ly + 34, 330 * ease_out_expo(prog(tl, 1.6, 2.1)), 4 + 4 * hit)
    def fx_k(i):
        a = ease_io(prog(tl, 1.95 + i * 0.07, 2.25 + i * 0.07))
        return (lerp(14, 0, a), a)
    ka, _ = word_layer("KARACHI", "InterDisplay-Medium.otf", 42, 30, IVORY, letter_fx=fx_k, anchor_y=ly + 120)
    g = glint(text_a, lerp(-300, 2400, prog(tl, 2.35, 3.0)))
    rgb = IVORY * text_a + g
    rgb = rgb * (1 - la) + (CRIMSON + (1 - CRIMSON) * hit * 0.7) * la
    rgb = rgb * (1 - ka) + IVORY * ka
    a = 1 - (1 - text_a) * (1 - la) * (1 - ka)
    rgb = np.where(a > 1e-4, rgb / np.maximum(a, 1e-4), 0)
    rgba = np.concatenate([np.clip(rgb, 0, 1), a], axis=2)
    rgba = transform_layer(rgba, breathe, blur=bl, cy=ly)
    if hit > 0.05:
        rgba = np.roll(rgba, (int(8 * hit * math.sin(fi * 2.2)), int(6 * hit * math.cos(fi * 2.8))), axis=(0, 1))
        img = img + hit * 0.18 * CRIMSON
    img = img * (1 - rgba[..., 3:]) + rgba[..., :3] * rgba[..., 3:]
    fade = 1 - ease_io(prog(tl, 3.35, 3.97))
    return np.clip(img * fade, 0, 1)


# ---------------------------------------------------------------- frame dispatch

def render_frame(fi):
    t = (fi + 0.5) / FPS
    for j, sg in enumerate(SEGS):
        if sg["t0"] <= t < sg["t0"] + sg["d"] or j == len(SEGS) - 1:
            tl = t - sg["t0"]
            nxt = SEGS[j + 1] if j + 1 < len(SEGS) else None
            if sg["kind"] == "intro":
                img = render_intro(tl, fi)
            elif sg["kind"] == "stamp":
                img = render_stamp(tl, fi)
            else:
                img = render_shot(sg, tl, fi, nxt)
            break
    img = add_grain(img, fi)
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8).tobytes()


def init(fd):
    global FRAMES_DIR
    FRAMES_DIR = fd


def main():
    fd, out = sys.argv[1], sys.argv[2]
    frames = range(NFRAMES)
    if "--frames" in sys.argv:
        sel = [int(x) for x in sys.argv[sys.argv.index("--frames") + 1].split(",")]
        init(fd)
        for f in sel:
            Image.frombytes("RGB", (W, H), render_frame(f)).save(f"{out}_{f:04d}.jpg", quality=90)
        return
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "15",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    with Pool(4, initializer=init, initargs=(fd,)) as pool:
        for n, buf in enumerate(pool.imap(render_frame, frames, chunksize=3)):
            ff.stdin.write(buf)
            if n % 60 == 0:
                print(f"frame {n}/{NFRAMES}", flush=True)
    ff.stdin.close()
    ff.wait()


if __name__ == "__main__":
    main()
