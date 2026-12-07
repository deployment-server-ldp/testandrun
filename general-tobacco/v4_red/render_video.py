"""Render picture for v4 RED (bright, red-theme revision of v4 Blueprint).  usage: python3 render_video.py FRAMES_DIR OUT.mp4 [--frames a,b]"""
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
RED = np.array(E.RED, np.float32)
PAPER = np.array(E.PAPER, np.float32)
WHITE = np.array([0.97, 0.98, 1.0], np.float32)
F_BRAND = "/usr/share/fonts/opentype/inter/InterDisplay-Black.otf"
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


# ------------------------------------------------------------ red-ink line art (bright)

def edges(img):
    g = img.mean(2)
    small = Image.fromarray((g * 255).astype(np.uint8)).resize((W // 2, H // 2), Image.BILINEAR)
    small = small.filter(ImageFilter.GaussianBlur(1.0))
    a = np.asarray(small, np.float32) / 255
    gx = np.zeros_like(a)
    gy = np.zeros_like(a)
    gx[:, 1:-1] = a[:, 2:] - a[:, :-2]
    gy[1:-1] = a[2:] - a[:-2]
    mag = np.clip((np.sqrt(gx ** 2 + gy ** 2) - 0.035) / 0.12, 0, 1)
    e = Image.fromarray((mag * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)
    core = np.asarray(e, np.float32)[..., None] / 255
    soft = np.asarray(e.filter(ImageFilter.GaussianBlur(3)), np.float32)[..., None] / 255
    return core, soft


def redline_of(img):
    """Footage as a red-ink technical drawing on warm white paper."""
    core, soft = edges(blur(img, 1.6))
    paper = PAPER * (0.97 + 0.03 * img.mean(2, keepdims=True))
    out = paper * (1 - soft * 0.35) + RED * soft * 0.35
    out = out * (1 - core) + RED * core
    return np.clip(out, 0, 1)


# ------------------------------------------------------------ text

@lru_cache(maxsize=16)
def font(path, size):
    return ImageFont.truetype(path, size)


def comp(img, a, col):
    return img * (1 - a) + col * a


GLYPHS = "ABCDEFGHJKLMNPRSTUVWXYZ0123456789#/%+<>"


def scramble(text, q, seed):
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


def soft_shadow(a, r=10):
    return np.asarray(Image.fromarray((a[..., 0] * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(r)), np.float32)[..., None] / 255


def callout(img, g):
    """Red label: target ring + leader line + crimson plate with decoded white text."""
    for b0, b1, text, (tx, ty) in E.LABELS:
        t0, t1 = b0 * E.BEAT + 0.3, b1 * E.BEAT - 0.25
        if not (t0 <= g < t1 + 0.3):
            continue
        t = g - t0
        vis = 1 - eio(prog(g, t1 - 0.1, t1 + 0.25))
        px, py = tx * W, ty * H
        a = np.zeros((H, W, 1), np.float32)
        r = lerp(70, 34, eo(prog(t, 0.0, 0.4)))
        d = np.sqrt((XX - px) ** 2 + (YY - py) ** 2)[..., None]
        ring = np.clip(1 - np.abs(d - r) / 2.0, 0, 1) * eo(prog(t, 0.0, 0.25))
        dot = (d < 7).astype(np.float32) * eo(prog(t, 0.1, 0.3))
        a = np.maximum(a, ring + dot)
        lx0, ly0 = px - r * 0.7, py + r * 0.7
        ex, ey = 120, H * 0.80 - 60
        q1 = eo(prog(t, 0.15, 0.45))
        q2 = eo(prog(t, 0.35, 0.7))
        L = Image.new("L", (W, H), 0)
        dr = ImageDraw.Draw(L)
        mx, my = lerp(lx0, ex + 300, q1), lerp(ly0, ey, q1)
        dr.line([(lx0, ly0), (mx, my)], fill=255, width=4)
        if q2 > 0:
            dr.line([(ex + 300, ey), (lerp(ex + 300, ex - 56, q2), ey)], fill=255, width=4)
        a = np.maximum(a, np.asarray(L, np.float32)[..., None] / 255)
        s = scramble(text, prog(t, 0.45, 1.05), int(g * 30))
        size = 74 if len(text) <= 12 else 62
        ta, w = text_alpha(s, F_MONO_B, size, ex - 30, ey - 26)
        f = font(F_MONO_B, size)
        full_w = f.getlength(text)
        plate = np.zeros((H, W, 1), np.float32)
        pw = (full_w + 52) * eo(prog(t, 0.4, 0.75))
        plate[int(ey - 26 - size * 0.98):int(ey - 6), int(ex - 56):int(ex - 56 + pw)] = 1
        img = img * (1 - soft_shadow(plate, 14) * 0.35 * vis)
        img = comp(img, a * vis, RED)
        img = comp(img, np.clip(soft_shadow(a, 3) - a, 0, 1) * 0.5 * vis, PAPER)  # white halo keeps lines readable
        img = comp(img, a * vis, RED)
        img = comp(img, plate * 0.96 * vis, RED)
        img = comp(img, ta * vis, PAPER)
    return img


# ------------------------------------------------------------ brand: intro + end logo

def brand_band(img, t_in, t_lock, t_out, g, yc, big=128, sub_seed=0):
    """Crimson band wipes in, white Black-weight brand rises inside it, KARACHI decodes under it."""
    if g < t_in or (t_out is not None and g > t_out + 0.5):
        return img
    q_in = eo(prog(g, t_in, t_in + 0.45))
    q_out = ei3(prog(g, t_out, t_out + 0.45)) if t_out is not None else 0.0
    bh = big * 2 + 150
    y0, y1 = int(yc - bh / 2), int(yc + bh / 2)
    x_a = W * q_out
    x_b = W * q_in
    band = np.zeros((H, W, 1), np.float32)
    if x_b > x_a:
        band[y0:y1, int(x_a):int(x_b)] = 1
    hit = math.exp(-max(0, g - t_lock) * 5) if g >= t_lock else 0
    img = img * (1 - soft_shadow(band, 22) * 0.35)
    img = comp(img, band * 0.95, RED + (1 - RED) * hit * 0.25)
    f = font(F_BRAND, big)
    L = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(L)
    for k, (word, yb) in enumerate((("GENERAL", yc - 20), ("TOBACCO", yc - 20 + big * 1.02))):
        rq = eoc(prog(g, t_in + 0.25 + 0.12 * k, t_lock + 0.05 * k))
        d.text((W / 2, yb + (1 - rq) * big * 1.1), word, font=f, fill=int(255 * min(1, rq * 1.5)), anchor="ms")
    ta = np.asarray(L, np.float32)[..., None] / 255
    ta = ta * band  # masked by the band
    img = comp(img, ta, PAPER)
    ka, _ = text_alpha(scramble("KARACHI", prog(g, t_lock + 0.1, t_lock + 0.8), int(g * 30) + sub_seed), F_MONO_B, 40,
                       W / 2, y1 - 26, tracking=22, anchor="ms")
    img = comp(img, ka * band * 0.95, PAPER)
    # white rule under the brand
    rule = np.zeros((H, W, 1), np.float32)
    rw = 230 * eo(prog(g, t_lock, t_lock + 0.4))
    yr = int(yc - 20 + big * 1.02 + 30)
    rule[yr:yr + 4, int(W / 2 - rw):int(W / 2 + rw)] = 1
    img = comp(img, rule * band, PAPER)
    return img


# ------------------------------------------------------------ shots

def src_time(sh, tl):
    return min(sh["s"] + clamp(tl / sh["d"], 0, 1.0) * (sh["e"] - sh["s"]), sh["e"] - 1.0 / FPS)


def footage(sh, tl, extra_z=1.0, dx=0.0, dy=0.0):
    u = tl / sh["d"]
    p = cam_at(sh["cam"], clamp(u, -0.1, 1.1))
    t = min(max(src_time(sh, tl), 0), (NSRC - 1) / FPS)
    return grade(warp(src_frame(t), p, zoom_fix(sh["i"], sh["cam"]), extra_z, dx, dy))


def core(idx, tl):
    return footage(E.SHOTS[idx], tl)


# ------------------------------------------------------------ transitions (all bright)

TDUR = {"redline": 9, "scan": 12, "slide": 11, "sweep": 12}
PRE = 7


def transition(kind, A, B, k):
    n = TDUR[kind]
    q = prog(k, 0, n)
    if kind == "redline":
        e = eio(q)
        return np.clip(redline_of(B) * (1 - e) + B * e, 0, 1)
    if kind == "scan":
        sy = lerp(-20, H + 20, eio(q))
        m = (YY < sy)[..., None].astype(np.float32)
        out = A * (1 - m) + B * m
        ink = np.clip(1 - (sy - YY) / 240, 0, 1)[..., None] * m
        out = out * (1 - ink * 0.8) + redline_of(B) * ink * 0.8
        band = np.exp(-((YY - sy) / 5.0) ** 2)[..., None]
        glow = np.exp(-((YY - sy) / 60.0) ** 2)[..., None]
        out = comp(out, band, RED)
        return np.clip(out + glow * 0.15, 0, 1)
    if kind == "slide":
        e = eio(q)
        off = int((1 - e) * H)
        out = A.copy()
        half = W // 2
        if off < H:
            out[: H - off, :half] = B[off:, :half]
            out[off:, half:] = B[: H - off, half:]
        seam = np.zeros((H, W, 1), np.float32)
        seam[:, half - 3:half + 3] = 1 - q
        return comp(out, seam, RED)
    if kind == "sweep":
        pos = lerp(-0.35, 1.4, eio(q)) * (W + 0.5 * H)
        s = XX + 0.5 * YY
        m = np.clip((pos - s) / 30 + 0.5, 0, 1)[..., None]
        out = A * (1 - m) + B * m
        red_band = np.clip(1 - np.abs(s - pos + 40) / 36, 0, 1)[..., None]
        white = np.exp(-((s - pos + 110) / 50.0) ** 2)[..., None]
        out = np.clip(out + white * 0.6, 0, 1)
        return comp(out, red_band, RED)
    return B


def pre_redline(img, k_out):
    e = eio(1 - k_out / PRE)
    return np.clip(img * (1 - e) + redline_of(img) * e, 0, 1)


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
    if nxt is not None and nxt["tin"] == "redline" and k_out < PRE:
        img = pre_redline(img, k_out)
    tin = sh["tin"]
    if tin and k < TDUR[tin] + 1:
        if tin == "redline":
            img = transition(tin, None, img, k)
        else:
            prev = E.SHOTS[idx - 1]
            img = transition(tin, core(idx - 1, prev["d"] + tl), img, k)
    # intro brand over the opening shot, end logo over the quality-check shot
    img = brand_band(img, 0.15, E.TITLE_LOCK, E.TITLE_LOCK + 1.6, t, H * 0.45)
    img = brand_band(img, E.LOGO_IN, E.LOGO_HIT, None, t, H * 0.24, big=118, sub_seed=7)
    img = callout(img, t)
    # end: fade to warm white, not black
    img = comp(img, np.full((H, W, 1), eio(prog(t, E.TOTAL - 0.7, E.TOTAL - 0.03)), np.float32), PAPER)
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
