"""Render picture for v5 "WHITE CARD".  usage: python3 render_video.py FRAMES_DIR OUT.mp4 [--frames a,b]

Editorial gallery look: shots arrive as white-bordered photo cards that tilt in (3D) and expand to full frame,
staggered strip splits, a light zoom push and hard beat cuts. Process labels are white pills with red Black-weight
words revealed by a red wipe bar. Intro / end logo on a floating white card. Bright throughout; ends on white.
Quality: lossless PNG source, one LANCZOS resample from source pixels, no grain, single CRF 16 encode.
"""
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
NSRC = 1150
NSLOW = 108
NFRAMES = int(round(E.TOTAL * FPS))
RED = np.array(E.RED, np.float32)
PAPER = np.array(E.PAPER, np.float32)
INK = np.array([0.13, 0.12, 0.12], np.float32)
F_BLACK = "/usr/share/fonts/opentype/inter/InterDisplay-Black.otf"
F_SEMI = "/usr/share/fonts/opentype/inter/InterDisplay-SemiBold.otf"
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


def eback(t, s=1.4):
    t = clamp(t) - 1
    return 1 + t * t * ((s + 1) * t + s)


def ei3(t):
    return clamp(t) ** 3


def to_pil(img):
    return Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8))


def to_np(p):
    return np.asarray(p, np.float32) / 255.0


def comp(img, a, col):
    return img * (1 - a) + col * a


# ------------------------------------------------------------ source / camera

@lru_cache(maxsize=40)
def load_src(i, d=""):
    n = NSLOW if d else NSRC
    i = int(max(0, min(n - 1, i)))
    return np.asarray(Image.open(os.path.join(FRAMES_DIR + d, f"{i + 1:05d}.png")).convert("RGB"))


def src_frame(t, d=""):
    return load_src(int(round(t * E.SRC_FPS)), d).astype(np.float32) / 255


def warp(img, cx, cy, z):
    z = max(1.0, z)
    cw, ch = SW / z, SH / z
    x0 = min(max(cx * SW - cw / 2, 0), SW - cw)
    y0 = min(max(cy * SH - ch / 2, 0), SH - ch)
    out = to_pil(img).resize((W, H), Image.LANCZOS, box=(x0, y0, x0 + cw, y0 + ch))
    return to_np(out.filter(ImageFilter.UnsharpMask(radius=1.3, percent=55, threshold=3)))


def punch(img, z):
    if z <= 1.001:
        return img
    cw, ch = W / z, H / z
    return to_np(to_pil(img).resize((W, H), Image.BICUBIC, box=((W - cw) / 2, (H - ch) / 2, (W + cw) / 2, (H + ch) / 2)))


def blur(img, r):
    if r < 0.4:
        return img
    return to_np(to_pil(img).filter(ImageFilter.GaussianBlur(r)))


# ------------------------------------------------------------ look: clean gallery white, rich product red

_rad = np.sqrt(((XX - W / 2) / (W * 0.62)) ** 2 + ((YY - H / 2) / (H * 0.62)) ** 2)
VIGNETTE = np.clip(1.0 - 0.2 * np.clip(_rad - 0.45, 0, None) ** 1.6, 0.5, 1.0)[..., None].astype(np.float32)
del _rad


def grade(x):
    x = np.clip(x, 0, 1)
    sm = x * x * (3 - 2 * x)
    x = x + (sm - x) * 0.22                     # gentle contrast
    lum = x[..., 0:1] * 0.2126 + x[..., 1:2] * 0.7152 + x[..., 2:3] * 0.0722
    x = lum + (x - lum) * 1.06
    x = x * np.array([1.01, 1.0, 0.985], np.float32)   # a touch warm
    x = np.clip(x, 0, 1)
    x = np.minimum(x, 0.97 + (x - 0.97) * 0.4)
    return np.clip(x * VIGNETTE, 0, 1)


def footage(sh, tl):
    u = clamp(tl / sh["d"], -0.1, 1.1)
    e = eio(u) * 0.6 + u * 0.4
    (c0, c1), (z0, z1) = sh["cam"]["c"], sh["cam"]["z"]
    t = sh["s"] + clamp(tl / sh["d"]) * (sh["e"] - sh["s"])
    t = min(t, sh["e"])
    d = "_slow" if sh["cam"].get("slow") else ""
    return grade(warp(src_frame(t, d), lerp(c0[0], c1[0], e), lerp(c0[1], c1[1], e), lerp(z0, z1, e)))


def core(idx, tl):
    return footage(E.SHOTS[idx], tl)


# ------------------------------------------------------------ card helper

def rounded_mask(w, h, r, scale=2):
    m = Image.new("L", (w * scale, h * scale), 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, w * scale - 1, h * scale - 1), r * scale, fill=255)
    return m.resize((w, h), Image.LANCZOS)


def place_card(bg, card_rgb, card_a, cx, cy, s, rot, shadow=0.35, alpha=1.0):
    """Scale + rotate an RGB card (PIL) with alpha (PIL L) and composite it centred at (cx, cy)."""
    w, h = card_rgb.size
    nw, nh = max(2, int(w * s)), max(2, int(h * s))
    c = card_rgb.resize((nw, nh), Image.BICUBIC)
    a = card_a.resize((nw, nh), Image.BICUBIC)
    if abs(rot) > 0.01:
        c = c.rotate(rot, Image.BICUBIC, expand=True)
        a = a.rotate(rot, Image.BICUBIC, expand=True)
    x0, y0 = int(round(cx - c.width / 2)), int(round(cy - c.height / 2))
    A = Image.new("L", (W, H), 0)
    A.paste(a, (x0, y0))
    C = Image.new("RGB", (W, H), 0)
    C.paste(c, (x0, y0))
    an = to_np(A)[..., None] * alpha
    if shadow > 0:
        sh = Image.new("L", (W, H), 0)
        sh.paste(a, (x0 + 6, y0 + 26))
        sh = to_np(sh.filter(ImageFilter.GaussianBlur(28)))[..., None]
        bg = bg * (1 - sh * shadow * alpha)
    return bg * (1 - an) + to_np(C) * an


# ------------------------------------------------------------ transitions (bright)

TDUR = {"card": 15, "split": 14, "zoom": 10, "cut": 3}


def transition(kind, A, B, k):
    n = TDUR[kind]
    q = prog(k, 0, n)
    if kind == "cut":  # beat cut with a tiny settle
        return punch(B, 1 + 0.035 * (1 - eoc(q)))
    if kind == "card":
        e_rise = eoc(prog(q, 0.0, 0.55))
        e_grow = eio(prog(q, 0.35, 1.0))
        bgd = blur(punch(A, 1 + 0.07 * eio(q)), 6 * eio(prog(q, 0, 0.5)))
        bgd = bgd * (1 - 0.12 * eio(q)) + PAPER * 0.12 * eio(q)
        s = lerp(0.6, 1.0, e_grow)
        bw = int(lerp(22, 0, e_grow) / max(s, 0.1))
        r = int(lerp(46, 0, e_grow) / max(s, 0.1))
        cw, ch = W + 2 * bw, H + 2 * bw
        card = Image.new("RGB", (cw, ch), tuple(int(v * 255) for v in PAPER))
        card.paste(to_pil(B), (bw, bw))
        mask = rounded_mask(cw // 2, ch // 2, max(r // 2, 0)).resize((cw, ch), Image.BILINEAR) if r > 1 else Image.new("L", (cw, ch), 255)
        cy = lerp(H * 1.25, H / 2, e_rise)
        rot = lerp(-8, 0, eoc(prog(q, 0.0, 0.85)))
        out = place_card(bgd, card, mask, W / 2, cy, s, rot, shadow=0.45 * (1 - e_grow))
        return np.clip(out, 0, 1)
    if kind == "split":
        out = A.copy()
        edges = np.zeros((H, W, 1), np.float32)
        for i in range(3):
            x0, x1 = i * W // 3, (i + 1) * W // 3
            p = eoc(prog(q, 0.12 * i, 0.12 * i + 0.62))
            off = int((1 - p) * H) * (1 if i % 2 == 0 else -1)
            if off >= 0:
                out[off:, x0:x1] = B[: H - off, x0:x1]
                if 0 < off < H:
                    edges[max(off - 5, 0):off + 5, x0:x1] = 1 - p
            else:
                o = -off
                out[: H - o, x0:x1] = B[o:, x0:x1]
                edges[max(H - o - 5, 0):H - o + 5, x0:x1] = 1 - p
        gap = np.zeros((H, W, 1), np.float32)
        for xg in (W // 3, 2 * W // 3):
            gap[:, xg - 3:xg + 3] = 1 - eio(prog(q, 0.6, 1.0))
        out = comp(out, np.maximum(edges, gap), PAPER)
        return np.clip(out, 0, 1)
    if kind == "zoom":
        def zb(img, z, s):
            acc = np.zeros_like(img)
            for j in range(5):
                acc += punch(img, z * (1 + s * j / 4))
            return acc / 5
        if q < 0.5:
            u = eio(q * 2)
            out = zb(A, 1 + 0.32 * u, 0.06 * u)
        else:
            u = eio((q - 0.5) * 2)
            out = zb(B, 1.28 - 0.28 * u, 0.06 * (1 - u))
        return np.clip(out + math.exp(-((q - 0.5) / 0.16) ** 2) * 0.15, 0, 1)
    return B


# ------------------------------------------------------------ labels: white pill, red word, red wipe bar

@lru_cache(maxsize=16)
def font(path, size):
    return ImageFont.truetype(path, size)


def label(img, sh, g):
    text = sh["label"]
    if not text:
        return img
    t_in = sh["t0"] + (0.45 if sh["tin"] in ("card", "split") else 0.25)
    t_out = sh["t0"] + sh["d"] - 0.3
    if sh["i"] == len(E.SHOTS) - 1:
        t_out = E.LOGO_HIT + 0.6
    if not (t_in <= g < t_out + 0.35):
        return img
    t = g - t_in
    size = 74 if len(text) <= 13 else 66
    f = font(F_BLACK, size)
    tw = f.getlength(text)
    bullet = 22
    pw_full = tw + 2 * 54 + bullet + 26
    ph = 128
    cx, cy = W / 2, H * 0.855
    grow = eback(prog(t, 0.0, 0.42), 1.2) * (1 - eio(prog(g, t_out, t_out + 0.3)))
    pw = max(ph * min(1, grow * 3), pw_full * grow)
    hgt = ph * min(1.0, eoc(prog(t, 0.0, 0.18))) * (1 - ei3(prog(g, t_out + 0.18, t_out + 0.35)))
    if hgt < 2:
        return img
    x0, x1 = cx - pw / 2, cx + pw / 2
    y0, y1 = cy - hgt / 2, cy + hgt / 2
    M = Image.new("L", (W * 2, H * 2) if False else (W, H), 0)
    ImageDraw.Draw(M).rounded_rectangle((x0, y0, x1, y1), hgt / 2, fill=255)
    pill = to_np(M.filter(ImageFilter.GaussianBlur(0.6)))[..., None]
    shadow = to_np(M.filter(ImageFilter.GaussianBlur(18)))[..., None]
    img = img * (1 - shadow * 0.28)
    img = comp(img, pill * 0.97, PAPER)
    # contents (masked by pill)
    lx = cx - pw_full / 2 + 54
    T = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(T)
    bq = eback(prog(t, 0.22, 0.42), 2.0)
    if bq > 0:
        b = bullet * bq / 2
        d.rectangle((lx + bullet / 2 - b, cy - b, lx + bullet / 2 + b, cy + b), fill=255)
    tx = lx + bullet + 26
    d.text((tx, cy + size * 0.36), text, font=f, fill=255, anchor="ls")
    ta = to_np(T)[..., None]
    wipe = lerp(tx - 10, tx + tw + 10, eio(prog(t, 0.28, 0.72)))
    vis = ((XX < wipe) | (XX < tx - 4))[..., None].astype(np.float32)
    img = comp(img, ta * vis * pill, RED)
    # the wipe bar itself (red) while travelling
    if 0.28 < t < 0.8:
        bar_a = np.exp(-((XX - wipe) / 5.0) ** 2)[..., None] * (np.abs(YY - cy) < size * 0.55)[..., None]
        img = comp(img, bar_a * pill * (1 - prog(t, 0.68, 0.8)), RED)
    return img


# ------------------------------------------------------------ brand card (intro + end logo)

CARD_W, CARD_H = 860, 470


def brand_card(img, g, t_in, t_lock, t_out, cy):
    if g < t_in or (t_out is not None and g > t_out + 0.45):
        return img
    t = g - t_in
    card = Image.new("RGB", (CARD_W, CARD_H), tuple(int(v * 255) for v in PAPER))
    d = ImageDraw.Draw(card)
    red = tuple(int(v * 255) for v in RED)
    f = font(F_BLACK, 128)
    # letters rise one by one, clipped by the card
    for word, yb, k0 in (("GENERAL", 176, 0.15), ("TOBACCO", 306, 0.3)):
        x = CARD_W / 2 - f.getlength(word) / 2
        for j, c in enumerate(word):
            rq = eoc(prog(g, t_in + k0 + 0.035 * j, t_lock + 0.035 * j))
            if rq > 0:
                d.text((x, yb + (1 - rq) * 150), c, font=f, fill=red, anchor="ls")
            x += f.getlength(c)
    rw = 300 * eo(prog(g, t_lock, t_lock + 0.45))
    d.rectangle((CARD_W / 2 - rw, 340, CARD_W / 2 + rw, 345), fill=red)
    kq = eoc(prog(g, t_lock + 0.15, t_lock + 0.7))
    if kq > 0:
        fk = font(F_SEMI, 40)
        tr = lerp(34, 20, kq)
        word = "KARACHI"
        wsum = sum(fk.getlength(c) for c in word) + tr * (len(word) - 1)
        x = CARD_W / 2 - wsum / 2
        ink = tuple(int(255 * (v + (1 - v) * (1 - kq))) for v in INK)
        for c in word:
            d.text((x, 410), c, font=fk, fill=ink, anchor="ls")
            x += fk.getlength(c) + tr
    mask = rounded_mask(CARD_W, CARD_H, 40)
    e_in = eoc(prog(t, 0.0, 0.6))
    s = lerp(0.82, 1.0, eback(prog(t, 0.0, 0.6), 1.1))
    rot = lerp(6, 0, e_in)
    y = cy + (1 - e_in) * 160
    alpha = e_in
    if t_out is not None:
        o = ei3(prog(g, t_out, t_out + 0.4))
        y -= o * 220
        s *= 1 + 0.06 * o
        alpha *= 1 - o
    hit = math.exp(-max(0.0, g - t_lock) * 6) if g >= t_lock else 0.0
    s *= 1 + 0.025 * hit
    return place_card(img, card, mask, W / 2, y, s, rot, shadow=0.4, alpha=alpha)


# ------------------------------------------------------------ frame

def render_frame(fi):
    t = (fi + 0.5) / FPS
    idx = max(i for i, s in enumerate(E.SHOTS) if s["t0"] <= t)
    sh = E.SHOTS[idx]
    tl = t - sh["t0"]
    k = tl * FPS
    img = core(idx, tl)
    tin = sh["tin"]
    if tin and k < TDUR[tin] + 1:
        prev = E.SHOTS[idx - 1]
        A = core(idx - 1, prev["d"] + tl) if tin != "cut" else None
        img = transition(tin, A, img, k)
    img = label(img, sh, t)
    img = brand_card(img, t, E.TITLE_IN, E.TITLE_LOCK, E.TITLE_OUT, H * 0.42)
    img = brand_card(img, t, E.LOGO_IN, E.LOGO_HIT, None, H * 0.40)
    img = comp(img, np.full((H, W, 1), eio(prog(t, E.TOTAL - 0.6, E.TOTAL - 0.03)), np.float32), PAPER)
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8).tobytes()


def init(fd):
    global FRAMES_DIR
    FRAMES_DIR = fd


def main():
    fd, out = sys.argv[1], sys.argv[2]
    if "--frames" in sys.argv:
        init(fd)
        for f in [int(x) for x in sys.argv[sys.argv.index("--frames") + 1].split(",")]:
            Image.frombytes("RGB", (W, H), render_frame(f)).save(f"{out}_{f:04d}.jpg", quality=92)
        return
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-tune", "film",
                           "-profile:v", "high", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    with Pool(4, initializer=init, initargs=(fd,)) as pool:
        for n, buf in enumerate(pool.imap(render_frame, range(NFRAMES), chunksize=2)):
            ff.stdin.write(buf)
            if n % 60 == 0:
                print(f"frame {n}/{NFRAMES}", flush=True)
    ff.stdin.close()
    ff.wait()


if __name__ == "__main__":
    main()
