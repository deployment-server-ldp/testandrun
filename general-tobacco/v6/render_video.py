"""Render picture for v6 "LAUNCH" (HLP 250).  usage: python3 render_video.py SHOTS_DIR OUT.mp4 [--frames a,b]

Product-launch look: the machine name HLP 250 opens as giant type with the footage running inside the letters, then
the type zooms through to full frame. Transitions: the next process word in giant type as a window that scales open
("type"), horizontal shutter slices with red leading edges ("slice"), a frosted-glass band sweep ("glass"),
beat cuts, and a bright freeze on the finished packs. Labels: frosted-glass plate, red bracket, red word.
Bright throughout; ends on white. Quality: PNG sources, one LANCZOS resample, no grain, single CRF 16 encode.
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
SW, SH = 1080, 1920
NFRAMES = int(round(E.TOTAL * FPS))
RED = np.array(E.RED, np.float32)
PAPER = np.array(E.PAPER, np.float32)
INK = np.array([0.12, 0.12, 0.13], np.float32)
F_BLACK = "/usr/share/fonts/opentype/inter/InterDisplay-Black.otf"
F_SEMI = "/usr/share/fonts/opentype/inter/InterDisplay-SemiBold.otf"
SHOTS_DIR = None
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


def eic(t):
    return clamp(t) ** 3


def eback(t, s=1.4):
    t = clamp(t) - 1
    return 1 + t * t * ((s + 1) * t + s)


def to_pil(img):
    return Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8))


def to_np(p):
    return np.asarray(p, np.float32) / 255.0


def comp(img, a, col):
    return img * (1 - a) + col * a


@lru_cache(maxsize=24)
def font(path, size):
    return ImageFont.truetype(path, size)


def blur(img, r):
    if r < 0.4:
        return img
    return to_np(to_pil(img).filter(ImageFilter.GaussianBlur(r)))


# ------------------------------------------------------------ footage

@lru_cache(maxsize=None)
def shot_count(name):
    return len([f for f in os.listdir(os.path.join(SHOTS_DIR, name)) if f.endswith(".png")])


@lru_cache(maxsize=48)
def load(name, i):
    return Image.open(os.path.join(SHOTS_DIR, name, f"{i + 1:05d}.png")).convert("RGB")


def grade(x):
    x = np.clip(x, 0, 1)
    sm = x * x * (3 - 2 * x)
    x = x + (sm - x) * 0.25
    lum = x[..., 0:1] * 0.2126 + x[..., 1:2] * 0.7152 + x[..., 2:3] * 0.0722
    x = lum + (x - lum) * 1.12
    x = x + (1 - lum) ** 3 * np.array([-0.008, 0.0, 0.02], np.float32)   # clean cool shadows
    x = np.clip(x, 0, 1)
    x = np.minimum(x, 0.975 + (x - 0.975) * 0.4)
    return np.clip(x * VIGNETTE, 0, 1)


_rad = np.sqrt(((XX - W / 2) / (W * 0.62)) ** 2 + ((YY - H / 2) / (H * 0.62)) ** 2)
VIGNETTE = np.clip(1.0 - 0.18 * np.clip(_rad - 0.45, 0, None) ** 1.6, 0.5, 1.0)[..., None].astype(np.float32)
del _rad


def footage(sh, tl):
    n = shot_count(sh["name"])
    u = clamp(tl / sh["d"], -0.15, 1.15)
    i = int(round(clamp(tl / sh["d"]) * (n - 1)))
    e = eio(clamp(u)) * 0.6 + clamp(u) * 0.4
    (x0, y0, z0), (x1, y1, z1) = sh["crop"]
    cx, cy, z = lerp(x0, x1, e), lerp(y0, y1, e), lerp(z0, z1, e)
    z = max(1.0, z)
    cw, ch = SW / z, SH / z
    bx = min(max(cx * SW - cw / 2, 0), SW - cw)
    by = min(max(cy * SH - ch / 2, 0), SH - ch)
    out = load(sh["name"], i).resize((W, H), Image.LANCZOS, box=(bx, by, bx + cw, by + ch))
    if z > 1.08:
        out = out.filter(ImageFilter.UnsharpMask(radius=1.2, percent=40, threshold=3))
    return grade(to_np(out))


def core(idx, tl):
    return footage(E.SHOTS[idx], tl)


# ------------------------------------------------------------ type matte

def word_matte(text, size, cx, cy, scale=1.0, tracking=0, line_gap=0.0):
    """Alpha of (multi-line) giant type, scaled about (cx, cy)."""
    lines = text.split("\n")
    f = font(F_BLACK, size)
    L = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(L)
    asc = size * 0.73
    tot = len(lines) * asc + (len(lines) - 1) * size * line_gap
    y = cy - tot / 2 + asc
    for ln in lines:
        wsum = sum(f.getlength(c) for c in ln) + tracking * (len(ln) - 1)
        x = cx - wsum / 2
        for c in ln:
            d.text((x, y), c, font=f, fill=255, anchor="ls")
            x += f.getlength(c) + tracking
        y += asc + size * line_gap
    if abs(scale - 1) > 1e-3:
        cw, ch = W / scale, H / scale
        L = L.resize((W, H), Image.BICUBIC, box=(cx - cw / 2 * (cx / (W / 2)), cy - ch / 2 * (cy / (H / 2)),
                                                 cx - cw / 2 * (cx / (W / 2)) + cw, cy - ch / 2 * (cy / (H / 2)) + ch))
    return to_np(L)[..., None]


def fit_size(text, max_w, base=600):
    f = font(F_BLACK, base)
    w = max(f.getlength(ln) for ln in text.split("\n"))
    return int(base * max_w / w)


def matte_comp(bg, fg, m, strength=1.0):
    """Footage-in-type over paper: soft drop shadow + thin red outline so the letters read on white."""
    mp = Image.fromarray((np.clip(m[..., 0], 0, 1) * 255).astype(np.uint8))
    sh = to_np(mp.transform((W, H), Image.AFFINE, (1, 0, -8, 0, 1, -18)).filter(ImageFilter.GaussianBlur(16)))[..., None]
    ol = np.clip(to_np(mp.filter(ImageFilter.MaxFilter(7)))[..., None] - m, 0, 1)
    out = bg * (1 - sh * 0.32 * strength)
    out = out * (1 - m) + fg * m
    return comp(out, ol * 0.95 * strength, RED)


# ------------------------------------------------------------ transitions

TDUR = {"type": 16, "slice": 12, "glass": 14, "cut": 3, "freeze": 8}


def transition(kind, sh, A, B, k):
    n = TDUR[kind]
    q = prog(k, 0, n)
    if kind == "cut":
        return punch(B, 1 + 0.035 * (1 - eoc(q)))
    if kind == "freeze":
        return np.clip(punch(B, 1 + 0.04 * (1 - eoc(q))) + 0.22 * (1 - eoc(q)), 0, 1)
    if kind == "type":
        word = sh["label"].replace(" ", "\n")
        size = fit_size(word, W * 0.9)
        size = min(size, 420)
        # word window appears (letters at full size), then scales open to full frame
        appear = eoc(prog(q, 0.0, 0.3))
        sc = 1 + 30 * eic(prog(q, 0.35, 1.0))
        m = word_matte(word, size, W / 2, H * 0.5, sc, tracking=-4, line_gap=0.08)
        m = m * appear
        m = np.maximum(m, eio(prog(q, 0.8, 1.0)))
        bg = comp(A, np.full((H, W, 1), 0.82 * eoc(prog(q, 0.0, 0.3)), np.float32), PAPER)   # outgoing shot washes to white
        return np.clip(matte_comp(bg, B, m, 1 - eio(prog(q, 0.55, 0.85))), 0, 1)
    if kind == "slice":
        out = A.copy()
        red = np.zeros((H, W, 1), np.float32)
        nb = 8
        bh = H // nb
        for i in range(nb):
            y0, y1 = i * bh, (i + 1) * bh if i < nb - 1 else H
            st = 0.05 * (i if i % 2 == 0 else nb - i)
            p = eoc(prog(q, st, st + 0.6))
            off = int(round((1 - p) * W))
            if i % 2 == 0:          # from the right
                if off < W:
                    out[y0:y1, off:] = B[y0:y1, : W - off]
                    red[y0:y1, max(off - 6, 0):off + 2] = 1 - p
            else:                    # from the left
                if off < W:
                    out[y0:y1, : W - off] = B[y0:y1, off:]
                    red[y0:y1, max(W - off - 2, 0):W - off + 6] = 1 - p
        return np.clip(comp(out, red, RED), 0, 1)
    if kind == "glass":
        pos = lerp(-0.25, 1.25, eio(q)) * H
        band = 260
        m = np.clip((pos - YY) / 40 + 0.5, 0, 1)[..., None]          # revealed above the band's leading edge
        out = A * (1 - m) + B * m
        g = np.exp(-((YY - pos + band / 2) / (band / 2)) ** 4)[..., None]
        frost = blur(out, 22) * 0.6 + PAPER * 0.4
        out = out * (1 - g) + frost * g
        edge = np.exp(-((YY - pos) / 3.0) ** 2)[..., None] + np.exp(-((YY - pos + band) / 3.0) ** 2)[..., None]
        return np.clip(comp(out, edge * 0.9, RED), 0, 1)
    return B


def punch(img, z):
    if z <= 1.001:
        return img
    cw, ch = W / z, H / z
    return to_np(to_pil(img).resize((W, H), Image.BICUBIC, box=((W - cw) / 2, (H - ch) / 2, (W + cw) / 2, (H + ch) / 2)))


# ------------------------------------------------------------ labels: frosted glass plate, red bracket, red word

def rounded(x0, y0, x1, y1, r, blur_r=0.7):
    M = Image.new("L", (W, H), 0)
    if x1 - x0 > 2 and y1 - y0 > 2:
        ImageDraw.Draw(M).rounded_rectangle((x0, y0, x1, y1), min(r, (y1 - y0) / 2, (x1 - x0) / 2), fill=255)
    return M.filter(ImageFilter.GaussianBlur(blur_r)), to_np(M.filter(ImageFilter.GaussianBlur(blur_r)))[..., None]


def label(img, sh, g, nxt):
    text = sh["label"]
    if not text:
        return img
    # a label spanning consecutive shots (DISCHARGE) is drawn once across both
    prev = E.SHOTS[sh["i"] - 1] if sh["i"] > 0 else None
    first = sh
    while prev is not None and prev["label"] == text:
        first = prev
        prev = E.SHOTS[first["i"] - 1] if first["i"] > 0 else None
    last = sh
    while last["i"] + 1 < len(E.SHOTS) and E.SHOTS[last["i"] + 1]["label"] == text:
        last = E.SHOTS[last["i"] + 1]
    lead = {"type": 0.55, "glass": 0.4, "slice": 0.35}.get(first["tin"], 0.15)
    t_in = first["t0"] + lead
    t_out = last["t0"] + last["d"] - 0.22
    if not (t_in <= g < t_out + 0.3):
        return img
    t = g - t_in
    size = 76 if len(text) <= 10 else 66
    f = font(F_BLACK, size)
    tw = f.getlength(text)
    padl, padr = 52, 40
    pw = tw + padl + padr
    ph = 124
    x0, yc = 64, H * 0.835
    q_in = eoc(prog(t, 0.0, 0.4))
    q_out = eic(prog(g, t_out, t_out + 0.28))
    xs = x0 - (1 - q_in) * 60 - q_out * (pw + 120)
    vis = q_in * (1 - q_out)
    if vis <= 0.01:
        return img
    _, plate = rounded(xs, yc - ph / 2, xs + pw * eoc(prog(t, 0.0, 0.45)), yc + ph / 2, 26)
    shadow = to_np(Image.fromarray((plate[..., 0] * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(20)))[..., None]
    img = img * (1 - shadow * 0.22 * vis)
    frost = blur(img, 18) * 0.3 + PAPER * 0.7
    img = img * (1 - plate * vis) + frost * plate * vis
    pm = Image.fromarray((plate[..., 0] * 255).astype(np.uint8))
    rim = np.clip(plate - to_np(pm.filter(ImageFilter.MinFilter(3)))[..., None], 0, 1)
    img = comp(img, rim * 0.35 * vis, INK)
    # thin white hairline on the plate's top edge (glass highlight)
    # red bracket on the left
    br = np.zeros((H, W, 1), np.float32)
    bh = (ph - 34) * eback(prog(t, 0.1, 0.4), 1.6)
    if bh > 1:
        br[int(yc - bh / 2):int(yc + bh / 2), int(xs + 22):int(xs + 30)] = 1
    img = comp(img, br * vis, RED)
    # red word: letters slide in from the left, clipped by the plate
    T = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(T)
    cx = xs + padl
    for j, c in enumerate(text):
        lq = eoc(prog(t, 0.12 + 0.025 * j, 0.45 + 0.025 * j))
        if lq > 0:
            d.text((cx - (1 - lq) * 40, yc + size * 0.36), c, font=f, fill=int(255 * lq), anchor="ls")
        cx += f.getlength(c)
    img = comp(img, to_np(T)[..., None] * plate * vis, RED)
    return img


# ------------------------------------------------------------ title (type matte) + end logo

def title(img, g):
    """HLP / 250 in giant type with the footage inside, on white; then zooms through to full frame."""
    if g > E.TITLE_OUT + 0.6:
        return img
    size = 430
    rise = [eoc(prog(g, E.TITLE_IN + 0.08 * j, E.TITLE_LOCK + 0.08 * j)) for j in range(6)]
    # build matte letter by letter (each letter rises into place)
    L = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(L)
    f = font(F_BLACK, size)
    asc = size * 0.73
    lines = ["HLP", "250"]
    y = H * 0.44 - (2 * asc + size * 0.06) / 2 + asc
    j = 0
    for ln in lines:
        wsum = sum(f.getlength(c) for c in ln) - 10 * (len(ln) - 1)
        x = W / 2 - wsum / 2
        for c in ln:
            r = rise[j]
            if r > 0:
                d.text((x, y + (1 - r) * 140), c, font=f, fill=int(255 * min(1, r * 1.4)), anchor="ls")
            x += f.getlength(c) - 10
            j += 1
        y += asc + size * 0.06
    zq = eic(prog(g, E.TITLE_OUT - 0.35, E.TITLE_OUT + 0.45))
    sc = 1 + 26 * zq
    if sc > 1.001:
        cx, cy = W * 0.5, H * 0.44
        cw, ch = W / sc, H / sc
        L = L.resize((W, H), Image.BICUBIC, box=(cx - cx / sc, cy - cy / sc, cx + (W - cx) / sc, cy + (H - cy) / sc))
    m = to_np(L)[..., None]
    m = np.maximum(m, eio(prog(g, E.TITLE_OUT + 0.1, E.TITLE_OUT + 0.5)))
    paper = PAPER * (1 - 0.06 * (YY / H))[..., None]
    out = matte_comp(paper, punch(img, 1.0 + 0.05 * clamp(g / E.TITLE_OUT)), m, 1 - eio(prog(g, E.TITLE_OUT - 0.3, E.TITLE_OUT)))
    # brand line under the type (fades as the type zooms)
    bq = eoc(prog(g, E.TITLE_LOCK, E.TITLE_LOCK + 0.5)) * (1 - eic(prog(g, E.TITLE_OUT - 0.5, E.TITLE_OUT - 0.2)))
    if bq > 0:
        T = Image.new("L", (W, H), 0)
        dt = ImageDraw.Draw(T)
        fb = font(F_SEMI, 40)
        word = "GENERAL TOBACCO  ·  KARACHI"
        tr = lerp(14, 6, bq)
        wsum = sum(fb.getlength(c) for c in word) + tr * (len(word) - 1)
        x = W / 2 - wsum / 2
        yb = H * 0.44 + asc + 150
        for c in word:
            dt.text((x, yb), c, font=fb, fill=255, anchor="ls")
            x += fb.getlength(c) + tr
        rw = 250 * eoc(prog(g, E.TITLE_LOCK, E.TITLE_LOCK + 0.45))
        dt.rectangle((W / 2 - rw, yb - 78, W / 2 + rw, yb - 72), fill=255)
        out = comp(out, to_np(T)[..., None] * bq, RED)
    return np.clip(out, 0, 1)


def end_logo(img, g):
    if g < E.LOGO_IN:
        return img
    t = g - E.LOGO_IN
    lock = E.LOGO_HIT - E.LOGO_IN
    cx, cy = W / 2, H * 0.30
    pw, ph = 880, 470
    q = eoc(prog(t, 0.0, 0.55))
    s = lerp(0.9, 1.0, eback(prog(t, 0.0, 0.55), 1.2))
    hit = math.exp(-max(0, t - lock) * 6) if t >= lock else 0
    s *= 1 + 0.02 * hit
    x0, y0 = cx - pw * s / 2, cy - ph * s / 2 + (1 - q) * 80
    _, plate = rounded(x0, y0, x0 + pw * s, y0 + ph * s, 40 * s, 0.8)
    shadow = to_np(Image.fromarray((plate[..., 0] * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(30)))[..., None]
    img = img * (1 - shadow * 0.3 * q)
    frost = blur(img, 24) * 0.25 + PAPER * 0.75
    img = img * (1 - plate * q) + frost * plate * q
    T = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(T)
    f = font(F_BLACK, int(126 * s))
    for k, (word, yb) in enumerate((("GENERAL", y0 + 180 * s), ("TOBACCO", y0 + 310 * s))):
        x = cx - f.getlength(word) / 2
        for j, c in enumerate(word):
            lq = eoc(prog(t, 0.15 + 0.12 * k + 0.03 * j, lock + 0.03 * j))
            if lq > 0:
                d.text((x, yb + (1 - lq) * 60 * s), c, font=f, fill=int(255 * min(1, lq * 1.5)), anchor="ls")
            x += f.getlength(c)
    rw = 300 * s * eo(prog(t, lock, lock + 0.45))
    d.rectangle((cx - rw, y0 + 345 * s, cx + rw, y0 + 351 * s), fill=255)
    out = comp(img, to_np(T)[..., None] * plate, RED)
    kq = eoc(prog(t, lock + 0.15, lock + 0.7))
    if kq > 0:
        K = Image.new("L", (W, H), 0)
        dk = ImageDraw.Draw(K)
        fk = font(F_SEMI, int(40 * s))
        word = "KARACHI"
        tr = lerp(34, 20, kq) * s
        wsum = sum(fk.getlength(c) for c in word) + tr * (len(word) - 1)
        x = cx - wsum / 2
        for c in word:
            dk.text((x, y0 + 415 * s), c, font=fk, fill=255, anchor="ls")
            x += fk.getlength(c) + tr
        out = comp(out, to_np(K)[..., None] * kq * plate, INK)
    return out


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
        A = core(idx - 1, prev["d"] + tl) if tin in ("type", "slice", "glass") else None
        img = transition(tin, sh, A, img, k)
    if idx == 0:
        img = title(img, t)
    img = label(img, sh, t, None)
    img = end_logo(img, t)
    img = comp(img, np.full((H, W, 1), eio(prog(t, E.TOTAL - 0.6, E.TOTAL - 0.03)), np.float32), PAPER)
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8).tobytes()


def init(d):
    global SHOTS_DIR
    SHOTS_DIR = d


def main():
    d, out = sys.argv[1], sys.argv[2]
    if "--frames" in sys.argv:
        init(d)
        for f in [int(x) for x in sys.argv[sys.argv.index("--frames") + 1].split(",")]:
            Image.frombytes("RGB", (W, H), render_frame(f)).save(f"{out}_{f:04d}.jpg", quality=92)
        return
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-tune", "film",
                           "-profile:v", "high", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    with Pool(4, initializer=init, initargs=(d,)) as pool:
        for n, buf in enumerate(pool.imap(render_frame, range(NFRAMES), chunksize=2)):
            ff.stdin.write(buf)
            if n % 60 == 0:
                print(f"frame {n}/{NFRAMES}", flush=True)
    ff.stdin.close()
    ff.wait()


if __name__ == "__main__":
    main()
