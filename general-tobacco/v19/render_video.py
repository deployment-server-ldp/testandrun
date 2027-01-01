"""Render picture for v19 "RIPPLE & ECHO".  usage: python3 render_video.py WORK_DIR OUT.mp4 [--frames a,b]
WORK_DIR holds shots/<name>/ (720x1280 PNGs), slow/<name>/ (motion-interpolated slow motion) and cc.json.

Colour: the footage keeps its own look (client) — only a neutral per-shot correction, constant per shot.
Concept: rhythm in motion — a drop into still water and the echo of a moving line. Section changes either
  - RIPPLE: a ring wave spreads from the centre; inside it the next shot, the glass-like wave front refracting
    both pictures, damped ripples trailing behind it, a thin red line riding the crest;
  - ECHO: the current shot flies away into depth towards the centre, leaving four fading echo frames with paper
    hairline borders behind it, while the next shot settles in behind from a slight push.
No black or white gaps, so the colour theme never changes. Cuts inside a section are hard cuts on beats.
Type: bottom-left, the red letters drop in one by one from above with a gravity bounce (like cigarettes dropping
into a tray), each with a paper-white outline and a soft shadow; they drop out of the frame to leave. Logo: GENERAL /
TOBACCO drops in / rises in letter by letter in the centre, a red rule draws, KARACHI below; ends on white.
"""
import json
import math
import os
import subprocess
import sys
from functools import lru_cache
from multiprocessing import Pool

from scipy.ndimage import map_coordinates

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import edit as E

W, H, FPS = E.W, E.H, E.FPS
NFRAMES = int(round(E.TOTAL * FPS))
RED = np.array(E.RED, np.float32)
PAPER = np.array(E.PAPER, np.float32)
WHITE = np.ones(3, np.float32)
SW, SH = 720, 1280
F_BLACK = "/usr/share/fonts/opentype/inter/InterDisplay-Black.otf"
F_BI = "/usr/share/fonts/opentype/inter/InterDisplay-BlackItalic.otf"
F_XB = "/usr/share/fonts/opentype/inter/InterDisplay-ExtraBold.otf"
WORK = None
CC = {}
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
RR = np.sqrt((XX - W / 2) ** 2 + (YY - H / 2) ** 2)
SS = 2


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def lerp(a, b, t):
    return a + (b - a) * t


def prog(t, a, b):
    return clamp((t - a) / (b - a))


def eio(t):
    t = clamp(t)
    return 0.5 - 0.5 * math.cos(math.pi * t)


def eoc(t):
    t = clamp(t)
    return 1 - (1 - t) ** 3


def eic(t):
    return clamp(t) ** 3


def to_pil(img):
    return Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8))


def to_np(p):
    return np.asarray(p, np.float32) / 255.0


def comp(img, a, col):
    return img * (1 - a) + col * a


@lru_cache(maxsize=24)
def font(path, size):
    return ImageFont.truetype(path, size)


# ------------------------------------------------------------ footage + corrective colour

@lru_cache(maxsize=48)
def load(path):
    return Image.open(path).convert("RGB")


@lru_cache(maxsize=64)
def count(d):
    return len(os.listdir(os.path.join(WORK, d)))


def correct(img, name):
    c = CC.get(name)
    if not c:
        return img
    x = img * np.array(c["gain"], np.float32)
    x = (x - c["black"]) / (c["white"] - c["black"])
    return np.clip(x, 0, 1) ** c["gamma"]


def footage(sh, tl, zoom_extra=1.0):
    i = 1 + int(round(tl * FPS))
    i = max(1, min(count(sh["dir"]), i))
    u = clamp(tl / sh["d"])
    z0, z1 = sh["zoom"]
    z = max(1.0, lerp(z0, z1, eio(u) * 0.5 + u * 0.5)) * zoom_extra
    cw, ch = SW / z, SH / z
    bx, by = (SW - cw) / 2, (SH - ch) * E.ANCHOR.get(sh["name"], 0.5)
    src = load(os.path.join(WORK, sh["dir"], f"{i:05d}.png"))
    if sh["name"] == "endblur":                                    # the last shot falls out of focus for the logo
        r = 7.0 * eio(prog(tl, 0.0, 1.6))
        if r > 0.3:
            src = src.filter(ImageFilter.GaussianBlur(r))
    out = src.resize((W, H), Image.LANCZOS, box=(bx, by, bx + cw, by + ch))
    out = out.filter(ImageFilter.UnsharpMask(radius=1.6, percent=40, threshold=3))
    return correct(to_np(out), sh["src"])


# ------------------------------------------------------------ transitions

def ripple(A, B, q, cx=None, cy=None):
    cx = W / 2 if cx is None else cx
    cy = H * 0.5 if cy is None else cy
    e = eio(q)
    R = lerp(-60, math.hypot(W, H) * 0.62 + 160, e)
    dx, dy = XX - cx, YY - cy
    d = np.sqrt(dx * dx + dy * dy) + 1e-3
    ux, uy = dx / d, dy / d
    s = d - R                                                     # signed distance to the crest
    amp = 38 * math.sin(math.pi * clamp(q))
    # crest: a smooth bump; behind it (inside) damped ripples
    crest = np.exp(-(s / 46) ** 2)
    trail = np.where(s < 0, np.sin(s / 34 * math.pi) * np.exp(s / 170), 0)
    disp = amp * (crest * np.sign(-s + 1e-6) * 0.9 + 0.55 * trail)
    sx, sy = XX - ux * disp, YY - uy * disp
    inside = np.clip(-s / 14 + 0.5, 0, 1)[..., None]
    out = np.empty_like(A)
    for c in range(3):
        a = map_coordinates(A[..., c], [sy, sx], order=1, mode="nearest")
        b = map_coordinates(B[..., c], [sy, sx], order=1, mode="nearest")
        out[..., c] = a * (1 - inside[..., 0]) + b * inside[..., 0]
    # glassy highlight on the crest + thin red line
    vis = math.sin(math.pi * clamp(q))
    hl = np.exp(-((s + 10) / 12) ** 2)[..., None]
    out = comp(out, hl * 0.28 * vis, WHITE)
    rl = np.clip(1 - np.abs(s) / 2.2, 0, 1)[..., None]
    return comp(out, rl * 0.95 * vis, RED)


def echo(A, B, q):
    eb = eio(prog(q, 0.15, 1.0))
    zb = lerp(1.10, 1.0, eb)
    Bp = to_pil(B).resize((W, H), Image.BICUBIC, box=(W / 2 - W / 2 / zb, H / 2 - H / 2 / zb,
                                                      W / 2 + W / 2 / zb, H / 2 + H / 2 / zb))
    o = Bp.copy()
    Ap = to_pil(A)
    ea = eic(prog(q, 0.0, 0.85)) ** 0.8
    # the current shot and four trailing echoes, each a little less far and more transparent
    for k in range(4, -1, -1):
        lag = k * 0.11
        e = clamp(ea - lag) / max(1e-3, 1 - lag) if ea > lag else 0.0
        if k > 0 and e <= 0:
            continue
        sc = lerp(1.0, 0.08, e)
        if sc < 0.09:
            continue
        al = (1.0 if k == 0 else 0.42 * (1 - k / 5)) * (1 - eio(prog(q, 0.7, 0.95)) if k == 0 else 1) * (1 - eio(prog(q, 0.55, 1.0)) if k > 0 else 1)
        if al <= 0.01:
            continue
        w, h = max(2, int(W * sc)), max(2, int(H * sc))
        card = Ap.resize((w, h), Image.BILINEAR)
        if sc < 0.995:
            ImageDraw.Draw(card).rectangle([0, 0, w - 1, h - 1], outline=tuple(int(c * 255) for c in PAPER), width=max(1, int(5 * sc + 1)))
        m = Image.new("L", (w, h), int(255 * al))
        o.paste(card, (int(W / 2 - w / 2), int(H / 2 - h / 2)), m)
    return to_np(o)


def transition(kind, A_fn, B_fn, k):
    n = max(1, E.TDUR[kind])
    q = prog(k, 0, n)
    if kind in ("cut", "cont") or q >= 1:
        return B_fn(1.0, 0.0)
    B = B_fn(1.0, 0.0)
    if kind == "open":
        A = np.broadcast_to(PAPER, (H, W, 3)).astype(np.float32).copy()
        return ripple(A, B, q)
    A = A_fn(1.0, 0.0)
    if kind == "ripple":
        return ripple(A, B, q)
    return echo(A, B, q)


# ------------------------------------------------------------ type

LAB_X, LAB_Y = 74, int(H * 0.84)


@lru_cache(maxsize=1024)
def letter(ch, size, fnt):
    """RGBA letter sprite: red fill, paper outline; plus its advance"""
    f = font(fnt, size * SS)
    st = max(3, int(size * 0.07))
    h = int(size * 1.3) + 2 * st
    w = int(math.ceil(f.getlength(ch) / SS)) + 2 * st + 4
    m = Image.new("L", (w * SS, h * SS), 0)
    o = Image.new("L", (w * SS, h * SS), 0)
    pos = ((st + 2) * SS, (h / 2 + size * 0.36) * SS)
    ImageDraw.Draw(o).text(pos, ch, font=f, fill=255, anchor="ls", stroke_width=st * SS, stroke_fill=255)
    ImageDraw.Draw(m).text(pos, ch, font=f, fill=255, anchor="ls")
    m = m.resize((w, h), Image.LANCZOS)
    o = o.resize((w, h), Image.LANCZOS)
    img = Image.new("RGBA", (w, h), tuple(int(c * 255) for c in PAPER) + (0,))
    img.putalpha(o)
    img.paste(Image.new("RGBA", (w, h), tuple(int(c * 255) for c in RED) + (255,)), (0, 0), m)
    sh = o.filter(ImageFilter.GaussianBlur(5)).point(lambda v: int(v * 0.3))
    return f.getlength(ch) / SS, img, sh, st + 2


def drop_y(t, fall=0.34, h0=-260):
    """height offset of a letter dropped at t=0: falls (accelerating), then two small bounces"""
    if t <= 0:
        return None
    if t < fall:
        u = t / fall
        return h0 * (1 - u * u)
    tb = t - fall
    for dur, hgt in ((0.16, 26), (0.09, 8)):
        if tb < dur:
            u = tb / dur
            return -hgt * 4 * u * (1 - u)
        tb -= dur
    return 0.0


def drop_word(img, text, size, fnt, track, x0, yc, t, t_out=None, stagger=0.05, centre=False, h0=-260):
    advs = [letter(c, size, fnt)[0] for c in text]
    tw = sum(advs) + track * (len(text) - 1)
    if centre:
        x0 = x0 - tw / 2
    o = None
    x = x0
    n = len(text)
    for i, c in enumerate(text):
        adv, spr, sh, pad = letter(c, size, fnt)
        if c != " ":
            yo = drop_y(t - i * stagger, h0=h0)
            if yo is not None:
                if t_out is not None and t_out > 0:                # fall out of the frame, last letter first
                    u = clamp((t_out - (n - 1 - i) * stagger * 0.5) / 0.35)
                    yo = yo + 900 * u * u
                if yo < H:
                    if o is None:
                        o = to_pil(img)
                    px, py = int(round(x - pad)), int(round(yc - spr.size[1] / 2 + yo))
                    o.paste(Image.new("RGB", spr.size, (60, 50, 45)), (px + 5, py + 8), sh)
                    o.paste(spr, (px, py), spr)
        x += adv + track
    return img if o is None else to_np(o)


def label(img, g):
    for text, t_in, t_end in LTIMES:
        if t_in <= g < t_end:
            t = g - t_in
            dur = t_end - t_in
            img = drop_word(img, text, 64, F_BLACK, 2, LAB_X, LAB_Y, t, t_out=t - (dur - 0.42))
    return img


# --- end logo

def end_logo(img, g):
    if g < E.LOGO_IN:
        return img
    cy = int(H * 0.43)
    img = drop_word(img, "GENERAL", 136, F_BLACK, 3, W / 2, cy - 80, g - E.LOGO_IN, stagger=0.06, centre=True)
    img = drop_word(img, "TOBACCO", 136, F_BLACK, 3, W / 2, cy + 80, g - E.LOGO_IN - 0.45, stagger=0.06, centre=True, h0=300)
    ts = g - E.LOGO_IN - 1.35
    if ts > 0:
        rw = int(560 * eio(prog(ts, 0.0, 0.45)))
        if rw > 1:
            img[cy + 190:cy + 196, W // 2 - rw // 2:W // 2 + rw // 2] = RED
        img = drop_word(img, "KARACHI", 50, F_XB, 22, W / 2 + 11, cy + 262, ts - 0.1, stagger=0.04, centre=True, h0=160)
    return img


# ------------------------------------------------------------ frame

LTIMES = E.label_times()


def render_frame(fi):
    t = (fi + 0.5) / FPS
    idx = max(i for i, s in enumerate(E.SHOTS) if s["t0"] <= t)
    sh = E.SHOTS[idx]
    tl = t - sh["t0"]
    k = tl * FPS
    tin = sh["tin"]
    if tin in ("open", "ripple", "echo") and k < E.TDUR[tin] + 1:
        prev = E.SHOTS[idx - 1] if idx > 0 else None
        A_fn = (lambda z, r: footage(prev, prev["d"] + tl, z)) if prev else None
        B_fn = lambda z, r: footage(sh, tl, z)
        img = transition(tin, A_fn, B_fn, k)
    else:
        img = footage(sh, tl)
    img = np.ascontiguousarray(img, np.float32)
    img = label(img, t)
    img = end_logo(img, t)
    img = comp(img, np.full((H, W, 1), eio(prog(t, E.TOTAL - 0.8, E.TOTAL - 0.03)), np.float32), PAPER)
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8).tobytes()


def init(d):
    global WORK, CC
    WORK = d
    p = os.path.join(d, "cc.json")
    CC = json.load(open(p)) if os.path.exists(p) else {}


def main():
    d, out = sys.argv[1], sys.argv[2]
    if "--frames" in sys.argv:
        init(d)
        for f in [int(x) for x in sys.argv[sys.argv.index("--frames") + 1].split(",")]:
            Image.frombytes("RGB", (W, H), render_frame(f)).save(f"{out}_{f:04d}.jpg", quality=92)
        return
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv",
                           "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-tune", "film", "-profile:v", "high",
                           "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709",
                           "-color_trc", "bt709", "-color_range", "tv", out], stdin=subprocess.PIPE)
    with Pool(4, initializer=init, initargs=(d,)) as pool:
        for n, buf in enumerate(pool.imap(render_frame, range(NFRAMES), chunksize=2)):
            ff.stdin.write(buf)
            if n % 60 == 0:
                print(f"frame {n}/{NFRAMES}", flush=True)
    ff.stdin.close()
    ff.wait()


if __name__ == "__main__":
    main()
