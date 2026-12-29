"""Render picture for v17 "STRETCH & LOUPE".  usage: python3 render_video.py WORK_DIR OUT.mp4 [--frames a,b]
WORK_DIR holds shots/<name>/ (1080x1920 PNGs), slow/<name>/ (motion-interpolated slow motion) and cc.json.

Colour: the footage keeps its own look (client) — only a neutral per-shot correction, constant per shot.
Concept: elastic speed and a magnifying loupe — the line's speed, and its detail. Section changes either
  - STRETCH: a slit-scan wave runs through the frame (down, then up, alternating): the rows at the wave front smear
    like a sheet being pulled, the next shot follows behind it, a thin red hairline rides the front;
  - LOUPE: a round glass loupe with a red rim glides in from the lower right, magnifying the next shot inside it
    (refraction bulge + a soft white highlight), then opens out until it fills the frame.
No black or white gaps, so the colour theme never changes. Cuts inside a section are hard cuts on beats.
Type: bottom-left, a red bar stretches up, a paper-white plate stretches out from it with an elastic overshoot;
the red word is drawn first as an outline (left to right), then each letter fills from the bottom. It leaves by the
plate retracting into the bar. Logo: the same plate opens centred on the slowed, softened delivery shot; GENERAL /
TOBACCO outline-and-fill, KARACHI below; ends on white.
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
SW, SH = 1080, 1920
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
    out = out.filter(ImageFilter.UnsharpMask(radius=1.2, percent=30, threshold=3))
    return correct(to_np(out), sh["src"])


# ------------------------------------------------------------ transitions

def stretch(A, B, q, down=True):
    if not down:                                                  # run the same wave upwards
        return stretch(A[::-1], B[::-1], q, True)[::-1]
    e = eio(q)
    L = 420 * math.sin(math.pi * clamp(q))                        # smear length at the wave front
    yb = lerp(-460, H + 460, e)
    y = np.arange(H, dtype=np.float32)
    s = 0.12
    # B above the front (smeared just behind it), A below (smeared just ahead of it)
    yB = np.where(y < yb - L, y, (yb - L) + (y - (yb - L)) * s)
    yA = np.where(y > yb + L, y, (yb + L) - ((yb + L) - y) * s)
    iB = np.clip(np.round(yB), 0, H - 1).astype(np.int32)
    iA = np.clip(np.round(yA), 0, H - 1).astype(np.int32)
    w = np.clip((yb + 26 - y) / 52, 0, 1)[:, None, None]          # soft seam
    out = B[iB] * w + A[iA] * (1 - w)
    if 0.02 < q < 0.98:
        y0 = int(round(yb))
        a = math.sin(math.pi * q)
        for dy, al in ((-1, 0.5), (0, 1.0), (1, 1.0), (2, 0.5)):
            yy = y0 + dy
            if 0 <= yy < H:
                out[yy] = comp(out[yy], al * a, RED)
    return out


def loupe(A, B, q, cx0=None):
    e1 = eoc(prog(q, 0.0, 0.5))
    e2 = eio(prog(q, 0.42, 1.0))
    cx = lerp(W * 1.05, W * 0.5, e1)
    cy = lerp(H * 0.95, H * 0.47, e1)
    r = lerp(lerp(60, 330, e1), 1250, e2)
    mag = lerp(1.45, 1.0, e2)                                     # magnification at the lens centre
    dx, dy = XX - cx, YY - cy
    d = np.sqrt(dx * dx + dy * dy)
    rho = np.clip(d / r, 0, 1)
    # bulge: strong in the middle, easing to 1 at the rim (a glass dome)
    m = 1 + (mag - 1) * (1 - rho ** 2)
    sx = W / 2 + dx / m * lerp(1.0, 1.0, e2) + (cx - W / 2) * (1 - e2) * 0.25
    sy = H / 2 + dy / m + (cy - H / 2) * (1 - e2) * 0.25
    Bw = np.empty_like(B)
    for c in range(3):
        Bw[..., c] = map_coordinates(B[..., c], [sy, sx], order=1, mode="nearest")
    inside = np.clip((r - d) / 2.5 + 0.5, 0, 1)[..., None]
    # A drifts in a touch as the lens arrives (camera leaning into the detail)
    za = 1 + 0.06 * e1 + 0.06 * e2
    Ap = to_np(to_pil(A).resize((W, H), Image.BICUBIC, box=(W / 2 - W / 2 / za, H / 2 - H / 2 / za,
                                                            W / 2 + W / 2 / za, H / 2 + H / 2 / za)))
    out = Ap * (1 - inside) + Bw * inside
    # glass: soft white highlight arc inside the upper-left of the lens + bright inner rim
    vis = 1 - eio(prog(q, 0.75, 1.0))
    if vis > 0.01:
        hl = np.clip(1 - np.abs(rho - 0.78) / 0.10, 0, 1) * np.clip((-(dx + dy) / (r * 1.2)), 0, 1)
        out = comp(out, (hl * 0.35 * vis)[..., None] * inside, WHITE)
        rim = np.clip(1 - np.abs(d - r) / 5.0, 0, 1)[..., None]
        out = comp(out, rim * vis, RED)
        glow = np.clip(1 - np.abs(d - (r - 12)) / 10.0, 0, 1)[..., None]
        out = comp(out, glow * 0.25 * vis, WHITE)
    return out


def transition(kind, A_fn, B_fn, k):
    n = max(1, E.TDUR[kind])
    q = prog(k, 0, n)
    if kind in ("cut", "cont") or q >= 1:
        return B_fn(1.0, 0.0)
    B = B_fn(1.0, 0.0)
    if kind == "open":
        A = np.broadcast_to(PAPER, (H, W, 3)).astype(np.float32)
        return stretch(A, B, q, True)
    A = A_fn(1.0, 0.0)
    if kind == "loupe":
        return loupe(A, B, q)
    order = [s["name"] for s in E.SHOTS if s["tin"] == "stretch"]
    return stretch(A, B, q, down=(order.index(_cur[0]) % 2 == 1))   # up, down, up


_cur = [None]


# ------------------------------------------------------------ type

LAB_X, LAB_Y = 70, int(H * 0.84)


@lru_cache(maxsize=512)
def glyph(ch, size, fnt):
    """(advance, fill mask, outline ring mask) for one character"""
    f = font(fnt, size * SS)
    h = int(size * 1.3)
    w = max(1, int(math.ceil(f.getlength(ch) / SS)) + 10)
    m = Image.new("L", (w * SS, h * SS), 0)
    ImageDraw.Draw(m).text((5 * SS, (h / 2 + size * 0.36) * SS), ch, font=f, fill=255, anchor="ls")
    fill = np.asarray(m.resize((w, h), Image.LANCZOS), np.float32) / 255.0
    o = Image.new("L", (w * SS, h * SS), 0)
    ImageDraw.Draw(o).text((5 * SS, (h / 2 + size * 0.36) * SS), ch, font=f, fill=0, anchor="ls",
                           stroke_width=int(max(2, size * 0.035) * SS), stroke_fill=255)
    ring = np.asarray(o.resize((w, h), Image.LANCZOS), np.float32) / 255.0
    return f.getlength(ch) / SS, fill, np.maximum(ring, fill * 0)


def word_mask(text, size, fnt, track, t, stagger=0.045, fill_dur=0.32, draw_dur=0.45):
    """outline drawn left to right, then each letter fills from the bottom; returns (mask, width, height)"""
    adv = [glyph(c, size, fnt)[0] for c in text]
    h = int(size * 1.3)
    tw = sum(adv) + track * (len(text) - 1)
    M = np.zeros((h, int(tw) + 20), np.float32)
    x = 0.0
    n = len(text)
    for i, c in enumerate(text):
        a_, fill, ring = glyph(c, size, fnt)
        if c != " ":
            xi = int(round(x))
            gw = fill.shape[1]
            # outline sweep: column-wise reveal across the whole word
            sweep = eio(prog(t, 0.0, draw_dur)) * (tw + 40) - 20
            cols = np.clip((sweep - (xi + np.arange(gw))) / 14 + 0.5, 0, 1)[None, :]
            ph = eoc(prog(t, draw_dur * 0.55 + i * stagger, draw_dur * 0.55 + i * stagger + fill_dur))
            level = (1 - ph) * (h * 0.92)                              # fill rises from the bottom
            rows = np.clip((np.arange(h)[:, None] - level) / 3 + 0.5, 0, 1)
            g = np.maximum(ring * cols, fill * rows)
            sl = M[:, xi:xi + gw]
            sl[:] = np.maximum(sl, g[:, : sl.shape[1]])
        x += a_ + track
    return M, tw, h


def eob(t):                                                       # ease out with a small elastic overshoot
    t = clamp(t)
    return 1 + 1.15 * (t - 1) ** 3 + 0.15 * (t - 1) ** 2 if t < 1 else 1.0


def plate(img, x0, yc, w, h, a=1.0, r=12):
    if w < 2 or a <= 0.01:
        return img
    x0, w = int(round(x0)), int(round(w))
    y0 = int(yc - h / 2)
    m = Image.new("L", (w * 2, h * 2), 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, w * 2 - 1, h * 2 - 1], radius=r * 2, fill=255)
    al = np.asarray(m.resize((w, h), Image.LANCZOS), np.float32)[..., None] / 255 * a
    X0, X1 = max(0, x0), min(W, x0 + w)
    img[y0:y0 + h, X0:X1] = comp(img[y0:y0 + h, X0:X1], al[:, X0 - x0:X1 - x0] * 0.94, PAPER)
    return img


def put(img, M, x0, y0, col, clip_x1=None, a=1.0):
    h, w = M.shape
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if clip_x1 is not None:
        X1 = min(X1, int(clip_x1))
    if X1 <= X0 or Y1 <= Y0:
        return img
    sub = M[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0][..., None] * a
    img[Y0:Y1, X0:X1] = comp(img[Y0:Y1, X0:X1], sub, col)
    return img


def plate_label(img, text, t, dur, size=70):
    if t < 0 or t > dur:
        return img
    ph = 120
    padx = 36
    M, tw, h = word_mask(text, size, F_BLACK, 3, t - 0.14)
    full = tw + 2 * padx
    out_t = prog(t, dur - 0.42, dur)
    bar = eoc(prog(t, 0.0, 0.18)) * (1 - eic(prog(t, dur - 0.14, dur)))
    wgr = eob(prog(t, 0.06, 0.42)) * (1 - eio(out_t))
    bx = LAB_X
    # red bar stretches up from its centre
    bh = int(ph * bar)
    if bh > 1:
        img[LAB_Y - bh // 2:LAB_Y - bh // 2 + bh, bx:bx + 12] = RED
    pw = full * wgr
    img = plate(img, bx + 10, LAB_Y, pw, ph, a=1.0)
    return put(img, M, bx + 10 + padx, LAB_Y - h // 2, RED, clip_x1=bx + 10 + pw - 8)


def label(img, g):
    for text, t_in, t_end in LTIMES:
        if t_in <= g < t_end:
            img = plate_label(img, text, g - t_in, t_end - t_in)
    return img


# --- end logo

def end_logo(img, g):
    if g < E.LOGO_IN:
        return img
    t = g - E.LOGO_IN
    pw, ph = 860, 520
    cy = int(H * 0.45)
    bar = eoc(prog(t, 0.0, 0.25))
    x_left = W / 2 - pw / 2
    bh = int(ph * bar)
    wgr = eob(prog(t, 0.15, 0.7))
    img = plate(img, x_left + 14, cy, (pw - 14) * wgr, ph, r=18)
    if bh > 1:
        img[cy - bh // 2:cy - bh // 2 + bh, int(x_left):int(x_left) + 14] = RED
    clip = x_left + 14 + (pw - 14) * wgr - 10
    for k, (word, yy) in enumerate((("GENERAL", -125), ("TOBACCO", 15))):
        M, tw, h = word_mask(word, 124, F_BLACK, 3, g - E.LOGO_HIT + 0.1 - 0.15 * k, stagger=0.05, draw_dur=0.55)
        img = put(img, M, int(W / 2 + 7 - tw / 2), cy + yy - h // 2 - 20, RED, clip_x1=clip)
    ts = g - E.LOGO_SUB
    if ts > 0:
        rl = eio(prog(ts, 0.0, 0.5))
        rw = int(520 * rl)
        if rw > 1:
            img[cy + 120:cy + 125, int(W / 2 + 7 - rw / 2):int(W / 2 + 7 + rw / 2)] = RED
        K, kw, kh = word_mask("KARACHI", 46, F_XB, 22, ts - 0.1, stagger=0.05, draw_dur=0.4)
        img = put(img, K, int(W / 2 + 7 - kw / 2 + 11), cy + 172 - kh // 2, RED * 0.92)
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
    if tin in ("open", "stretch", "loupe") and k < E.TDUR[tin] + 1:
        prev = E.SHOTS[idx - 1] if idx > 0 else None
        A_fn = (lambda z, r: footage(prev, prev["d"] + tl, z)) if prev else None
        B_fn = lambda z, r: footage(sh, tl, z)
        _cur[0] = sh["name"]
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
