"""Render picture for v13 "TEAR TAPE".  usage: python3 render_video.py WORK_DIR OUT.mp4 [--frames a,b]
WORK_DIR holds shots/<name>/ (720x1280 PNGs: stabilised where it measured steadier, else original), slow/<name>/
(motion-interpolated slow motion) and cc.json.

Colour: the footage keeps its own look (client) — only a neutral per-shot correction, constant per shot.
Concept: the red tear tape of a cigarette pack. Section changes either
  - TEAR: a red tear tape runs across the frame, then the frame opens along it like a wrap being torn — the top
    half lifts away (tilting back in 3D), the bottom half drops — revealing the next shot settling behind;
  - PUSH: the next shot pushes the current one up and out, the seam between them carried by the red tape.
No white/black gaps, so the colour theme never changes. Cuts inside a section are hard cuts on beats.
Type: a red tape line runs in bottom-left, then unfolds open into a red band with the white process name (1-2
words) revealed from its centre line; it folds shut and the tape pulls away to leave. Logo: one tape line runs
across the middle, GENERAL rises out of it, TOBACCO drops out of it, KARACHI below; ends on white.
"""
import json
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
    bx, by = (SW - cw) / 2, (SH - ch) / 2
    src = load(os.path.join(WORK, sh["dir"], f"{i:05d}.png"))
    if sh["name"] == "endblur":                                    # the last shot falls out of focus for the logo
        r = 9.0 * eio(prog(tl, 0.0, 1.6))
        if r > 0.3:
            src = src.filter(ImageFilter.GaussianBlur(r))
    out = src.resize((W, H), Image.LANCZOS, box=(bx, by, bx + cw, by + ch))
    out = out.filter(ImageFilter.UnsharpMask(radius=1.6, percent=40, threshold=3))
    return correct(to_np(out), sh["src"])


# ------------------------------------------------------------ transitions

def coeffs(dst, src):
    A, b = [], []
    for (x, y), (u, v) in zip(dst, src):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
    return np.linalg.solve(np.array(A, float), np.array(b, float)).tolist()


TAPE = 12                                    # tear-tape thickness (px)


def tape_strip(img, y, x0, x1, th=TAPE):
    """a red tear tape: solid red with a slim light stripe (the tape's sheen) — anti-aliased in y"""
    if x1 - x0 < 1:
        return img
    xa, xb = int(max(0, x0)), int(min(W, x1))
    y0 = int(math.floor(y - th / 2)) - 1
    n = int(math.ceil(th)) + 3
    rows = np.arange(y0, y0 + n, dtype=np.float32)
    a = np.clip(np.minimum(rows + 0.5 - (y - th / 2), (y + th / 2) - (rows - 0.5)), 0, 1)
    sheen = np.clip(1 - np.abs(rows - (y - th * 0.18)) / 1.2, 0, 1) * 0.35
    for k, r in enumerate(range(y0, y0 + n)):
        if 0 <= r < H and a[k] > 0:
            col = RED * (1 - sheen[k]) + WHITE * sheen[k]
            img[r, xa:xb] = comp(img[r, xa:xb], a[k], col)
    return img


def tear(A, B, q):
    """tape runs across (0-0.38), then the frame tears open along it (0.32-1)"""
    yc = H * 0.5
    run = eoc(prog(q, 0.0, 0.38))
    op = eio(prog(q, 0.32, 1.0))
    if op <= 0:
        out = A.copy()
        return tape_strip(out, yc, 0, W * run)
    o = to_pil(B)
    Ap = to_pil(A)
    lift = op * (H * 0.5 + 60)
    tilt = op * 0.16                                              # top half tilts back (perspective narrowing)
    # top half: bottom edge rises; its far (top) edge narrows a little as it lifts
    top = Ap.crop((0, 0, W, int(yc)))
    tb = yc - lift
    tt_ = -lift * 1.05
    inset = W * tilt * 0.5
    quad = [(inset, tt_), (W - inset, tt_), (W, tb), (0, tb)]
    if tb > 0:
        bx0, by0 = 0, int(math.floor(max(tt_, -H)))
        bh = int(math.ceil(tb)) - by0
        if bh > 2:
            cf = coeffs([(x - bx0, y - by0) for x, y in quad], [(0, 0), (W, 0), (W, yc), (0, yc)])
            img = top.transform((W, bh), Image.PERSPECTIVE, cf, Image.BICUBIC)
            m = Image.new("L", (W * 2, bh * 2), 0)
            ImageDraw.Draw(m).polygon([((x - bx0) * 2, (y - by0) * 2) for x, y in quad], fill=255)
            o.paste(img, (bx0, by0), m.resize((W, bh), Image.LANCZOS))
    # bottom half: drops straight down
    drop = op * (H * 0.5 + 60)
    bot = Ap.crop((0, int(yc), W, H))
    if yc + drop < H:
        o.paste(bot, (0, int(round(yc + drop))))
    out = to_np(o)
    # each torn edge keeps half the tape
    if tb > -TAPE:
        out = tape_strip(out, tb - TAPE * 0.25, 0, W, th=TAPE * 0.5)
    if yc + drop < H + TAPE:
        out = tape_strip(out, yc + drop + TAPE * 0.25, 0, W, th=TAPE * 0.5)
    return out


def push(A_fn, B_fn, q):
    e = eio(q)
    sp = math.sin(math.pi * q)
    off = e * H
    A = A_fn(1.0 + 0.03 * e, 0.0)
    B = B_fn(1.03 - 0.03 * e, 0.0)
    out = np.empty_like(A)
    k = int(round(off))
    out[: H - k] = A[k:]
    out[H - k:] = B[: k]
    if sp > 0.25:                                                 # a touch of vertical motion blur at speed
        sh = int(6 * sp)
        out = (out + np.roll(out, sh, axis=0) + np.roll(out, -sh, axis=0)) / 3
    return tape_strip(out, H - off, 0, W)


def transition(kind, A_fn, B_fn, k):
    n = max(1, E.TDUR[kind])
    q = prog(k, 0, n)
    if kind in ("cut", "cont") or q >= 1:
        return B_fn(1.0, 0.0)
    if kind == "push":
        return push(A_fn, B_fn, q)
    B = B_fn(1.06 - 0.06 * eoc(prog(q, 0.3, 1.0)), 0.0)
    A = np.broadcast_to(PAPER, (H, W, 3)).astype(np.float32) if kind == "open" else A_fn(1.0, 0.0)
    return tear(A, B, q)


# ------------------------------------------------------------ type

LAB_X, LAB_Y = 60, int(H * 0.835)


@lru_cache(maxsize=24)
def band_text(text, size=58, th=100, pad=34, track=3):
    f = font(F_BLACK, size * SS)
    tw = sum(f.getlength(c) for c in text) + (len(text) - 1) * track * SS
    bw = int(tw / SS + 2 * pad)
    m = Image.new("L", (bw * SS, th * SS), 0)
    x = pad * SS
    d = ImageDraw.Draw(m)
    for ch in text:
        d.text((x, (th / 2 + size * 0.36) * SS), ch, font=f, fill=255, anchor="ls")
        x += f.getlength(ch) + track * SS
    return bw, np.asarray(m.resize((bw, th), Image.LANCZOS), np.float32) / 255.0


def tape_label(img, text, t, dur, th=100):
    """tape runs in -> unfolds into a band revealing the word from its centre line -> folds shut -> pulls away"""
    bw, T = band_text(text, th=th)
    run = eoc(prog(t, 0.0, 0.38))
    unf = eoc(prog(t, 0.22, 0.68)) * (1 - eic(prog(t, dur - 0.55, dur - 0.25)))
    pull = eic(prog(t, dur - 0.32, dur))
    xa = bw * pull
    xb = bw * run
    if xb - xa < 1:
        return img
    y0 = LAB_Y - th // 2
    reg = img[y0:y0 + th, LAB_X:LAB_X + bw].copy()
    hh = TAPE / 2 + (th / 2 - TAPE / 2) * unf                    # band half height
    rows = np.arange(th, dtype=np.float32) + 0.5 - th / 2
    av = np.clip(hh - np.abs(rows) + 0.5, 0, 1)[:, None]
    cols = np.arange(bw, dtype=np.float32) + 0.5
    ah = np.clip(np.minimum(cols - xa, xb - cols), 0, 1)[None, :]
    band = (av * ah)[..., None]
    sheen = (np.clip(1 - np.abs(rows - (-hh + 3)) / 1.0, 0, 1) * 0.3 * (hh > 7))[:, None, None]
    reg = reg * (1 - 0.14 * band)
    reg = comp(reg, band, RED * (1 - sheen) + WHITE * sheen)
    reg = comp(reg, (T[..., None] * band), WHITE)
    img[y0:y0 + th, LAB_X:LAB_X + bw] = reg
    return img


def label(img, g):
    for text, t_in, t_end in LTIMES:
        if t_in <= g < t_end:
            img = tape_label(img, text, g - t_in, t_end - t_in)
    return img


# --- end logo

def put(img, rgba, x0, y0, halo=0.6, blur=12):
    h, w = rgba.shape[:2]
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if X1 <= X0 or Y1 <= Y0:
        return img
    sub = rgba[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
    a = sub[..., 3:4]
    if halo:
        ha = to_np(Image.fromarray((a[..., 0] * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(blur)))[..., None]
        img[Y0:Y1, X0:X1] = comp(img[Y0:Y1, X0:X1], np.clip(ha * 2.0, 0, 1) * halo, PAPER)
    img[Y0:Y1, X0:X1] = img[Y0:Y1, X0:X1] * (1 - a) + sub[..., :3] * a
    return img


@lru_cache(maxsize=4)
def word_mask(text, size, fnt, track):
    f = font(fnt, size * SS)
    tw = sum(f.getlength(c) for c in text) + (len(text) - 1) * track * SS
    lh = int(size * 1.0)
    m = Image.new("L", (int(tw / SS + 20) * SS, lh * SS), 0)
    x = 10 * SS
    d = ImageDraw.Draw(m)
    for ch in text:
        d.text((x, (lh * 0.5 + size * 0.36) * SS), ch, font=f, fill=255, anchor="ls")
        x += f.getlength(ch) + track * SS
    w = m.size[0] // SS
    return np.asarray(m.resize((w, lh), Image.LANCZOS), np.float32) / 255.0


def out_of_tape(img, text, yline, t, size, up, fnt=F_BLACK, track=3, gap=14):
    """the word slides out of the tape line: up=True rises above it, else drops below; masked at the line"""
    M = word_mask(text, size, fnt, track)
    lh, w = M.shape
    r = eoc(prog(t, 0.0, 0.7))
    if r <= 0:
        return img
    travel = (lh + gap) * r
    lay = np.zeros((lh + gap, w), np.float32)                    # window between the line and the word's home
    if up:
        # final: word occupies rows [0, lh) of the window (above the gap); it emerges upward from the bottom
        y_top = (lh + gap) - travel
        ys = int(round(y_top))
        if ys < lh + gap:
            seg = M[: lh + gap - ys] if ys >= 0 else M[-ys:]
            a0 = max(0, ys)
            lay[a0:a0 + seg.shape[0]] = seg[: lay.shape[0] - a0]
        y0 = int(yline - TAPE / 2 - (lh + gap))
    else:
        ys = int(round(travel - lh))
        y_end = ys + lh
        if y_end > 0:
            seg = M[max(0, -ys):]
            a0 = max(0, ys) + gap
            n = min(seg.shape[0], lay.shape[0] - a0)
            if n > 0:
                lay[a0:a0 + n] = seg[:n]
        y0 = int(yline + TAPE / 2)
    rgba = np.zeros((lay.shape[0], w, 4), np.float32)
    rgba[..., :3] = RED
    rgba[..., 3] = lay
    return put(img, rgba, int(W / 2 - w / 2), y0)


def end_logo(img, g):
    if g < E.LOGO_IN:
        return img
    t = g - E.LOGO_IN
    yc = int(H * 0.42)
    run = eio(prog(t, 0.0, 0.45))
    lw = 620
    img = out_of_tape(img, "GENERAL", yc, g - E.LOGO_HIT + 0.15, 124, True)
    img = out_of_tape(img, "TOBACCO", yc, g - E.LOGO_HIT + 0.05, 124, False)
    img = tape_strip(img, yc, W / 2 - lw / 2 * run, W / 2 + lw / 2 * run)       # tape on top of the halos
    ts = g - E.LOGO_SUB
    if ts > 0:
        img = out_of_tape(img, "KARACHI", yc + 150, ts, 50, False, fnt=F_XB, track=24, gap=8)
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
    if tin in ("open", "tear", "push") and k < E.TDUR[tin] + 1:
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
