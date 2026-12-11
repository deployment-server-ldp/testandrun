"""Render picture for v7 "SPLIT PANEL".  usage: python3 render_video.py WORK_DIR OUT.mp4 [--frames a,b]
WORK_DIR holds frames/ (source PNGs) and flow_<shot>/ (optical-flow slow-mo for slowed shots).

The video's own colours are kept (client note): no grade, no vignette, no grain.
Signature: section changes flip the frame in three vertical panels (staggered 3D card flips on white gutters).
Also: parallax push (vertical), horizontal half-split slide, beat cuts with a tiny settle.
Kinetic type: headline words land on beats inside red marker blocks; process labels are stacked red marker blocks
with white words at the top-left; end logo in the same blocks. Ends on white.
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
NFRAMES = int(round(E.TOTAL * FPS))
RED = np.array(E.RED, np.float32)
PAPER = np.array(E.PAPER, np.float32)
WHITE = np.array([1.0, 1.0, 1.0], np.float32)
F_BLACK = "/usr/share/fonts/opentype/inter/InterDisplay-Black.otf"
F_XB = "/usr/share/fonts/opentype/inter/InterDisplay-ExtraBold.otf"
F_SEMI = "/usr/share/fonts/opentype/inter/InterDisplay-SemiBold.otf"
WORK = None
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


def to_pil(img):
    return Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8))


def to_np(p):
    return np.asarray(p, np.float32) / 255.0


def comp(img, a, col):
    return img * (1 - a) + col * a


@lru_cache(maxsize=24)
def font(path, size):
    return ImageFont.truetype(path, size)


# ------------------------------------------------------------ footage (no grade)

@lru_cache(maxsize=48)
def load(path):
    return Image.open(path).convert("RGB")


def frame_path(sh, tl):
    n = sh["f1"] - sh["f0"] + 1
    nf = sh["d"] * FPS
    u = clamp(tl / sh["d"])
    if n / nf < 0.85:                                     # optical-flow slow-mo
        d = os.path.join(WORK, "flow_" + sh["name"])
        cnt = len(os.listdir(d))
        return os.path.join(d, f"{int(round(u * (cnt - 1))) + 1:05d}.png")
    if n > nf:                                            # longer than needed: play 1x from the middle
        start = sh["f0"] + (n - nf) / 2
        i = int(round(start + tl * FPS))
    else:
        i = int(round(sh["f0"] + u * (n - 1)))
    i = max(sh["f0"], min(sh["f1"], i))
    return os.path.join(WORK, "frames", f"{i + 1:05d}.png")


def footage(sh, tl):
    u = clamp(tl / sh["d"], -0.2, 1.2)
    e = eio(clamp(u)) * 0.6 + clamp(u) * 0.4
    (x0, y0, z0), (x1, y1, z1) = sh["crop"]
    cx, cy, z = lerp(x0, x1, e), lerp(y0, y1, e), max(1.0, lerp(z0, z1, e))
    cw, ch = SW / z, SH / z
    bx = min(max(cx * SW - cw / 2, 0), SW - cw)
    by = min(max(cy * SH - ch / 2, 0), SH - ch)
    out = load(frame_path(sh, tl)).resize((W, H), Image.LANCZOS, box=(bx, by, bx + cw, by + ch))
    out = out.filter(ImageFilter.UnsharpMask(radius=1.3, percent=50, threshold=3))
    return to_np(out)


def core(idx, tl):
    return footage(E.SHOTS[idx], tl)


def punch(img, z):
    if z <= 1.001:
        return img
    cw, ch = W / z, H / z
    return to_np(to_pil(img).resize((W, H), Image.BICUBIC, box=((W - cw) / 2, (H - ch) / 2, (W + cw) / 2, (H + ch) / 2)))


# ------------------------------------------------------------ transitions (bright)

TDUR = {"panels": 20, "push": 10, "split": 10, "cut": 3}
GUTTER = 14


def transition(kind, A, B, k):
    n = TDUR[kind]
    q = prog(k, 0, n)
    if kind == "cut":
        return punch(B, 1 + 0.03 * (1 - eoc(q)))
    if kind == "panels":
        out = np.empty_like(B)
        out[:] = PAPER
        pw = W // 3
        for i in range(3):
            x0, x1 = i * pw, (i + 1) * pw if i < 2 else W
            p = eio(prog(q, 0.2 * i, 0.2 * i + 0.6))
            gut = GUTTER * math.sin(math.pi * clamp(q * 1.15)) if q < 0.95 else 0
            src = A if p < 0.5 else B
            sx = abs(math.cos(math.pi * p))                    # card width during flip
            cw = int((x1 - x0 - gut) * sx)
            ch = int(H - 2 * gut - 60 * math.sin(math.pi * p))  # slight perspective shrink at edge-on
            if cw < 2:
                continue
            strip = to_pil(src[:, x0:x1]).resize((cw, max(ch, 2)), Image.BILINEAR)
            sn = to_np(strip)
            shade = 1 - 0.25 * math.sin(math.pi * p)           # side-light while turning
            cx = (x0 + x1) // 2
            ox, oy = cx - cw // 2, (H - sn.shape[0]) // 2
            out[oy:oy + sn.shape[0], ox:ox + cw] = sn * shade + PAPER * (1 - shade) * 0.6
        # red hairlines on the gutters while open
        g = math.sin(math.pi * clamp(q * 1.15)) if q < 0.95 else 0
        red = np.zeros((H, W, 1), np.float32)
        for xg in (pw, 2 * pw):
            red[:, xg - 1:xg + 1] = g * 0.8
        return np.clip(comp(out, red, RED), 0, 1)
    if kind == "push":
        e = eio(q)
        offA = int(e * H * 0.45)      # outgoing moves slower (parallax)
        offB = int((1 - e) * H)
        out = np.empty_like(B)
        out[:] = PAPER
        if H - offA > 0:
            out[: H - offA] = A[offA:]
        out[offB:] = B[: H - offB]
        edge = np.exp(-((YY - offB) / 4.0) ** 2)[..., None] * (1 - e)
        return np.clip(comp(out, edge, RED), 0, 1)
    if kind == "split":
        e = eio(q)
        off = int((1 - e) * W)
        out = A.copy()
        h2 = H // 2
        if off < W:
            out[:h2, off:] = B[:h2, : W - off]
            out[h2:, : W - off] = B[h2:, off:]
        seam = np.zeros((H, W, 1), np.float32)
        seam[h2 - 3:h2 + 3] = 1 - e
        return np.clip(comp(out, seam, RED), 0, 1)
    return B


# ------------------------------------------------------------ red marker blocks

def marker_word(img, text, x, yb, size, t, t_out=None, g=None, align="l", fnt=F_BLACK, padx=26, pady=20,
                text_col=WHITE, block_col=RED, delay=0.0):
    """Red block wipes in (left->right), white word slides up inside it; exit: block wipes out to the right."""
    f = font(fnt, size)
    tw = f.getlength(text)
    bw = tw + 2 * padx
    bh = size * 0.73 + 2 * pady
    if align == "c":
        x = x - bw / 2
    top = yb - size * 0.73 - pady
    t = t - delay
    if t <= 0:
        return img
    qi = eoc(prog(t, 0.0, 0.28))
    qo = eic(prog(g, t_out, t_out + 0.26)) if t_out is not None else 0.0
    xa, xb = x + bw * qo, x + bw * qi
    if xb - xa < 1:
        return img
    M = Image.new("L", (W, H), 0)
    ImageDraw.Draw(M).rectangle((xa, top, xb, top + bh), fill=255)
    m = to_np(M.filter(ImageFilter.GaussianBlur(0.6)))[..., None]
    sh = to_np(M.filter(ImageFilter.GaussianBlur(16)))[..., None]
    img = img * (1 - sh * 0.22)
    img = comp(img, m, block_col)
    T = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(T)
    rq = eoc(prog(t, 0.12, 0.42))
    d.text((x + padx, yb + (1 - rq) * size * 0.9), text, font=f, fill=255, anchor="ls")
    return comp(img, to_np(T)[..., None] * m, text_col)


def headline(img, g):
    if not E.HEADLINE or g > E.HEAD_OUT + 0.6:   # client removed the opening headline
        return img
    size = 104
    x, y0 = 70, H * 0.30
    for j, w in enumerate(E.HEADLINE):
        tb = E.HEAD_BEATS[j] * E.BEAT
        yb = y0 + j * (size * 0.73 + 58)
        last = j == len(E.HEADLINE) - 1
        img = marker_word(img, w, x, yb, size, g - tb, E.HEAD_OUT + 0.05 * j, g,
                          block_col=RED if last else WHITE, text_col=WHITE if last else RED)
    # small brand line above
    if E.HEAD_BEATS[0] * E.BEAT < g:
        img = marker_word(img, "GENERAL TOBACCO KARACHI", x, y0 - size * 0.73 - 70, 36, g - 0.1, E.HEAD_OUT, g,
                          fnt=F_SEMI, padx=16, pady=12, block_col=RED, text_col=WHITE)
    return img


def label(img, sh, g):
    text = sh["label"]
    if not text:
        return img
    first = sh
    while first["i"] > 0 and E.SHOTS[first["i"] - 1]["label"] == text:
        first = E.SHOTS[first["i"] - 1]
    last = sh
    while last["i"] + 1 < len(E.SHOTS) and E.SHOTS[last["i"] + 1]["label"] == text:
        last = E.SHOTS[last["i"] + 1]
    lead = {"panels": 0.55, "push": 0.35, "split": 0.35}.get(first["tin"], 0.15)
    t_in = first["t0"] + lead
    t_out = last["t0"] + last["d"] - 0.3
    if last["i"] == len(E.SHOTS) - 1:
        t_out = E.LOGO_HIT + 0.9
    if not (t_in <= g < t_out + 0.4):
        return img
    words = text.split(" ")
    size = 84
    step = size * 0.73 + 52
    x, y = 64, H * 0.835 - (len(words) - 1) * step     # bottom-left, last line sits just above the footer area
    for j, w in enumerate(words):
        img = marker_word(img, w, x, y + j * (size * 0.73 + 52), size, g - t_in, t_out + 0.06 * j, g,
                          delay=0.12 * j)
    return img


def end_logo(img, g):
    if g < E.LOGO_IN:
        return img
    t = g - E.LOGO_IN
    lock = E.LOGO_HIT - E.LOGO_IN
    size = 132
    yb = H * 0.30
    img = marker_word(img, "GENERAL", W / 2, yb, size, t, None, g, align="c")
    img = marker_word(img, "TOBACCO", W / 2, yb + size * 0.73 + 70, size, t, None, g, align="c", delay=0.18)
    img = marker_word(img, "KARACHI", W / 2, yb + 2 * (size * 0.73 + 70) - 30, 46, t, None, g, align="c",
                      fnt=F_SEMI, padx=22, pady=14, delay=lock)
    return img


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
    img = headline(img, t)
    img = label(img, sh, t)
    img = end_logo(img, t)
    img = comp(img, np.full((H, W, 1), eio(prog(t, E.TOTAL - 0.6, E.TOTAL - 0.03)), np.float32), PAPER)
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8).tobytes()


def init(d):
    global WORK
    WORK = d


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
