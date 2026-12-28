"""Render picture for v16 "FOCUS & STACK".  usage: python3 render_video.py WORK_DIR OUT.mp4 [--frames a,b]
WORK_DIR holds shots/<name>/ (720x1280 PNGs), slow/<name>/ (motion-interpolated slow motion) and cc.json.

Colour: the footage keeps its own look (client) — only a neutral per-shot correction, constant per shot.
Concept: a camera's focus lock — speed held sharp. Section changes either
  - FOCUS: a rack focus — the shot pushes in and falls out of focus, the next one comes into focus out of it while
    four red focus brackets close in on the centre and lock;
  - STACK: the shot drops back into depth (tilting away in 3D) while the next one rides up in front of it as a card
    with a thin red top edge and settles to fill the frame.
No black or white gaps, so the colour theme never changes. Cuts inside a section are hard cuts on beats.
Type: bottom-left, red letters with a soft paper halo come into focus one by one (blur -> sharp) inside red corner
brackets that snap shut around the word; they defocus and the brackets open to leave. 8,000 / MIN counts up in the
same brackets. Logo: brackets lock on the centre, GENERAL TOBACCO focuses in, KARACHI below; ends on white.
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
    bx, by = (SW - cw) / 2, (SH - ch) * E.ANCHOR.get(sh["name"], 0.5)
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


def soft_bg(B, r=6):
    p = to_pil(B).resize((W // 8, H // 8), Image.BILINEAR).filter(ImageFilter.GaussianBlur(r))
    return p.resize((W, H), Image.BILINEAR)


def blur(img, r):
    if r < 0.3:
        return img
    if r > 6:                                                     # big radii: blur small, scale up (fast, smooth)
        f = 4
        p = to_pil(img).resize((W // f, H // f), Image.BILINEAR).filter(ImageFilter.GaussianBlur(r / f))
        return to_np(p.resize((W, H), Image.BICUBIC))
    return to_np(to_pil(img).filter(ImageFilter.GaussianBlur(r)))


def brackets(img, cx, cy, w, h, arm=46, th=6, a=1.0, col=None):
    """four red corner brackets around a box centred on (cx, cy)"""
    if a <= 0.01:
        return img
    col = RED if col is None else col
    x0, y0, x1, y1 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
    m = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(m)
    for (px, py, sx, sy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        d.rectangle([min(px, px + sx * arm), min(py, py + sy * th), max(px, px + sx * arm), max(py, py + sy * th)], fill=255)
        d.rectangle([min(px, px + sx * th), min(py, py + sy * arm), max(px, px + sx * th), max(py, py + sy * arm)], fill=255)
    al = np.asarray(m, np.float32)[..., None] / 255 * a
    ya, yb = int(max(0, y0 - 4)), int(min(H, y1 + 5))
    img[ya:yb] = comp(img[ya:yb], al[ya:yb], col)
    return img


def focus(A_fn, B_fn, q, paper=False):
    e1 = eio(prog(q, 0.0, 0.55))
    e2 = eio(prog(q, 0.45, 1.0))
    mix = eio(prog(q, 0.38, 0.62))
    out = None
    if mix < 1:
        A = np.broadcast_to(PAPER, (H, W, 3)).astype(np.float32) if paper else A_fn(1.0 + 0.12 * e1, 0.0)
        out = blur(A, 26 * e1)
    if mix > 0:
        B = blur(B_fn(1.10 - 0.10 * e2, 0.0), 26 * (1 - e2))
        out = B if out is None else out * (1 - mix) + B * mix
    # focus brackets close in from the frame's corners and lock on the centre, then let go
    c = eoc(prog(q, 0.05, 0.6))
    a = clamp(prog(q, 0.0, 0.12)) * (1 - eio(prog(q, 0.72, 0.95)))
    bw, bh = lerp(W - 80, 420, c), lerp(H - 120, 420, c)
    return brackets(out, W / 2, H / 2, bw, bh, arm=int(lerp(90, 56, c)), th=7, a=a)


def card_quad(sc, tilt, dy):
    """screen corners of the full frame scaled by sc about the centre, tilted back by `tilt` (top edge narrower)"""
    hw, hh = W / 2 * sc, H / 2 * sc
    cx, cy = W / 2, H / 2 + dy
    it = hw * tilt
    return [(cx - hw + it, cy - hh), (cx + hw - it, cy - hh), (cx + hw, cy + hh), (cx - hw, cy + hh)]


def warp_to(o, img, quad, radius=0):
    bx0 = int(math.floor(min(p[0] for p in quad))); by0 = int(math.floor(min(p[1] for p in quad)))
    bx1 = int(math.ceil(max(p[0] for p in quad))); by1 = int(math.ceil(max(p[1] for p in quad)))
    bw, bh = bx1 - bx0, by1 - by0
    if bw < 2 or bh < 2:
        return
    cf = coeffs([(x - bx0, y - by0) for x, y in quad], [(0, 0), (W, 0), (W, H), (0, H)])
    p = to_pil(img).transform((bw, bh), Image.PERSPECTIVE, cf, Image.BICUBIC)
    m = Image.new("L", (bw * 2, bh * 2), 0)
    pts = [((x - bx0) * 2, (y - by0) * 2) for x, y in quad]
    ImageDraw.Draw(m).polygon(pts, fill=255)
    if radius > 1:                                                # round the corners of an upright card
        r = int(radius * 2)
        mm = Image.new("L", (bw * 2, bh * 2), 0)
        ImageDraw.Draw(mm).rounded_rectangle([pts[3][0], pts[0][1], pts[2][0], pts[2][1]], radius=r, fill=255)
        m = Image.fromarray(np.minimum(np.asarray(m), np.asarray(mm)))
    o.paste(p, (bx0, by0), m.resize((bw, bh), Image.LANCZOS))


def stack(A, B, q):
    ea = eio(prog(q, 0.0, 0.75))
    eb = eio(prog(q, 0.12, 1.0))
    o = soft_bg(A, 10)
    o = Image.blend(o, Image.new("RGB", (W, H), tuple(int(c * 255) for c in PAPER)), 0.35)
    # current shot drops back into depth
    if eb < 0.999:
        warp_to(o, A, card_quad(1 - 0.16 * ea, 0.10 * ea, -70 * ea), radius=40 * ea)
    # next shot rides up in front as a card and settles
    sc = 0.90 + 0.10 * eb
    dy = (1 - eb) * (H * 0.95)
    if eb > 0:
        warp_to(o, B, card_quad(sc, 0.0, dy), radius=44 * (1 - eb))
    out = to_np(o)
    if 0 < eb < 0.985:                                            # thin red edge along the card's top
        y = int(round(H / 2 + dy - H / 2 * sc))
        x0, x1 = int(W / 2 - W / 2 * sc + 44 * (1 - eb)), int(W / 2 + W / 2 * sc - 44 * (1 - eb))
        if 0 <= y < H - 4:
            out[y:y + 4, max(0, x0):min(W, x1)] = RED
    return out


def transition(kind, A_fn, B_fn, k):
    n = max(1, E.TDUR[kind])
    q = prog(k, 0, n)
    if kind in ("cut", "cont") or q >= 1:
        return B_fn(1.0, 0.0)
    if kind in ("focus", "open"):
        return focus(A_fn, B_fn, q, paper=(kind == "open"))
    return stack(A_fn(1.0, 0.0), B_fn(1.0, 0.0), q)


# ------------------------------------------------------------ type

LAB_X, LAB_Y = 92, int(H * 0.84)


@lru_cache(maxsize=512)
def glyph(ch, size, fnt):
    f = font(fnt, size * SS)
    h = int(size * 1.25)
    w = max(1, int(math.ceil(f.getlength(ch) / SS)) + 4)
    m = Image.new("L", (w * SS, h * SS), 0)
    ImageDraw.Draw(m).text((2 * SS, (h / 2 + size * 0.36) * SS), ch, font=f, fill=255, anchor="ls")
    return f.getlength(ch) / SS, np.asarray(m.resize((w, h), Image.LANCZOS), np.float32) / 255.0


def focus_text(text, size, fnt, track, t, t_out=None, stagger=0.035, dur=0.42, pad=24):
    """mask of text whose letters come into focus one by one (and defocus out); returns (mask, width)"""
    adv = [glyph(c, size, fnt)[0] for c in text]
    h = int(size * 1.25)
    tw = sum(adv) + track * (len(text) - 1)
    M = np.zeros((h + 2 * pad, int(tw) + 2 * pad + 8), np.float32)
    x = pad + 2.0
    n = len(text)
    for i, c in enumerate(text):
        a_, g = glyph(c, size, fnt)
        ph = eoc(prog(t, i * stagger, i * stagger + dur))
        po = eic(prog(t_out, (n - 1 - i) * stagger * 0.6, (n - 1 - i) * stagger * 0.6 + dur * 0.8)) if t_out is not None else 0.0
        v = ph * (1 - po)
        if v > 0.01 and c != " ":
            r = 9 * (1 - v)
            sc = 1 + 0.18 * (1 - v)
            gi = Image.fromarray((np.pad(g, pad) * 255).astype(np.uint8))
            if abs(sc - 1) > 0.01:
                gw, gh = gi.size
                gi = gi.resize((int(gw * sc), int(gh * sc)), Image.BILINEAR)
                gi = gi.crop(((gi.size[0] - gw) // 2, (gi.size[1] - gh) // 2, (gi.size[0] - gw) // 2 + gw, (gi.size[1] - gh) // 2 + gh))
            if r > 0.3:
                gi = gi.filter(ImageFilter.GaussianBlur(r))
            ga = np.asarray(gi, np.float32) / 255 * min(1.0, v * 1.4)
            xi = int(round(x - pad))
            sl = M[:, max(0, xi):xi + ga.shape[1]]
            sl[:] = np.maximum(sl, ga[:, max(0, -xi):max(0, -xi) + sl.shape[1]])
        x += a_ + track
    return M, tw


def put_text(img, M, x0, y0, col, halo=0.75, hr=14):
    h, w = M.shape
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if X1 <= X0 or Y1 <= Y0:
        return img
    sub = M[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
    if halo:
        ha = to_np(Image.fromarray((sub * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(hr)))[..., None]
        img[Y0:Y1, X0:X1] = comp(img[Y0:Y1, X0:X1], np.clip(ha * 2.2, 0, 1) * halo, PAPER)
    img[Y0:Y1, X0:X1] = comp(img[Y0:Y1, X0:X1], sub[..., None], col)
    return img


def focus_label(img, text, t, dur, size=62):
    if t < 0 or t > dur:
        return img
    pad = 24
    M, tw = focus_text(text, size, F_BLACK, 2, t - 0.12, t - (dur - 0.55), pad=pad)
    h = int(size * 1.25)
    y0 = LAB_Y - h // 2 - pad
    img = put_text(img, M, LAB_X - pad, y0, RED)
    # brackets snap shut around the word, open and fade to leave
    c = eoc(prog(t, 0.0, 0.34)) * (1 - eic(prog(t, dur - 0.35, dur)))
    a = clamp(prog(t, 0.0, 0.08)) * (1 - clamp(prog(t, dur - 0.18, dur)))
    bw, bh = tw + 76 + 60 * (1 - c), h + 26 + 40 * (1 - c)
    return brackets(img, LAB_X + 2 + tw / 2, LAB_Y, bw, bh, arm=30, th=5, a=a)


def label(img, g):
    for text, t_in, t_end in LTIMES:
        if t_in <= g < t_end:
            img = focus_label(img, text, g - t_in, t_end - t_in)
    return img


def counter(img, g):
    sh = E.BY[E.COUNTER[0]]
    lead = E.TDUR[sh["tin"]] / FPS * 0.45
    t = g - sh["t0"] - lead
    dur = sh["d"] - lead
    if t <= 0 or t >= dur:
        return img
    full = f"{E.COUNTER[1]:,}"
    val = int(round(E.COUNTER[1] * eio(prog(t, 0.15, 1.3)) / 10)) * 10
    s = f"{val:,}".rjust(len(full))
    size = 190
    cell = glyph("0", size, F_BLACK)[0]
    comma = glyph(",", size, F_BLACK)[0]
    tw = sum(cell if ch != "," else comma for ch in full)
    vis = eoc(prog(t, 0.0, 0.35)) * (1 - eic(prog(t, dur - 0.3, dur)))
    hgt = int(size * 1.25)
    M = np.zeros((hgt, int(tw) + 8), np.float32)
    x = 4.0
    for ch in s:
        adv = cell if ch != "," else comma
        if ch != " ":
            _, gm = glyph(ch, size, F_BLACK)
            dx = int(round(x + adv / 2 - gm.shape[1] / 2))
            sl = M[:, max(0, dx):dx + gm.shape[1]]
            sl[:] = np.maximum(sl, gm[:, : sl.shape[1]])
        x += adv
    r = 10 * (1 - vis)
    if r > 0.3:
        M = np.asarray(Image.fromarray((M * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(r)), np.float32) / 255
    M = M * vis
    cy = int(H * 0.40)
    pad = 30
    Mp = np.pad(M, pad)
    img = put_text(img, Mp, int(W / 2 - tw / 2) - 4 - pad, cy - hgt // 2 - pad, RED, halo=0.8, hr=18)
    L, lw = focus_text("CIGARETTES / MIN", 40, F_XB, 10, t - 0.4)
    img = put_text(img, L, int(W / 2 - lw / 2) - 24, cy + hgt // 2 - 10, RED * 0.85, halo=0.8)
    c = eoc(prog(t, 0.0, 0.4)) * (1 - eic(prog(t, dur - 0.3, dur)))
    return brackets(img, W / 2, cy + 40, tw + 90 + 80 * (1 - c), hgt + 150 + 60 * (1 - c), arm=54, th=7,
                    a=clamp(prog(t, 0, 0.1)) * (1 - clamp(prog(t, dur - 0.15, dur))))


# --- end logo

def end_logo(img, g):
    if g < E.LOGO_IN:
        return img
    t = g - E.LOGO_IN
    cy = int(H * 0.43)
    c = eoc(prog(t, 0.0, 0.5))
    img = brackets(img, W / 2, cy + 40, lerp(W - 80, 860, c), lerp(H - 140, 520, c), arm=int(lerp(90, 64, c)), th=8,
                   a=clamp(prog(t, 0, 0.12)))
    for k, (word, yy) in enumerate((("GENERAL", -150), ("TOBACCO", 10))):
        M, tw = focus_text(word, 136, F_BLACK, 4, g - E.LOGO_HIT + 0.25 - 0.12 * k, stagger=0.045, dur=0.5)
        img = put_text(img, M, int(W / 2 - tw / 2) - 26, cy + yy - 24, RED, halo=0.85, hr=18)
    ts = g - E.LOGO_SUB
    if ts > 0:
        K, kw = focus_text("KARACHI", 48, F_XB, 22, ts, stagger=0.05, dur=0.4)
        img = put_text(img, K, int(W / 2 - kw / 2) - 24 + 11, cy + 200, RED * 0.9, halo=0.85)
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
    if tin in ("open", "stack", "focus") and k < E.TDUR[tin] + 1:
        prev = E.SHOTS[idx - 1] if idx > 0 else None
        A_fn = (lambda z, r: footage(prev, prev["d"] + tl, z)) if prev else None
        B_fn = lambda z, r: footage(sh, tl, z)
        img = transition(tin, A_fn, B_fn, k)
    else:
        img = footage(sh, tl)
    img = np.ascontiguousarray(img, np.float32)
    img = label(img, t)
    img = counter(img, t)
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
