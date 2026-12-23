"""Render picture for v14 "DRUM & FLUTE".  usage: python3 render_video.py WORK_DIR OUT.mp4 [--frames a,b]
WORK_DIR holds shots/<name>/ (720x1280 PNGs), slow/<name>/ (motion-interpolated slow motion) and cc.json.

Colour: the footage keeps its own look (client) — only a neutral per-shot correction, constant per shot.
Concept: the maker's fluted drums, which carry the cigarettes round in grooves. Section changes either
  - DRUM: the picture is the face of a drum that rolls — the shot turns up and away in 3D while the next one rolls
    in from underneath, a thin red line on the edge between them;
  - FLUTE: the picture splits into horizontal flutes that slide off sideways, alternate ways, one after another
    (parallax), each with a red trailing edge, uncovering the next shot settling behind.
No black or white gaps, so the colour theme never changes. Cuts inside a section are hard cuts on beats.
Type: a red rod (rounded capsule) rolls out bottom-left and the white process name rolls onto it letter by letter
like digits on a drum counter; it rolls off the same way. Logo: a big red rod with GENERAL TOBACCO rolling on,
KARACHI below; ends on white.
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


def soft_bg(B):
    p = to_pil(B).resize((W // 8, H // 8), Image.BILINEAR).filter(ImageFilter.GaussianBlur(6))
    return p.resize((W, H), Image.BILINEAR)


def hline(img, pts, col=None, th=4.0):
    """anti-aliased red line between two points (supersampled)"""
    (x0, y0), (x1, y1) = pts
    ya, yb = int(max(0, min(y0, y1) - th - 2)), int(min(H, max(y0, y1) + th + 2))
    if yb <= ya:
        return img
    m = Image.new("L", (W * 2, (yb - ya) * 2), 0)
    ImageDraw.Draw(m).line([(x0 * 2, (y0 - ya) * 2), (x1 * 2, (y1 - ya) * 2)], fill=255, width=int(th * 2))
    a = np.asarray(m.resize((W, yb - ya), Image.LANCZOS), np.float32)[..., None] / 255
    img[ya:yb] = comp(img[ya:yb], a, RED if col is None else col)
    return img


DCAM = 1.9 * H                                # camera distance for the drum


def face_quad(th):
    """screen corners of a cube face (front face rotated by th about the horizontal axis through the centre)"""
    c, s = math.cos(th), math.sin(th)
    out = []
    for x, y in ((-W / 2, -H / 2), (W / 2, -H / 2), (W / 2, H / 2), (-W / 2, H / 2)):
        z = -H / 2
        yr, zr = y * c + z * s, -y * s + z * c
        k = DCAM / (DCAM + zr + H / 2)
        out.append((W / 2 + x * k, H / 2 + yr * k, zr))
    return out


def paste_face(o, img, quad):
    xs, ys = [p[0] for p in quad], [p[1] for p in quad]
    if max(ys) - min(ys) < 2:
        return
    cf = coeffs([(x, y) for x, y, _ in quad], [(0, 0), (W, 0), (W, H), (0, H)])
    warped = to_pil(img).transform((W, H), Image.PERSPECTIVE, cf, Image.BICUBIC)
    m = Image.new("L", (W * 2, H * 2), 0)
    ImageDraw.Draw(m).polygon([(x * 2, y * 2) for x, y, _ in quad], fill=255)
    o.paste(warped, (0, 0), m.resize((W, H), Image.LANCZOS))


def drum(A, B, q):
    th = math.pi / 2 * eio(q)
    o = soft_bg(B)
    qa, qb = face_quad(th), face_quad(th - math.pi / 2)
    # the face nearer the camera is drawn last
    faces = [(A, qa), (B, qb)]
    faces.sort(key=lambda f: -sum(p[2] for p in f[1]))
    for img, qd in faces:
        if th < math.pi / 2 - 1e-3 or img is B:
            paste_face(o, img, qd)
    out = to_np(o)
    edge = (qa[3][:2], qa[2][:2])                                  # A's bottom edge = B's top edge
    if 0.02 < q < 0.98:
        out = hline(out, edge, th=4.0)
    return out


NFL = 5                                       # flutes


def flute(A, B_fn, q):
    hb = H / NFL
    bx = int(round(90 * (1 - eoc(prog(q, 0.1, 1.0)))))
    B = B_fn(1.05 - 0.05 * eoc(prog(q, 0.1, 1.0)), 0.0)
    out = np.empty_like(B)
    if bx:
        out[:, : W - bx] = B[:, bx:]
        out[:, W - bx:] = B[:, -1:]
    else:
        out[:] = B
    for i in range(NFL):
        y0, y1 = int(round(i * hb)), int(round((i + 1) * hb))
        p = eio(prog(q, 0.07 * i, 0.66 + 0.07 * i))
        if p >= 1:
            continue
        d = -1                                                     # all slide left: a stepped wipe
        off = p * (W + 40)
        band = A[y0:y1]
        xo = int(round(d * off))
        if abs(xo) >= W:
            continue
        if d < 0:
            xs = -xo
            out[y0:y1, : W - xs] = band[:, xs:]
            edge_x = W - xs
        else:
            out[y0:y1, xo:] = band[:, : W - xo]
            edge_x = xo
        if 0 < p:                                                  # red trailing edge
            e0, e1 = (edge_x, edge_x + 4) if d < 0 else (edge_x - 4, edge_x)
            e0, e1 = max(0, e0), min(W, e1)
            if e1 > e0:
                out[y0:y1, e0:e1] = RED
    return out


def transition(kind, A_fn, B_fn, k):
    n = max(1, E.TDUR[kind])
    q = prog(k, 0, n)
    if kind in ("cut", "cont") or q >= 1:
        return B_fn(1.0, 0.0)
    A = np.broadcast_to(PAPER, (H, W, 3)).astype(np.float32) if kind == "open" else A_fn(1.0, 0.0)
    if kind == "drum":
        return drum(A, B_fn(1.0, 0.0), q)
    return flute(A, B_fn, q)


# ------------------------------------------------------------ type

LAB_X, LAB_Y = 60, int(H * 0.835)


@lru_cache(maxsize=256)
def glyph(ch, size, fnt, col_h):
    f = font(fnt, size * SS)
    w = max(1, int(math.ceil(f.getlength(ch) / SS)) + 4)
    m = Image.new("L", (w * SS, col_h * SS), 0)
    ImageDraw.Draw(m).text((2 * SS, (col_h / 2 + size * 0.36) * SS), ch, font=f, fill=255, anchor="ls")
    return f.getlength(ch) / SS, np.asarray(m.resize((w, col_h), Image.LANCZOS), np.float32) / 255.0


def roll_text(text, size, fnt, h, track, t, t_out=None, stagger=0.035, dur=0.32):
    """mask (h tall) of text whose letters roll in from below like a drum counter (and out upwards)"""
    adv = [glyph(c, size, fnt, h)[0] for c in text]
    tw = sum(adv) + track * (len(text) - 1)
    M = np.zeros((h, int(tw) + 8), np.float32)
    x = 2.0
    for i, c in enumerate(text):
        a, g = glyph(c, size, fnt, h)
        ph = eoc(prog(t, i * stagger, i * stagger + dur))
        po = eic(prog(t_out, i * stagger * 0.7, i * stagger * 0.7 + dur * 0.8)) if t_out is not None else 0.0
        if ph > 0 and po < 1 and c != " ":
            # roll in: from below, squashed (turning on the drum) -> upright; roll out: upright -> up, squashed
            if po > 0:
                sy, dy = math.cos(po * math.pi / 2), -po * h * 0.55
            else:
                sy, dy = math.sin(ph * math.pi / 2), (1 - ph) * h * 0.55
            gh = max(1, int(round(h * max(sy, 0.02))))
            gi = Image.fromarray((g * 255).astype(np.uint8)).resize((g.shape[1], gh), Image.BILINEAR)
            ga = np.asarray(gi, np.float32) / 255 * (0.35 + 0.65 * max(sy, 0))
            y0 = int(round((h - gh) / 2 + dy))
            ya, yb = max(0, y0), min(h, y0 + gh)
            xi = int(round(x))
            if yb > ya:
                sl = M[ya:yb, xi:xi + g.shape[1]]
                sl[:] = np.maximum(sl, ga[ya - y0:yb - y0, : sl.shape[1]])
        x += a + track
    return M


def pill_mask(w, h, x_from=0.0):
    """capsule mask of width w (>= h), height h, optionally starting at x_from"""
    w = max(w, 1.0)
    S = 3
    m = Image.new("L", (int(math.ceil(w + x_from)) * S + S, h * S), 0)
    ImageDraw.Draw(m).rounded_rectangle([x_from * S, 0, (x_from + w) * S - 1, h * S - 1], radius=h * S / 2, fill=255)
    return np.asarray(m.resize((m.size[0] // S, h), Image.LANCZOS), np.float32) / 255.0


def rod_label(img, text, t, dur, h=96, size=52, track=3):
    T = roll_text(text, size, F_BLACK, h, track, t - 0.06, t - (dur - 0.5), stagger=0.03)
    bw = T.shape[1] + 2 * 40
    grow = eio(prog(t, 0.0, 0.16 + 0.03 * len(text)))              # the rod's end keeps just ahead of the letters
    shrink = eio(prog(t, dur - 0.52, dur - 0.04))                     # its left end follows the letters rolling off
    if grow <= 0 or shrink >= 1:
        return img
    full = h + (bw - h) * grow
    w = full - (full - h) * shrink                               # collapses towards its right end
    x_from = (full - w)
    sc = clamp(grow * 3) * (1 - clamp((shrink - 0.8) * 5))
    if sc < 1:
        hh = max(2, int(h * sc))
        P = np.zeros((h, int(math.ceil(full)) + 2), np.float32)
        pm = pill_mask(max(hh, w * sc), hh, x_from)
        y = (h - hh) // 2
        P[y:y + hh, : pm.shape[1]] = pm[:, : P.shape[1]]
    else:
        P = pill_mask(w, h, x_from)
    x0, y0 = LAB_X, LAB_Y - h // 2
    pw = min(P.shape[1], W - x0)
    reg = img[y0:y0 + h, x0:x0 + pw]
    a = P[:, :pw, None]
    sh = 1.0 - 0.10 * (np.abs(np.linspace(-1, 1, h))[:, None, None] ** 2)        # round rod: edges a touch deeper
    reg = comp(reg, a, RED * sh)
    tm = np.zeros((h, pw), np.float32)
    tx = 40
    n = min(T.shape[1], pw - tx)
    if n > 0:
        tm[:, tx:tx + n] = T[:, :n]
    reg = comp(reg, (tm * P[:, :pw])[..., None], WHITE)
    img[y0:y0 + h, x0:x0 + pw] = reg
    return img


def label(img, g):
    for text, t_in, t_end in LTIMES:
        if t_in <= g < t_end:
            img = rod_label(img, text, g - t_in, t_end - t_in)
    return img


# --- end logo

def end_logo(img, g):
    if g < E.LOGO_IN:
        return img
    t = g - E.LOGO_IN
    h, size, track = 160, 76, 4
    T = roll_text("GENERAL TOBACCO", size, F_BLACK, h, track, g - E.LOGO_IN - 0.12, stagger=0.035, dur=0.38)
    bw = T.shape[1] + 2 * 64
    grow = eoc(prog(t, 0.0, 0.55))
    sc = clamp(grow * 3)
    yc = int(H * 0.44)
    full = h + (bw - h) * grow
    hh = max(2, int(h * sc))
    pm = pill_mask(max(hh, full * sc), hh)
    x0 = int(W / 2 - bw / 2)
    xs = int(W / 2 - pm.shape[1] / 2)                             # grows from the centre
    y0 = yc - hh // 2
    # soft paper glow behind the rod so it reads on any background
    gl = np.zeros((H, W), np.float32)
    gl[y0:y0 + hh, xs:xs + pm.shape[1]] = pm[:, : W - xs]
    gl = to_np(Image.fromarray((gl * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(26))).reshape(H, W, -1)[..., :1]
    img = comp(img, np.clip(gl * 1.6, 0, 1) * 0.55, PAPER)
    reg = img[y0:y0 + hh, xs:xs + pm.shape[1]]
    shd = 1.0 - 0.10 * (np.abs(np.linspace(-1, 1, hh))[:, None, None] ** 2)
    img[y0:y0 + hh, xs:xs + pm.shape[1]] = comp(reg, pm[..., None], RED * shd)
    if True:
        ty = yc - h // 2
        tx = int(W / 2 - T.shape[1] / 2)
        a = T[..., None]
        img[ty:ty + h, tx:tx + T.shape[1]] = comp(img[ty:ty + h, tx:tx + T.shape[1]], a, WHITE)
    ts = g - E.LOGO_SUB
    if ts > 0:
        K = roll_text("KARACHI", 56, F_XB, 80, 20, ts, stagger=0.05, dur=0.35)
        pd = 36
        Kp = np.pad(K, pd)
        ky = yc + h // 2 + 30 - pd
        kx = int(W / 2 - K.shape[1] / 2 + 10) - pd
        hl = to_np(Image.fromarray((Kp * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(12)))[..., None]
        reg = img[ky:ky + Kp.shape[0], kx:kx + Kp.shape[1]]
        reg = comp(reg, np.clip(hl * 2.2, 0, 1) * 0.8, PAPER)
        img[ky:ky + Kp.shape[0], kx:kx + Kp.shape[1]] = comp(reg, Kp[..., None], RED)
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
    if tin in ("open", "drum", "flute") and k < E.TDUR[tin] + 1:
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
