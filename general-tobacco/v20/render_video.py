"""Render picture for v20 "HEX & HINGE" (YouTube, 1920x1080).  usage: python3 render_video.py WORK_DIR OUT.mp4 [--frames a,b]
WORK_DIR holds shots/<name>/ (1920x1080 PNGs), slow/<name>/ (motion-interpolated slow motion) and cc.json.

Colour: the footage keeps its own look (client) — only a neutral per-shot correction, constant per shot.
Concept: the honeycomb of cigarette ends in a tray, and the hinged doors of the packing machines. Process changes either
  - HEX: the next shot opens through a honeycomb — hexagonal cells grow open one after another in a wave from one
    side (alternating left / right), each with a thin red rim while it grows; the pictures drift slightly (parallax);
  - HINGE: the current shot swings away in 3D like a machine door on its hinge (left or right edge, alternating),
    a thin red line on its free edge, revealing the next shot behind it, which settles from a slight push.
No black or white gaps, so the colour theme never changes. Cuts inside a process are hard cuts on beats.
Type: bottom-left, a red hexagon badge spins in, a paper tab with hex-angled ends slides out of it and the red
process name slides in letter by letter; it all folds back into the badge to leave. Logo: a large red hex outline
draws, GENERAL TOBACCO slides out on a tab, KARACHI below; ends on white.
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
SW, SH = 1920, 1080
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
    i = 1 + int(round(tl * FPS * sh.get("rate", 1.0)))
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
    out = out.filter(ImageFilter.UnsharpMask(radius=1.0, percent=25, threshold=3))
    return correct(to_np(out), sh["src"])


# ------------------------------------------------------------ transitions

def coeffs(dst, src):
    A, b = [], []
    for (x, y), (u, v) in zip(dst, src):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
    return np.linalg.solve(np.array(A, float), np.array(b, float)).tolist()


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



HEX_R = 78.0
_SQ3 = math.sqrt(3)


def _hex_grid():
    """for every pixel: its flat-top hex cell centre and its normalised hex distance to that centre (1 = rim)"""
    x, y = XX, YY
    qf = (2 / 3 * x) / HEX_R
    rf = (-1 / 3 * x + _SQ3 / 3 * y) / HEX_R
    sf = -qf - rf
    q, r, s = np.round(qf), np.round(rf), np.round(sf)
    dq, dr, ds = np.abs(q - qf), np.abs(r - rf), np.abs(s - sf)
    fix_q = (dq > dr) & (dq > ds)
    fix_r = (~fix_q) & (dr > ds)
    q = np.where(fix_q, -r - s, q)
    r = np.where(fix_r, -q - s, r)
    cx = HEX_R * 1.5 * q
    cy = HEX_R * _SQ3 * (r + q / 2)
    lx, ly = np.abs(x - cx) / HEX_R, np.abs(y - cy) / HEX_R
    d = np.maximum(ly * 2 / _SQ3, lx + ly / _SQ3)
    return cx.astype(np.float32), cy.astype(np.float32), d.astype(np.float32)


HCX, HCY, HD = _hex_grid()


def zoomed(img, z):
    if abs(z - 1) < 1e-3:
        return img
    return to_np(to_pil(img).resize((W, H), Image.BICUBIC, box=(W / 2 - W / 2 / z, H / 2 - H / 2 / z,
                                                                  W / 2 + W / 2 / z, H / 2 + H / 2 / z)))


def hexwave(A, B, q, from_left=True):
    # wave order: by the cell centre's distance from the starting side (plus a little vertical ripple)
    u = (HCX / W) if from_left else (1 - HCX / W)
    u = u + 0.08 * np.abs(HCY / H - 0.5)
    start = u * 0.62
    g = np.clip((q - start) / 0.30, 0, 1)
    g = 1 - (1 - g) ** 3                                        # each cell eases open
    inside = np.clip((g * 1.04 - HD) * HEX_R / 1.6 + 0.5, 0, 1)[..., None]
    Az = zoomed(A, 1 + 0.035 * eio(q))
    Bz = zoomed(B, 1.035 - 0.035 * eio(q))
    out = Az * (1 - inside) + Bz * inside
    rim = (np.clip(1 - np.abs(HD - g * 1.04) * HEX_R / 2.0, 0, 1) * ((g > 0.02) & (g < 0.98)))[..., None]
    return comp(out, rim * 0.95, RED)


def hinge(A, B, q, left=True):
    e = eio(q)
    Bz = zoomed(B, lerp(1.06, 1.0, eio(prog(q, 0.1, 1.0))))
    o = to_pil(Bz)
    th = e * math.radians(96)
    if th < math.radians(89.5):
        cw = W * math.cos(th)                                    # projected width
        depth = math.sin(th) * 0.55                              # free edge recedes
        f = 1 / (1 + depth)
        if left:
            quad = [(0, 0), (cw, H / 2 - H / 2 * f), (cw, H / 2 + H / 2 * f), (0, H)]
        else:
            quad = [(W - cw, H / 2 - H / 2 * f), (W, 0), (W, H), (W - cw, H / 2 + H / 2 * f)]
        # the door's face lightens a touch as it turns to the light (never darkens)
        Al = comp(A, 0.18 * math.sin(th), PAPER)
        warp_to(o, Al, quad)
        out = to_np(o)
        xe = int(round(cw)) if left else int(round(W - cw))
        ya, yb = int(H / 2 - H / 2 * f), int(H / 2 + H / 2 * f)
        x0 = max(0, xe - 3) if left else max(0, xe)
        out[ya:yb, x0:x0 + 4] = RED
        return out
    return to_np(o)


_cur = [None]


def transition(kind, A_fn, B_fn, k):
    n = max(1, E.TDUR[kind])
    q = prog(k, 0, n)
    if kind in ("cut", "cont") or q >= 1:
        return B_fn(1.0, 0.0)
    B = B_fn(1.0, 0.0)
    if kind == "open":
        A = np.broadcast_to(PAPER, (H, W, 3)).astype(np.float32).copy()
        return hexwave(A, B, q, True)
    A = A_fn(1.0, 0.0)
    order = [s["name"] for s in E.SHOTS if s["tin"] == kind]
    flip = order.index(_cur[0]) % 2 == 0
    if kind == "hex":
        return hexwave(A, B, q, from_left=not flip)
    return hinge(A, B, q, left=flip)


# ------------------------------------------------------------ type

LAB_X, LAB_Y = 110, int(H * 0.855)


def hex_pts(cx, cy, r, rot=0.0):
    return [(cx + r * math.cos(rot + k * math.pi / 3), cy + r * math.sin(rot + k * math.pi / 3)) for k in range(6)]


def hex_badge(o, cx, cy, r, rot, a=1.0, outline_only=False, width=6):
    if r < 1 or a <= 0.01:
        return
    m = Image.new("L", (W * 1, H * 1), 0)
    d = ImageDraw.Draw(m)
    pts = hex_pts(cx, cy, r, rot)
    if outline_only:
        d.line(pts + [pts[0]], fill=int(255 * a), width=width, joint="curve")
    else:
        d.polygon(pts, fill=int(255 * a))
    o.paste(Image.new("RGB", (W, H), tuple(int(c * 255) for c in RED)), (0, 0), m)
    if not outline_only:
        m2 = Image.new("L", (W, H), 0)
        pi = hex_pts(cx, cy, r * 0.58, rot)
        ImageDraw.Draw(m2).line(pi + [pi[0]], fill=int(255 * a), width=max(2, int(r * 0.09)), joint="curve")
        o.paste(Image.new("RGB", (W, H), tuple(int(c * 255) for c in PAPER)), (0, 0), m2)


@lru_cache(maxsize=1024)
def glyph(ch, size, fnt):
    f = font(fnt, size * SS)
    h = int(size * 1.3)
    w = max(1, int(math.ceil(f.getlength(ch) / SS)) + 6)
    m = Image.new("L", (w * SS, h * SS), 0)
    ImageDraw.Draw(m).text((3 * SS, (h / 2 + size * 0.36) * SS), ch, font=f, fill=255, anchor="ls")
    return f.getlength(ch) / SS, m.resize((w, h), Image.LANCZOS)


def tab_label(img, text, t, dur, x0, yc, size=56, r=46, fnt=None, track=3):
    fnt = fnt or F_BLACK
    if t < 0 or t > dur:
        return img
    adv = [glyph(c, size, fnt)[0] for c in text]
    tw = sum(adv) + track * (len(text) - 1)
    th_ = int(size * 1.45)
    pad = 30
    full = tw + 2 * pad + th_ * 0.3
    out_t = prog(t, dur - 0.45, dur)
    bs = eoc(prog(t, 0.0, 0.28)) * (1 - eic(prog(t, dur - 0.18, dur)))
    rot = (1 - eoc(prog(t, 0.0, 0.32))) * (-math.pi * 2 / 3) + eic(out_t) * (math.pi * 2 / 3)
    ext = eoc(prog(t, 0.18, 0.55)) * (1 - eio(out_t))
    o = to_pil(img)
    # paper tab with hex-angled ends
    tl = full * ext
    if tl > 2:
        m = Image.new("L", (W * 2, H * 2), 0)
        xs = x0 + r * 0.55
        k = th_ / 2 * 0.58
        pts = [(xs, yc - th_ / 2), (xs + tl - k, yc - th_ / 2), (xs + tl, yc), (xs + tl - k, yc + th_ / 2),
               (xs, yc + th_ / 2)]
        ImageDraw.Draw(m).polygon([(x * 2, y * 2) for x, y in pts], fill=240)
        o.paste(Image.new("RGB", (W, H), tuple(int(c * 255) for c in PAPER)), (0, 0), m.resize((W, H), Image.LANCZOS))
        # letters slide in from the badge, clipped to the tab
        tm = Image.new("L", (W, H), 0)
        x = xs + r * 0.55 + pad * 0.6
        n = len(text)
        for i, c in enumerate(text):
            a_, gm = glyph(c, size, fnt)
            ph = eoc(prog(t, 0.32 + i * 0.03, 0.62 + i * 0.03)) * (1 - eic(prog(t, dur - 0.45 + (n - 1 - i) * 0.012, dur - 0.2)))
            if c != " " and ph > 0:
                gx = int(round(x - (1 - ph) * 60))
                gy = int(yc - gm.size[1] / 2)
                tm.paste(Image.new("L", gm.size, 255), (gx, gy), gm.point(lambda v, p=ph: int(v * min(1, p * 1.3))))
            x += a_ + track
        clip = Image.new("L", (W, H), 0)
        ImageDraw.Draw(clip).rectangle([int(xs), 0, max(int(xs), int(xs + tl - 4)), H], fill=255)
        tm = Image.fromarray(np.minimum(np.asarray(tm), np.asarray(clip)))
        o.paste(Image.new("RGB", (W, H), tuple(int(c * 255) for c in RED)), (0, 0), tm)
    hex_badge(o, x0, yc, r * bs, rot, a=clamp(bs * 2))
    return to_np(o)


def label(img, g):
    for text, t_in, t_end in LTIMES:
        if t_in <= g < t_end:
            img = tab_label(img, text, g - t_in, t_end - t_in, LAB_X, LAB_Y)
    return img


# --- end logo

def centred_x0(text, size, r, fnt, track):
    """badge centre x that centres badge + tab on the frame (same geometry as tab_label)"""
    tw = sum(glyph(c, size, fnt)[0] for c in text) + track * (len(text) - 1)
    full = tw + 2 * 30 + int(size * 1.45) * 0.3
    span = r + 0.55 * r + full
    return W / 2 - span / 2 + r


def end_logo(img, g):
    if g < E.LOGO_IN:
        return img
    t = g - E.LOGO_IN
    cy = int(H * 0.46)
    o = to_pil(img)
    dr = eoc(prog(t, 0.0, 0.5))
    hex_badge(o, W / 2, cy, lerp(900, 330, dr), (1 - dr) * 0.6, a=clamp(t * 4), outline_only=True, width=8)
    img = to_np(o)
    img = tab_label(img, "GENERAL TOBACCO", g - E.LOGO_HIT + 0.2, 99, centred_x0("GENERAL TOBACCO", 104, 70, F_BLACK, 3),
                    cy - 20, size=104, r=70)
    ts = g - E.LOGO_SUB
    if ts > 0:
        img = tab_label(img, "KARACHI", ts, 99, centred_x0("KARACHI", 44, 30, F_XB, 18), cy + 110, size=44, r=30,
                        fnt=F_XB, track=18)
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
    if tin in ("open", "hex", "hinge") and k < E.TDUR[tin] + 1:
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
