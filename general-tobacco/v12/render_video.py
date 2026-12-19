"""Render picture for v12 "SLAT & LENS".  usage: python3 render_video.py WORK_DIR OUT.mp4 [--frames a,b]
WORK_DIR holds shots/<name>/ (720x1280 PNGs: stabilised where it measured steadier, else original), slow/<name>/
(motion-interpolated slow motion) and cc.json.

Colour: the footage keeps its own look (client) — only a neutral per-shot correction, constant per shot.
Concept: precision at speed. Section changes either
  - SLATS: the frame splits into five vertical slats that turn in 3D one after another, left to right, each one
    carrying the outgoing shot on its front and the incoming shot on its back; a soft-focus copy of the incoming
    shot sits behind them (no white/black gaps, so the colour theme never changes), thin red slat edges;
  - LENS: a zoom-through — the outgoing shot pushes in with a zoom blur, the incoming one settles from a slight
    zoom out of it, while a thin red lens ring opens from the centre.
Cuts inside a section are hard cuts on beats. Type: a slanted brand-red tab slides in from the left and the white
1-2 word process name rises into it letter by letter; leaves the same way. On the finished cigarettes a count-up
to 5,000 / MIN. Logo: GENERAL / TOBACCO rise letter by letter over the last shot as it falls out of focus, a red
bar draws under them, KARACHI below; ends on white.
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


def soft(img, k=10):
    """soft-focus copy (cheap: downscale, blur, upscale)"""
    p = to_pil(img).resize((W // 8, H // 8), Image.BILINEAR).filter(ImageFilter.GaussianBlur(k / 4))
    return to_np(p.resize((W, H), Image.BICUBIC))


NSL = 5
D3 = 1.9 * W


def slats(A, B, q):
    sw = W / NSL
    st = 0.09
    span = 1 - (NSL - 1) * st
    ps = [eio(prog(q, i * st, i * st + span)) for i in range(NSL)]
    # settled slats show the sharp shot (no seams); only a turning slat has the soft-focus copy behind it
    sb = soft(B)
    out = np.empty_like(B)
    for i, p in enumerate(ps):
        x0, x1 = int(round(i * sw)), int(round((i + 1) * sw))
        out[:, x0:x1] = A[:, x0:x1] if p <= 0 else B[:, x0:x1] if p >= 1 else sb[:, x0:x1]
    Ap, Bp = to_pil(A), to_pil(B)
    o = to_pil(out)
    edges = []
    for i in range(NSL):
        p = ps[i]
        if p <= 0 or p >= 1:
            continue
        th = math.pi * p
        x0, x1 = i * sw, (i + 1) * sw
        c, hw = (x0 + x1) / 2, sw / 2
        if th < math.pi / 2:
            face, a = Ap, th
        else:
            face, a = Bp, th - math.pi
        ca, sa = math.cos(a), math.sin(a)
        if ca < 0.02:
            continue
        if abs(sa) < 0.06:                                         # practically flat: copy, no resampling seam
            xa, xb = int(round(x0)), int(round(x1))
            o.paste(face.crop((xa, 0, xb, H)), (xa, 0))
            continue
        pts = []
        for (sx, y) in ((-1, 0), (1, 0), (1, H), (-1, H)):
            x = c + sx * hw * ca
            z = sx * hw * sa
            s = D3 / (D3 + z)
            pts.append(((x - W / 2) * s + W / 2, (y - H / 2) * s + H / 2))
        xs = [pp[0] for pp in pts]
        ys = [pp[1] for pp in pts]
        bx0, by0 = int(math.floor(min(xs))), int(math.floor(min(ys)))
        bx1, by1 = int(math.ceil(max(xs))), int(math.ceil(max(ys)))
        bw, bh = bx1 - bx0, by1 - by0
        if bw < 2:
            continue
        crop = face.crop((int(x0), 0, int(math.ceil(x1)), H))
        cwid = crop.size[0]
        cf = coeffs([(px - bx0, py - by0) for px, py in pts], [(0, 0), (cwid, 0), (cwid, H), (0, H)])
        img = crop.transform((bw, bh), Image.PERSPECTIVE, cf, Image.BICUBIC)
        sheen = 0.14 * abs(sa)                                         # a light catch as it turns (never darker)
        if sheen > 0.01:
            img = Image.blend(img, Image.new("RGB", img.size, (255, 255, 255)), sheen)
        m = Image.new("L", (bw * 2, bh * 2), 0)
        ImageDraw.Draw(m).polygon([((px - bx0) * 2, (py - by0) * 2) for px, py in pts], fill=255)
        o.paste(img, (bx0, by0), m.resize((bw, bh), Image.LANCZOS))
        if abs(sa) > 0.12:
            edges.append(pts)
    d = ImageDraw.Draw(o)
    col = tuple(int(c * 255) for c in E.RED)
    for pts in edges:                                              # one thin red edge per turning slat
        d.line([pts[1], pts[2]], fill=col, width=2)
    return to_np(o)


def zoom_blur(fn, z, strength):
    n = 4 if strength > 0.02 else 1
    acc = None
    for j in range(n):
        im = fn(z * (1 + 0.025 * strength * j), 0.0)
        acc = im if acc is None else acc + im
    return acc / n


def lens(A_fn, B_fn, q):
    s = math.sin(math.pi * q)
    za = 1 + 0.32 * eio(prog(q, 0.0, 0.62))
    zb = 1.22 - 0.22 * eoc(prog(q, 0.38, 1.0))
    w = eio(prog(q, 0.36, 0.64))
    a = zoom_blur(A_fn, za, s) if w < 0.999 else 0
    b = zoom_blur(B_fn, zb, s) if w > 0.001 else 0
    out = a * (1 - w) + b * w
    r = lerp(60, 1250, eoc(q))
    ring = np.clip((3.0 - np.abs(RR - r)) / 1.2, 0, 1)[..., None] * s * 0.95
    return comp(out, ring, RED)


def transition(kind, A_fn, B_fn, k):
    n = max(1, E.TDUR[kind])
    q = prog(k, 0, n)
    if kind in ("cut", "cont") or q >= 1:
        return B_fn(1.0, 0.0)
    if kind == "lens":
        return lens(A_fn, B_fn, q)
    B = B_fn(1.04 - 0.04 * eoc(prog(q, 0.3, 1.0)), 0.0)
    A = np.broadcast_to(PAPER, (H, W, 3)).astype(np.float32) if kind == "open" else A_fn(1.0, 0.0)
    return slats(A, B, q)


# ------------------------------------------------------------ type

SKEW = math.tan(math.radians(12))
LAB_X, LAB_Y = 60, int(H * 0.835)


@lru_cache(maxsize=24)
def tab_art(text, size, th, pad, fnt=F_BI, track=1):
    """per-letter white masks for `text` and the slanted tab geometry (2x supersampled, downsampled)"""
    f = font(fnt, size * SS)
    letters, x = [], pad * SS + th * SS * SKEW * 0.5
    base = (th / 2 + size * 0.36) * SS
    for ch in text:
        wch = f.getlength(ch)
        if ch != " ":
            m = Image.new("L", (int(wch + size * SS * 0.6), th * SS), 0)
            ImageDraw.Draw(m).text((size * SS * 0.15, base), ch, font=f, fill=255, anchor="ls")
            letters.append((x - size * SS * 0.15, m))
        x += wch + track * SS
    bw = int((x - track * SS) / SS + pad + th * SKEW * 0.5)
    out = []
    for lx, m in letters:
        mw = m.size[0] // SS
        out.append((lx / SS, np.asarray(m.resize((mw, th), Image.LANCZOS), np.float32) / 255.0))
    tab = Image.new("L", (bw * SS, th * SS), 0)
    s = th * SS * SKEW
    ImageDraw.Draw(tab).polygon([(s, 0), (bw * SS, 0), (bw * SS - s, th * SS), (0, th * SS)], fill=255)
    return bw, np.asarray(tab.resize((bw, th), Image.LANCZOS), np.float32) / 255.0, out


def tab(img, text, t, dur, size=60, th=104, pad=30, x0=LAB_X, yc=LAB_Y):
    """slanted red tab slides out from the left edge of its slot; letters rise into it one by one as it passes,
    and drop out left to right before the tab slides back"""
    bw, T, letters = tab_art(text, size, th, pad)
    qin = eoc(prog(t, 0.0, 0.5))
    qout = eic(prog(t, dur - 0.42, dur))
    xr = bw * qin * (1 - qout) + 0.0
    if xr < 1:
        return img
    y0 = int(yc - th / 2)
    reg = img[y0:y0 + th, x0:x0 + bw].copy()
    # tab: slides (not stretches) out of the slot's left edge
    off = int(round(bw - xr))
    tabm = np.zeros((th, bw), np.float32)
    tabm[:, : bw - off] = T[:, off:]
    reg = reg * (1 - 0.14 * tabm[..., None])
    reg = comp(reg, tabm[..., None], RED)
    txt = np.zeros((th, bw), np.float32)
    for lx, m in letters:
        frac = lx / bw
        ti = 0.02 + 0.22 * (1 - frac)                             # the tab slides in right end first
        rise = eoc(prog(t, ti, ti + 0.4))
        to = dur - 0.62 + 0.22 * frac
        drop = eic(prog(t, to, to + 0.26))
        dy = int(round((1 - rise) * th * 0.8 + drop * th * 0.8))
        if dy >= th:
            continue
        xs = int(round(lx)) - off
        mw = m.shape[1]
        a0, a1 = max(0, xs), min(bw, xs + mw)
        if a1 <= a0:
            continue
        txt[dy:, a0:a1] = np.maximum(txt[dy:, a0:a1], m[: th - dy, a0 - xs:a1 - xs])
    reg = comp(reg, (txt * tabm)[..., None], WHITE)
    img[y0:y0 + th, x0:x0 + bw] = reg
    return img


def label(img, g):
    for text, t_in, t_end in LTIMES:
        if t_in <= g < t_end:
            img = tab(img, text, g - t_in, t_end - t_in)
    return img


# --- 5,000 / MIN count-up

@lru_cache(maxsize=1)
def digit_cell():
    f = font(F_BI, 96 * SS)
    return max(f.getlength(c) for c in "0123456789") / SS


def counter(img, g):
    name, target, unit = E.COUNTER
    s = E.BY[name]
    t_in = s["t0"] + 0.12
    t_end = s["t0"] + s["d"] - 0.06
    if not (t_in <= g < t_end):
        return img
    t, dur = g - t_in, t_end - t_in
    v = int(round(target * eoc(prog(t, 0.35, 2.1)) / 10.0)) * 10
    txt = f"{v:,}"
    # fixed-width layout so the tab never jitters: draw into a slot sized for the final value
    th, size, pad = 150, 96, 34
    fb = font(F_BI, size * SS)
    fu = font(F_BI, 50 * SS)
    cell = digit_cell()
    full = f"{target:,}"
    wd = sum(cell if c.isdigit() else fb.getlength(c) / SS for c in full)
    wu = fu.getlength(unit) / SS
    bw = int(pad + th * SKEW * 0.5 + wd + 22 + wu + pad + th * SKEW * 0.5)
    tabim = Image.new("L", (bw * SS, th * SS), 0)
    sk = th * SS * SKEW
    ImageDraw.Draw(tabim).polygon([(sk, 0), (bw * SS, 0), (bw * SS - sk, th * SS), (0, th * SS)], fill=255)
    T = np.asarray(tabim.resize((bw, th), Image.LANCZOS), np.float32) / 255.0
    tm = Image.new("L", (bw * SS, th * SS), 0)
    d = ImageDraw.Draw(tm)
    base = (th / 2 + size * 0.36) * SS
    x = (pad + th * SKEW * 0.5 + wd) * SS                           # right-aligned digits
    for ch in reversed(txt):
        cw = cell * SS if ch.isdigit() else fb.getlength(ch)
        d.text((x - cw / 2, base), ch, font=fb, fill=255, anchor="ms")
        x -= cw
    xu = (pad + th * SKEW * 0.5 + wd + 22) * SS
    d.text((xu, base), unit, font=fu, fill=255, anchor="ls")
    M = np.asarray(tm.resize((bw, th), Image.LANCZOS), np.float32) / 255.0
    qin = eoc(prog(t, 0.0, 0.5))
    qout = eic(prog(t, dur - 0.42, dur))
    xr = bw * qin * (1 - qout)
    if xr < 1:
        return img
    off = int(round(bw - xr))
    y0 = int(LAB_Y + 104 / 2 - th)
    reg = img[y0:y0 + th, LAB_X:LAB_X + bw].copy()
    tabm = np.zeros((th, bw), np.float32)
    tabm[:, : bw - off] = T[:, off:]
    txm = np.zeros((th, bw), np.float32)
    txm[:, : bw - off] = M[:, off:]
    rise = eoc(prog(t, 0.15, 0.55))
    dy = int(round((1 - rise) * th * 0.6))
    if dy:
        txm[dy:] = txm[: th - dy].copy()
        txm[:dy] = 0
    reg = reg * (1 - 0.14 * tabm[..., None])
    reg = comp(reg, tabm[..., None], RED)
    reg = comp(reg, (txm * tabm)[..., None], WHITE)
    img[y0:y0 + th, LAB_X:LAB_X + bw] = reg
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
def word_letters(text, size, fnt, track):
    f = font(fnt, size * SS)
    lh = int(size * 1.15)
    out, x = [], 0.0
    for ch in text:
        wch = f.getlength(ch)
        m = Image.new("L", (int(wch + size * SS * 0.3), lh * SS), 0)
        ImageDraw.Draw(m).text((size * SS * 0.15, (lh * 0.5 + size * 0.36) * SS), ch, font=f, fill=255, anchor="ls")
        mw = m.size[0] // SS
        out.append((x / SS - size * 0.15, np.asarray(m.resize((mw, lh), Image.LANCZOS), np.float32) / 255.0))
        x += wch + track * SS
    return (x - track * SS) / SS, lh, out


def rise_word(img, text, cx, yc, t, size, fnt=F_BLACK, track=2, stagger=0.05, col=RED):
    tw, lh, letters = word_letters(text, size, fnt, track)
    x0 = int(cx - tw / 2)
    y0 = int(yc - lh / 2)
    lay = np.zeros((lh, int(tw + size), 4), np.float32)
    any_ = False
    for k, (lx, m) in enumerate(letters):
        r = eoc(prog(t, k * stagger, k * stagger + 0.55))
        if r <= 0:
            continue
        any_ = True
        dy = int(round((1 - r) * lh))
        xs = int(round(lx)) + int(size * 0.15)
        mw = m.shape[1]
        a = m[: lh - dy]
        tgt = lay[dy:, xs:xs + mw, 3]
        tgt[:] = np.maximum(tgt, a[:, : tgt.shape[1]])
    if not any_:
        return img
    lay[..., :3] = col
    return put(img, lay, x0 - int(size * 0.15), y0)


def end_logo(img, g):
    if g < E.LOGO_IN:
        return img
    t = g - E.LOGO_IN
    yc = H * 0.41
    img = rise_word(img, "GENERAL", W / 2, yc - 70, t, 128)
    img = rise_word(img, "TOBACCO", W / 2, yc + 70, t - 0.18, 128)
    # red bar draws under the words on the hit
    tb = g - E.LOGO_HIT
    if tb > 0:
        q = eoc(prog(tb, 0.25, 0.95))
        bw = 560 * q
        if bw > 1:
            y = int(yc + 168)
            x0 = int(W / 2 - 280)
            lay = Image.new("L", (W * SS, 16 * SS), 0)
            s = 16 * SS * SKEW
            ImageDraw.Draw(lay).polygon([(x0 * SS + s, 0), ((x0 + bw) * SS, 0), ((x0 + bw) * SS - s, 16 * SS),
                                         (x0 * SS, 16 * SS)], fill=255)
            a = np.asarray(lay.resize((W, 16), Image.LANCZOS), np.float32)[..., None] / 255.0
            img[y:y + 16] = comp(img[y:y + 16], a, RED)
    ts = g - E.LOGO_SUB
    if ts > 0:
        img = rise_word(img, "KARACHI", W / 2, yc + 245, ts, 56, fnt=F_XB, track=24, stagger=0.04)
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
    if tin in ("open", "slats", "lens") and k < E.TDUR[tin] + 1:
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
