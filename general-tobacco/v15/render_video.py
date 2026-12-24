"""Render picture for v15 "GLASS & GRID".  usage: python3 render_video.py WORK_DIR OUT.mp4 [--frames a,b]
WORK_DIR holds shots/<name>/ (720x1280 PNGs), slow/<name>/ (motion-interpolated slow motion) and cc.json.

Colour: the footage keeps its own look (client) — only a neutral per-shot correction, constant per shot.
Concept: the line's glass guards and its bright cream hall. Section changes either
  - GRID: the picture breaks into a 3x5 grid of cards that flip over in 3D one after another, diagonally from the top
    left, each with the next shot on its back;
  - GLASS: a slanted pane of frosted glass sweeps across right to left; the next shot is behind it, the current one
    slides away ahead of it (parallax), one thin red line on its trailing edge.
No black or white gaps, so the colour theme never changes. Cuts inside a section are hard cuts on beats.
Type: numbered steps — a red square with the step number pops in and a frosted-glass plate with the red process
name slides out of it; it slides back in to leave. 5,500 / MIN counts up on a frosted card over the mass flow.
Logo: a frosted card with GENERAL TOBACCO revealed by a glass sweep, KARACHI below; ends on white.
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


GC, GR = 3, 5


def grid(A, B, q):
    o = soft_bg(B)
    tw, th = W / GC, H / GR
    Ap, Bp = to_pil(A), to_pil(B)
    for r in range(GR):
        for c in range(GC):
            d = (c + r) / (GC + GR - 2)
            f = eio(prog(q, d * 0.5, d * 0.5 + 0.5))
            x0, y0 = int(round(c * tw)), int(round(r * th))
            x1, y1 = int(round((c + 1) * tw)), int(round((r + 1) * th))
            if f <= 0:
                o.paste(Ap.crop((x0, y0, x1, y1)), (x0, y0))
                continue
            if f >= 1:
                o.paste(Bp.crop((x0, y0, x1, y1)), (x0, y0))
                continue
            th_ = f * math.pi
            front = th_ < math.pi / 2
            tile = (Ap if front else Bp).crop((x0, y0, x1, y1))
            a = th_ if front else math.pi - th_
            cs, sn = math.cos(a), math.sin(a)
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            hw, hh = (x1 - x0) / 2 * cs, (y1 - y0) / 2
            k = 0.22 * sn
            fl, fr = (1 + k, 1 - k) if front else (1 - k, 1 + k)
            sc = 1 - 0.06 * sn                                    # the card lifts off a touch as it turns
            quad = [(cx - hw * sc, cy - hh * fl * sc), (cx + hw * sc, cy - hh * fr * sc),
                    (cx + hw * sc, cy + hh * fr * sc), (cx - hw * sc, cy + hh * fl * sc)]
            if hw < 1.5:
                continue
            bx0 = int(math.floor(min(p[0] for p in quad))); by0 = int(math.floor(min(p[1] for p in quad)))
            bx1 = int(math.ceil(max(p[0] for p in quad))); by1 = int(math.ceil(max(p[1] for p in quad)))
            bw, bh = bx1 - bx0, by1 - by0
            tw_, th2 = tile.size
            cf = coeffs([(x - bx0, y - by0) for x, y in quad], [(0, 0), (tw_, 0), (tw_, th2), (0, th2)])
            img = tile.transform((bw, bh), Image.PERSPECTIVE, cf, Image.BICUBIC)
            m = Image.new("L", (bw * 2, bh * 2), 0)
            ImageDraw.Draw(m).polygon([((x - bx0) * 2, (y - by0) * 2) for x, y in quad], fill=255)
            o.paste(img, (bx0, by0), m.resize((bw, bh), Image.LANCZOS))
    return to_np(o)


SLANT = 0.14                                  # pane slant (x shift per y)
PANE = 300


def glass(A_fn, B_fn, q, paper=False):
    e = eio(q)
    # pane's leading edge x at mid-height travels from W + PANE to -PANE - slant
    xm = lerp(W + PANE * 0.2 + H * SLANT / 2, -PANE - H * SLANT / 2, e)
    A = np.broadcast_to(PAPER, (H, W, 3)).astype(np.float32) if paper else A_fn(1.0 + 0.02 * e, 0.0)
    B = B_fn(1.05 - 0.05 * eoc(prog(q, 0.15, 1.0)), 0.0)
    # parallax: A drifts left, B settles from the right
    sa, sb = int(round(-60 * e)), int(round(70 * (1 - eoc(prog(q, 0.15, 1.0)))))
    A2 = np.roll(A, sa, axis=1)
    if sa:
        A2[:, sa:] = A[:, -1:]
    B2 = np.roll(B, sb, axis=1)
    if sb:
        B2[:, :sb] = B[:, :1]
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    lead = xm + (yy - H / 2) * SLANT                              # leading (left) edge of the pane
    trail = lead + PANE
    a_lead = np.clip(lead - xx + 0.5, 0, 1)                       # 1 left of the leading edge (still A)
    a_trail = np.clip(xx - trail + 0.5, 0, 1)                     # 1 right of the trailing edge (now B)
    inside = 1 - a_lead - a_trail
    u = np.clip((xx - lead) / PANE, 0, 1)                         # 0 at lead -> 1 at trail
    out = A2 * a_lead[..., None] + B2 * a_trail[..., None]
    if inside.max() > 0:
        Af = to_np(to_pil(A2).filter(ImageFilter.GaussianBlur(12)))
        Bf = to_np(to_pil(B2).filter(ImageFilter.GaussianBlur(12)))
        fro = Af * (1 - u[..., None]) + Bf * u[..., None]
        fro = fro * 0.86 + 0.14                                   # frosted: lifted, soft
        out = out + fro * inside[..., None]
        # highlight on the leading edge, thin red line on the trailing edge
        hl = np.clip(1 - np.abs(xx - lead - 3) / 2.5, 0, 1)[..., None] * 0.6
        out = comp(out, hl, WHITE)
        rl = np.clip(1 - np.abs(xx - trail + 2) / 2.5, 0, 1)[..., None]
        out = comp(out, rl, RED)
    return out


def transition(kind, A_fn, B_fn, k):
    n = max(1, E.TDUR[kind])
    q = prog(k, 0, n)
    if kind in ("cut", "cont") or q >= 1:
        return B_fn(1.0, 0.0)
    if kind in ("glass", "open"):
        return glass(A_fn, B_fn, q, paper=(kind == "open"))
    return grid(A_fn(1.0, 0.0), B_fn(1.0, 0.0), q)


# ------------------------------------------------------------ type

LAB_X, LAB_Y = 60, int(H * 0.835)


@lru_cache(maxsize=64)
def text_mask(text, size, fnt, h, track=0):
    f = font(fnt, size * SS)
    tw = sum(f.getlength(c) for c in text) + (len(text) - 1) * track * SS
    w = int(tw / SS) + 8
    m = Image.new("L", (w * SS, h * SS), 0)
    x = 4 * SS
    d = ImageDraw.Draw(m)
    for ch in text:
        d.text((x, (h / 2 + size * 0.36) * SS), ch, font=f, fill=255, anchor="ls")
        x += f.getlength(ch) + track * SS
    return np.asarray(m.resize((w, h), Image.LANCZOS), np.float32) / 255.0


def frost(img, x0, y0, w, h, alpha, strength=0.8, r=10):
    """frosted glass plate: blur what is behind, lift it towards paper; alpha = (h, w) coverage"""
    pad = 2 * r
    X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x0 + w + pad), min(H, y0 + h + pad)
    reg = to_pil(img[Y0:Y1, X0:X1]).filter(ImageFilter.GaussianBlur(r))
    reg = to_np(reg)[y0 - Y0:y0 - Y0 + h, x0 - X0:x0 - X0 + w]
    fr = reg * (1 - strength) + PAPER * strength
    img[y0:y0 + h, x0:x0 + w] = comp(img[y0:y0 + h, x0:x0 + w], alpha[..., None], fr)
    return img


def step_label(img, text, num, t, dur, h=110):
    sq = eoc(prog(t, 0.0, 0.28)) * (1 - eic(prog(t, dur - 0.22, dur)))
    sl = eoc(prog(t, 0.18, 0.62)) * (1 - eio(prog(t, dur - 0.5, dur - 0.18)))
    if sq <= 0:
        return img
    T = text_mask(text, 58, F_BLACK, h, 2)
    pw = T.shape[1] + 2 * 30
    x0, y0 = LAB_X, LAB_Y - h // 2
    # plate slides out from behind the square
    if sl > 0.002:
        vis = int(round(pw * sl))
        px = x0 + h - 2
        if vis > 1:
            al = np.ones((h, vis), np.float32)
            al[:, -1] = (pw * sl) % 1 or 1
            img = frost(img, px, y0, vis, h, al)
            # text rides with the plate: its right part is what shows
            Tm = np.zeros((h, pw), np.float32)
            Tm[:, 30:30 + T.shape[1]] = T
            seg = Tm[:, pw - vis:]
            img[y0:y0 + h, px:px + vis] = comp(img[y0:y0 + h, px:px + vis], seg[..., None], RED)
            # thin red base line under the plate
            img[y0 + h - 4:y0 + h, px:px + vis] = comp(img[y0 + h - 4:y0 + h, px:px + vis], np.ones((4, vis, 1)), RED)
    # square with the step number, scaled from its centre
    s = int(round(h * sq))
    if s >= 2:
        cx, cy = x0 + h // 2, LAB_Y
        sx, sy = cx - s // 2, cy - s // 2
        img[sy:sy + s, sx:sx + s] = RED
        N = text_mask(f"{num:02d}", 46, F_BLACK, h, 1)
        if sq > 0.6:
            Ns = np.asarray(Image.fromarray((N * 255).astype(np.uint8)).resize(
                (max(1, int(N.shape[1] * sq)), max(1, int(h * sq))), Image.LANCZOS), np.float32) / 255
            nx, ny = cx - Ns.shape[1] // 2, cy - Ns.shape[0] // 2
            img[ny:ny + Ns.shape[0], nx:nx + Ns.shape[1]] = comp(img[ny:ny + Ns.shape[0], nx:nx + Ns.shape[1]],
                                                                 Ns[..., None] * clamp((sq - 0.6) / 0.4), WHITE)
    return img


def label(img, g):
    for n, (text, t_in, t_end) in enumerate(LTIMES):
        if t_in <= g < t_end:
            img = step_label(img, text, n + 1, g - t_in, t_end - t_in)
    return img


DIG = "0123456789"


@lru_cache(maxsize=32)
def digit(ch, size):
    return text_mask(ch, size, F_BLACK, int(size * 1.1), 0)


def counter(img, g):
    sh = E.BY[E.COUNTER[0]]
    t = g - sh["t0"] - E.TDUR[sh["tin"]] / FPS * 0.35
    dur = sh["d"] + 0.0 - E.TDUR[sh["tin"]] / FPS * 0.35
    if t <= 0 or t >= dur:
        return img
    cw, ch_ = 760, 330
    x0, y0 = W // 2 - cw // 2, int(H * 0.40) - ch_ // 2
    inn = eoc(prog(t, 0.0, 0.45))
    out = eic(prog(t, dur - 0.35, dur))
    vis = inn * (1 - out)
    if vis <= 0:
        return img
    # card wipes in from the left like a pane, out to the right
    xa = x0 + cw * out
    xb = x0 + cw * inn
    cols = np.arange(cw, dtype=np.float32) + x0 + 0.5
    al = np.clip(np.minimum(cols - xa, xb - cols), 0, 1)[None, :].repeat(ch_, 0)
    img = frost(img, x0, y0, cw, ch_, al, strength=0.82, r=14)
    val = int(round(E.COUNTER[1] * eio(prog(t, 0.2, 1.4)) / 10)) * 10
    s = f"{val:,}"
    size = 170
    cell = font(F_BLACK, size).getlength("0")
    comma = font(F_BLACK, size).getlength(",")
    full = f"{E.COUNTER[1]:,}"
    tw = sum(cell if c != "," else comma for c in full)
    x = W / 2 - tw / 2
    s = s.rjust(len(full))
    yb = y0 + 30
    for c in s:
        adv = cell if c in DIG or c == " " else comma
        if c != " ":
            D = digit(c, size)
            dx = int(round(x + adv / 2 - D.shape[1] / 2))
            reg = img[yb:yb + D.shape[0], dx:dx + D.shape[1]]
            m = D * al[: D.shape[0], dx - x0:dx - x0 + D.shape[1]]
            img[yb:yb + D.shape[0], dx:dx + D.shape[1]] = comp(reg, m[..., None], RED)
        x += adv
    L = text_mask("CIGARETTES / MIN", 40, F_XB, 60, 10)
    lx, ly = W // 2 - L.shape[1] // 2, y0 + ch_ - 100
    m = L * al[: L.shape[0], lx - x0:lx - x0 + L.shape[1]]
    img[ly:ly + 60, lx:lx + L.shape[1]] = comp(img[ly:ly + 60, lx:lx + L.shape[1]], m[..., None], RED * 0.8)
    img[y0 + ch_ - 6:y0 + ch_, x0:x0 + cw] = comp(img[y0 + ch_ - 6:y0 + ch_, x0:x0 + cw], al[:6, :, None], RED)
    return img


# --- end logo

def end_logo(img, g):
    if g < E.LOGO_IN:
        return img
    t = g - E.LOGO_IN
    cw, ch_ = 820, 520
    x0, y0 = W // 2 - cw // 2, int(H * 0.43) - ch_ // 2
    inn = eoc(prog(t, 0.0, 0.55))
    # the card rises into place and frosts in
    dy = int(round(60 * (1 - inn)))
    al = np.full((ch_, cw), inn, np.float32)
    img = frost(img, x0, y0 + dy, cw, ch_, al, strength=0.86, r=16)
    img[y0 + dy + ch_ - 8:y0 + dy + ch_, x0:x0 + cw] = comp(img[y0 + dy + ch_ - 8:y0 + dy + ch_, x0:x0 + cw],
                                                         np.full((8, cw, 1), inn, np.float32), RED)
    # words revealed by a soft sweep, left to right
    for k, (word, yy) in enumerate((("GENERAL", 40), ("TOBACCO", 190))):
        M = text_mask(word, 132, F_BLACK, 150, 4)
        sw = prog(g, E.LOGO_HIT - 0.2 + 0.18 * k, E.LOGO_HIT + 0.55 + 0.18 * k)
        if sw <= 0:
            continue
        cols = np.arange(M.shape[1], dtype=np.float32)
        edge = eio(sw) * (M.shape[1] + 120) - 60
        m = M * np.clip((edge - cols) / 60, 0, 1)[None, :]
        tx, ty = W // 2 - M.shape[1] // 2, y0 + dy + yy
        img[ty:ty + 150, tx:tx + M.shape[1]] = comp(img[ty:ty + 150, tx:tx + M.shape[1]], m[..., None], RED)
    ts = g - E.LOGO_SUB
    if ts > 0:
        K = text_mask("KARACHI", 46, F_XB, 70, 22)
        a = eoc(prog(ts, 0, 0.6))
        kx, ky = W // 2 - K.shape[1] // 2 + 11, y0 + dy + 370 + int(20 * (1 - a))
        img[ky:ky + 70, kx:kx + K.shape[1]] = comp(img[ky:ky + 70, kx:kx + K.shape[1]], K[..., None] * a, RED * 0.85)
        rw = int(160 * a)
        img[y0 + dy + 352:y0 + dy + 356, W // 2 - rw // 2:W // 2 + rw // 2] = RED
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
    if tin in ("open", "grid", "glass") and k < E.TDUR[tin] + 1:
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
