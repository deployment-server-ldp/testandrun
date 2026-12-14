"""Render picture for v9 "LINE & TAG".  usage: python3 render_video.py WORK_DIR OUT.mp4 [--frames a,b]
WORK_DIR holds shots/<name>/ (stabilised 720x1280 PNGs from prep.py) and cc.json (per-shot colour correction).

Colour: the footage keeps its own look (client) — only a neutral per-shot correction, constant per shot.
Concept: the packing line as a transit line. A red track runs along the bottom with one station per process; a
carriage dot rides to the next station at every process change, and the process name hangs from the station on a
red tag that drops in and swings to rest (damped pendulum, 3D tilt). Transitions: a card grows out of the station dot
(rounded tag -> full frame) while the old shot recedes, a conveyor slide (old shot slower = parallax), a diagonal
red line wipe, and beat cut-ins (reframes on details inside the long moves). End: GENERAL TOBACCO tag with a KARACHI
tag chained below it; fade to white.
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
SW, SH = 720, 1280
RED8 = tuple(int(c * 255 + 0.5) for c in E.RED)
F_BLACK = "/usr/share/fonts/opentype/inter/InterDisplay-Black.otf"
F_XB = "/usr/share/fonts/opentype/inter/InterDisplay-ExtraBold.otf"
WORK = None
CC = {}
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)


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


def eob(t, s=1.7):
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


# ------------------------------------------------------------ footage + corrective colour

@lru_cache(maxsize=40)
def load(path):
    return Image.open(path).convert("RGB")


@lru_cache(maxsize=64)
def count(name):
    return len(os.listdir(os.path.join(WORK, "shots", name)))


def correct(img, name):
    c = CC.get(name)
    if not c:
        return img
    x = img * np.array(c["gain"], np.float32)                      # neutral white balance
    x = (x - c["black"]) / (c["white"] - c["black"])               # black / white point
    x = np.clip(x, 0, 1) ** c["gamma"]                             # exposure (midtone) balance
    return x


def footage(sh, tl, zoom_extra=1.0, rot=0.0):
    i = sh["a"] + int(round(tl * FPS))
    i = max(1, min(count(sh["name"]), i))
    u = clamp(tl / sh["d"], -0.3, 1.3)
    e = eio(clamp(u)) * 0.5 + clamp(u) * 0.5
    (x0, y0, z0), (x1, y1, z1) = sh["cam"]
    cx, cy, z = lerp(x0, x1, e), lerp(y0, y1, e), max(1.0, lerp(z0, z1, e)) * zoom_extra
    cw, ch = SW / z, SH / z
    bx = min(max(cx * SW - cw / 2, 0), SW - cw) if z >= 1 else cx * SW - cw / 2
    by = min(max(cy * SH - ch / 2, 0), SH - ch) if z >= 1 else cy * SH - ch / 2
    src = load(os.path.join(WORK, "shots", sh["name"], f"{i:05d}.png"))
    if rot:
        src = src.rotate(rot, Image.BICUBIC, center=(cx * SW, cy * SH), fillcolor=(250, 250, 248))
    out = src.resize((W, H), Image.LANCZOS, box=(bx, by, bx + cw, by + ch))
    out = out.filter(ImageFilter.UnsharpMask(radius=1.6, percent=45, threshold=3))
    return correct(to_np(out), sh["name"])




# ------------------------------------------------------------ transitions

def rrect_mask(x0, y0, x1, y1, r, soft=1.2):
    """anti-aliased rounded-rectangle mask over the full frame"""
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hw, hh = max((x1 - x0) / 2 - r, 0), max((y1 - y0) / 2 - r, 0)
    qx, qy = np.abs(XX - cx) - hw, np.abs(YY - cy) - hh
    dx, dy = np.maximum(qx, 0), np.maximum(qy, 0)
    d = np.sqrt(dx * dx + dy * dy) + np.minimum(np.maximum(qx, qy), 0) - r     # signed distance
    return np.clip(-d / soft + 0.5, 0, 1)[..., None], d


def transition(kind, A_fn, B_fn, k, foc):
    n = max(1, E.TDUR[kind])
    q = prog(k, 0, n)
    fx, fy = foc[0] * W, foc[1] * H
    if kind == "punch":
        return B_fn(1 + 0.04 * (1 - eoc(prog(k, 0, 5))), 0.0)
    if kind in ("dot", "open"):
        e = eio(q)
        s = lerp(0.045, 1.0, e)
        cx, cy = lerp(fx, W / 2, e), lerp(fy, H / 2, e)
        x0, x1, y0, y1 = cx - W * s / 2, cx + W * s / 2, cy - H * s / 2, cy + H * s / 2
        if kind == "open":
            A = np.empty((H, W, 3), np.float32)
            A[:] = PAPER
        else:
            A = A_fn(1 + 0.06 * e, 0.0)                                   # old shot keeps moving in behind
        if s >= 0.999:
            return B_fn(1.0, 0.0)
        Bf = B_fn(1.0 + 0.1 * (1 - e), 0.0)
        card = to_pil(Bf).resize((max(2, int(W * s)), max(2, int(H * s))), Image.BILINEAR)
        canvas = np.empty_like(A)
        canvas[:] = PAPER
        ix, iy = int(round(x0)), int(round(y0))
        cn = to_np(card)
        sx0, sy0 = max(0, -ix), max(0, -iy)
        dx0, dy0 = max(0, ix), max(0, iy)
        wv = min(cn.shape[1] - sx0, W - dx0)
        hv = min(cn.shape[0] - sy0, H - dy0)
        if wv > 0 and hv > 0:
            canvas[dy0:dy0 + hv, dx0:dx0 + wv] = cn[sy0:sy0 + hv, sx0:sx0 + wv]
        r = 40 * (1 - e) + 2
        m, dist = rrect_mask(x0, y0, x1, y1, r)
        sh = np.clip(1 - np.maximum(dist, 0) / 40, 0, 1)[..., None] * (dist > 0)[..., None] * 0.30 * (1 - e)
        out = A * (1 - sh) * (1 - m) + canvas * m
        border = np.clip((5 - np.abs(dist + 3)) / 1.2, 0, 1)[..., None] * (1 - eic(prog(q, 0.7, 1.0)))
        return comp(out, border, RED)
    if kind == "conveyor":
        e = eio(q)
        offB = int(round((1 - e) * W))
        offA = int(round(e * W * 0.5))
        out = np.empty((H, W, 3), np.float32)
        out[:] = PAPER
        A = A_fn(1.0 + 0.03 * e, 0.0)
        B = B_fn(1.0, 0.0)
        if offA < W:
            out[:, : W - offA] = A[:, offA:]
        if offB < W:
            out[:, offB:] = B[:, : W - offB]
            sh = np.exp(-np.clip(offB - XX, 0, None) / 30.0)[..., None] * (XX < offB)[..., None] * 0.25
            out = out * (1 - sh)
            seam = np.clip((5 - np.abs(XX - offB - 2)) / 1.0, 0, 1)[..., None]
            out = comp(out, seam, RED)
        return out
    if kind == "line":
        e = eio(q)
        tan = math.tan(math.radians(18))
        c = lerp(-W * 0.45, W * 1.45, e)
        xb = c + tan * (YY - H / 2)                                           # boundary x for every row
        m = np.clip((xb - XX) / 1.3 + 0.5, 0, 1)[..., None]
        out = A_fn(1.0 + 0.03 * e, 0.0) * (1 - m) + B_fn(1.05 - 0.05 * e, 0.0) * m
        dpx = (XX - xb) * math.cos(math.radians(18))
        band = np.clip((8 - np.abs(dpx + 2)) / 1.2, 0, 1)[..., None]
        hair = np.clip((1.6 - np.abs(dpx + 20)) / 1.0, 0, 1)[..., None] * 0.9
        out = comp(comp(out, band, RED), hair, PAPER)
        return out
    return B_fn(1.0, 0.0)


# ------------------------------------------------------------ track, stations and hanging tags

SS = 2
TRACK_Y = int(H * 0.80)
TX0, TX1 = 84, W - 84
NST = len(E.GROUPS)
ST_X = [TX0 + k * (TX1 - TX0) / (NST - 1) for k in range(NST)]


def put(img, rgba, x0, y0, shadow=0.26):
    """composite an RGBA float array at (x0, y0) with a soft shadow"""
    h, w = rgba.shape[:2]
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if X1 <= X0 or Y1 <= Y0:
        return img
    sub = rgba[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
    a = sub[..., 3:4]
    if shadow:
        sa = to_np(Image.fromarray((a[..., 0] * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(10)))[..., None]
        img[Y0:Y1, X0:X1] *= 1 - sa * shadow
    img[Y0:Y1, X0:X1] = img[Y0:Y1, X0:X1] * (1 - a) + sub[..., :3] * a
    return img


def hang_tag(img, px, py, text, ang, size=64, string=24, anchor=0.5, bg=RED8, fg=(255, 255, 255), fnt=None,
             scale=1.0, squash=1.0):
    """Draw a tag hanging from pivot (px, py) on a string, rotated by ang degrees (positive = clockwise swing).
    Returns img and the world position of the tag's bottom centre (for chaining)."""
    f = font(fnt or F_BLACK, int(size * SS * scale) + 1)
    tw = f.getlength(text) / SS
    pad = 26 * scale
    tagw, tagh = tw + 2 * pad, size * 1.42 * scale
    st = string * scale
    R = int(math.hypot(tagw, st + tagh) + 12)
    C = Image.new("RGBA", (2 * R * SS, 2 * R * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(C)
    ox, oy = R * SS, R * SS                                            # pivot at canvas centre
    lx = -anchor * tagw                                               # tag left, relative to pivot
    d.line((ox, oy, ox, oy + st * SS), fill=bg + (255,), width=int(3 * SS * scale) + 1)
    d.ellipse((ox - 6 * SS * scale, oy - 6 * SS * scale, ox + 6 * SS * scale, oy + 6 * SS * scale), fill=(255, 255, 255, 255),
              outline=bg + (255,), width=int(3 * SS * scale) + 1)
    top = oy + st * SS
    d.rounded_rectangle((ox + lx * SS, top, ox + (lx + tagw) * SS, top + tagh * SS), radius=int(12 * SS * scale),
                        fill=bg + (255,))
    hole = (ox, top + 12 * SS * scale)
    d.ellipse((hole[0] - 5 * SS * scale, hole[1] - 5 * SS * scale, hole[0] + 5 * SS * scale, hole[1] + 5 * SS * scale),
              fill=(255, 255, 255, 230))
    d.text((ox + (lx + pad) * SS, top + (tagh / 2 + size * scale * 0.40) * SS), text, font=f, fill=fg + (255,),
           anchor="ls")
    if squash != 1.0:                                                  # 3D turn of the tag about the string axis
        nw = max(2, int(C.width * squash))
        C = C.resize((nw, C.height), Image.BICUBIC)
        Cc = Image.new("RGBA", (2 * R * SS, 2 * R * SS), (0, 0, 0, 0))
        Cc.paste(C, ((2 * R * SS - nw) // 2, 0))
        C = Cc
    C = C.rotate(-ang, Image.BICUBIC, center=(ox, oy))
    C = C.resize((2 * R, 2 * R), Image.LANCZOS)
    img = put(img, np.asarray(C, np.float32) / 255.0, int(round(px - R)), int(round(py - R)))
    th = math.radians(ang)
    by = st + tagh
    bx = (lx + tagw / 2) * squash
    wx = px + bx * math.cos(th) - by * math.sin(th)
    wy = py + bx * math.sin(th) + by * math.cos(th)
    return img, (wx, wy)


def swing(t, a0=-46.0, f=1.15, damp=3.0):
    return a0 * math.exp(-damp * t) * math.cos(2 * math.pi * f * t)


def group_times(n):
    text, i0, i1 = E.GROUPS[n]
    first, last = E.SHOTS[i0], E.SHOTS[i1]
    lead = {"dot": 0.42, "open": 0.55, "conveyor": 0.38, "line": 0.32}.get(first["tin"], 0.10)
    t_in = first["t0"] + lead
    t_out = last["t0"] + last["d"] - 0.10
    if n == NST - 1:
        t_out = E.LOGO_IN - 0.25
    return t_in, t_out


def track(img, g):
    """red track with stations; the carriage rides to the current station."""
    t_draw = prog(g, 0.35, 1.2)
    fade = 1 - prog(g, E.LOGO_IN - 0.2, E.LOGO_IN + 0.3)
    if t_draw <= 0 or fade <= 0:
        return img
    cur, pos = 0, ST_X[0]
    for n in range(NST):
        t_in, _ = group_times(n)
        if g >= t_in - 0.55:
            cur = n
    if cur > 0:
        t_in, _ = group_times(cur)
        e = eio(prog(g, t_in - 0.55, t_in - 0.05))
        pos = lerp(ST_X[cur - 1], ST_X[cur], e)
    band_y, bh = TRACK_Y - 30, 60
    L = Image.new("RGBA", (W * SS, bh * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(L)
    cy = 30 * SS
    xe = lerp(TX0, TX1, eoc(t_draw))
    d.line((TX0 * SS, cy, xe * SS, cy), fill=(255, 255, 255, 235), width=10 * SS)        # white casing for legibility
    d.line((TX0 * SS, cy, xe * SS, cy), fill=RED8 + (255,), width=5 * SS)
    for k, sx in enumerate(ST_X):
        if sx > xe + 1:
            continue
        r = 10
        passed = sx <= pos + 1
        d.ellipse(((sx - r) * SS, cy - r * SS, (sx + r) * SS, cy + r * SS),
                  fill=(RED8 if passed else (255, 255, 255)) + (255,), outline=RED8 + (255,), width=4 * SS)
    if t_draw >= 1:
        rc = 17
        d.ellipse(((pos - rc) * SS, cy - rc * SS, (pos + rc) * SS, cy + rc * SS), fill=RED8 + (255,),
                  outline=(255, 255, 255, 255), width=4 * SS)
        # pulse ring at the station on arrival
        t_in, _ = group_times(cur)
        pr = prog(g, t_in - 0.05, t_in + 0.6)
        if 0 < pr < 1:
            rr = rc + 26 * eoc(pr)
            d.ellipse(((pos - rr) * SS, cy - rr * SS, (pos + rr) * SS, cy + rr * SS),
                      outline=RED8 + (int(255 * (1 - pr)),), width=3 * SS)
    L = L.resize((W, bh), Image.LANCZOS)
    arr = np.asarray(L, np.float32) / 255.0
    arr[..., 3] *= fade
    return put(img, arr, 0, band_y, 0.22)


def label(img, g):
    for n, (text, i0, i1) in enumerate(E.GROUPS):
        t_in, t_out = group_times(n)
        if not (t_in <= g < t_out + 0.4):
            continue
        t = g - t_in
        qi = eoc(prog(t, 0.0, 0.25))
        qo = eic(prog(g, t_out, t_out + 0.32))
        sc = qi * (1 - qo)
        if sc < 0.02:
            continue
        ang = swing(t) - 70 * qo
        sq = 1 - 0.35 * math.exp(-3 * t) * abs(math.sin(2 * math.pi * 0.8 * t))
        sx = ST_X[n]
        anchor = 0.16 if sx < W * 0.45 else (0.84 if sx > W * 0.55 else 0.5)
        img, _ = hang_tag(img, sx, TRACK_Y, text, ang, scale=sc, anchor=anchor, squash=sq)
    return img


def end_logo(img, g):
    if g < E.LOGO_IN:
        return img
    t = g - E.LOGO_IN
    ry = int(H * 0.115)
    # rail
    q = eoc(prog(t, 0.0, 0.5))
    x0, x1 = W * 0.5 - W * 0.36 * q, W * 0.5 + W * 0.36 * q
    L = Image.new("RGBA", (W * SS, 40 * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(L)
    d.line((x0 * SS, 20 * SS, x1 * SS, 20 * SS), fill=(255, 255, 255, 235), width=11 * SS)
    d.line((x0 * SS, 20 * SS, x1 * SS, 20 * SS), fill=RED8 + (255,), width=6 * SS)
    img = put(np.ascontiguousarray(img), np.asarray(L.resize((W, 40), Image.LANCZOS), np.float32) / 255.0, 0, ry - 20, 0.2)
    t1 = t - 0.25
    if t1 <= 0:
        return img
    sc = eoc(prog(t1, 0.0, 0.25))
    a1 = swing(t1, -40, 0.95, 2.6)
    img, (bx, by) = hang_tag(img, W / 2, ry, "GENERAL TOBACCO", a1, size=76, string=30, scale=sc, anchor=0.5)
    t2 = g - E.LOGO_HIT
    if t2 > 0:
        sc2 = eoc(prog(t2, 0.0, 0.25))
        a2 = a1 + swing(t2, 34, 1.3, 3.2)
        img, _ = hang_tag(img, bx, by, "KARACHI", a2, size=50, string=18, scale=sc2, anchor=0.5,
                          bg=(253, 252, 250), fg=RED8, fnt=F_XB)
    return img


# ------------------------------------------------------------ frame

def render_frame(fi):
    t = (fi + 0.5) / FPS
    idx = max(i for i, s in enumerate(E.SHOTS) if s["t0"] <= t)
    sh = E.SHOTS[idx]
    tl = t - sh["t0"]
    k = tl * FPS
    tin = sh["tin"]
    if tin and (k < E.TDUR[tin] + 1 or tin == "punch" and k < 6):
        prev = E.SHOTS[idx - 1] if idx > 0 else None
        A_fn = (lambda z, r: footage(prev, prev["d"] + tl, z, r)) if prev else None
        B_fn = lambda z, r: footage(sh, tl, z, r)
        img = transition(tin, A_fn, B_fn, k, sh["foc"])
    else:
        img = footage(sh, tl)
    img = np.ascontiguousarray(img, np.float32)
    img = track(img, t)
    img = label(img, t)
    img = end_logo(img, t)
    img = comp(img, np.full((H, W, 1), eio(prog(t, E.TOTAL - 0.7, E.TOTAL - 0.03)), np.float32), PAPER)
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
