"""Render picture for v10 "SPLIT-FLAP".  usage: python3 render_video.py WORK_DIR OUT.mp4 [--frames a,b]
WORK_DIR holds shots/<name>/ (de-stuttered, stabilised PNGs from prep.py) and cc.json (per-shot colour correction).

Colour: the footage keeps its own look (client) — only a neutral per-shot correction, constant per shot.
Concept: a factory departures board. Process names arrive on red split-flap tiles (each tile flips once, left to
right — no character cycling) bottom-left; the logo lands the same way. Transitions are real 3D: the frame turns
as a cube face in perspective (section changes), a speed-ramped whip with true motion blur (within a flow), and beat
cut-ins on details inside long shots. Ends on white.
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
    cw, ch = W / z, H / z
    bx = min(max(cx * W - cw / 2, 0), W - cw) if z >= 1 else cx * W - cw / 2
    by = min(max(cy * H - ch / 2, 0), H - ch) if z >= 1 else cy * H - ch / 2
    src = load(os.path.join(WORK, "shots", sh["name"], f"{i:05d}.png"))
    if rot:
        src = src.rotate(rot, Image.BICUBIC, center=(cx * W, cy * H), fillcolor=(250, 250, 248))
    out = src.resize((W, H), Image.LANCZOS, box=(bx, by, bx + cw, by + ch))
    out = out.filter(ImageFilter.UnsharpMask(radius=1.2, percent=35, threshold=3))
    return correct(to_np(out), sh["name"])




# ------------------------------------------------------------ transitions (3D cube, whip, punch)

def coeffs(dst, src):
    """PIL PERSPECTIVE coefficients mapping output quad dst -> input quad src"""
    A, b = [], []
    for (x, y), (u, v) in zip(dst, src):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
    return np.linalg.solve(np.array(A, float), np.array(b, float)).tolist()


def cube(A, B, q):
    th = math.pi / 2 * eio(q)
    D = 2.4 * W
    zoom = 1 - 0.07 * math.sin(math.pi * q)
    hw, hh = W / 2, H / 2

    def proj(x, y, z):
        xr = x * math.cos(th) + z * math.sin(th)
        zr = -x * math.sin(th) + z * math.cos(th) + hw
        s = D / (D + zr) * zoom
        return (xr * s + hw, y * s + hh)

    out = Image.new("RGB", (W, H), tuple(int(c * 255) for c in E.PAPER))
    faces = [(A, [(-hw, -hw), (hw, -hw)], math.cos(th)), (B, [(hw, -hw), (hw, hw)], math.sin(th))]
    for img, ((x0, z0), (x1, z1)), facing in faces:
        if facing < 0.02:
            continue
        quad = [proj(x0, -hh, z0), proj(x1, -hh, z1), proj(x1, hh, z1), proj(x0, hh, z0)]
        if quad[1][0] - quad[0][0] < 2:
            continue
        shade = 0.88 + 0.12 * facing                                     # gentle side light only
        src = to_pil(img * shade)
        c = coeffs(quad, [(0, 0), (W, 0), (W, H), (0, H)])
        face = src.transform((W, H), Image.PERSPECTIVE, c, Image.BICUBIC)
        m = Image.new("L", (W * 2, H * 2), 0)
        ImageDraw.Draw(m).polygon([(x * 2, y * 2) for x, y in quad], fill=255)
        out.paste(face, (0, 0), m.resize((W, H), Image.LANCZOS))
    o = to_np(out)
    # thin red edge where the two faces meet
    ex = proj(hw, 0, -hw)[0]
    if 0.03 < q < 0.97:
        edge = np.clip((2.5 - np.abs(XX - ex)) / 1.0, 0, 1)[..., None] * math.sin(math.pi * q)
        o = comp(o, edge, RED)
    return o


def hblur(img, r):
    r = int(r)
    if r < 1:
        return img
    c = np.cumsum(np.pad(img, ((0, 0), (r + 1, r), (0, 0)), mode="edge"), axis=1)
    return (c[:, 2 * r + 1:] - c[:, :-2 * r - 1]) / (2 * r + 1)


def transition(kind, A_fn, B_fn, k):
    n = max(1, E.TDUR[kind])
    q = prog(k, 0, n)
    if kind == "punch":
        return B_fn(1 + 0.04 * (1 - eoc(prog(k, 0, 5))), 0.0)
    if kind in ("cube", "open"):
        if q >= 1:
            return B_fn(1.0, 0.0)
        A = A_fn(1.0, 0.0) if kind == "cube" else np.broadcast_to(PAPER, (H, W, 3)).astype(np.float32)
        return cube(A, B_fn(1.0, 0.0), q)
    if kind == "whip":
        e = eio(q)
        v = math.pi / 2 * math.sin(math.pi * q) / n * W                   # px per frame
        off = int(round(e * W))
        A, B = A_fn(1.0 + 0.04 * e, 0.0), B_fn(1.04 - 0.04 * e, 0.0)
        out = np.empty_like(B)
        if off < W:
            out[:, : W - off] = A[:, off:]
        out[:, W - off:] = B[:, : off]
        return hblur(out, v * 0.45)
    return B_fn(1.0, 0.0)


# ------------------------------------------------------------ split-flap tiles

SS = 2


@lru_cache(maxsize=256)
def tile_img(ch, tw, th, size, bg, fg, blank):
    im = Image.new("RGBA", (tw * SS, th * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, tw * SS - 1, th * SS - 1), radius=7 * SS, fill=bg + (255,))
    if not blank:
        d.text((tw * SS / 2, th * SS / 2 + size * SS * 0.02), ch, font=font(F_BLACK, size * SS), fill=fg + (255,),
               anchor="mm")
    dark = tuple(int(c * 0.72) for c in bg)
    d.rectangle((0, th * SS / 2 - SS, tw * SS, th * SS / 2 + SS), fill=dark + (255,))    # the split
    return im


def flap_tile(ch, p, tw, th, size, bg, fg):
    """p: 0 = blank tile, 1 = letter showing; the top flap falls over the hinge"""
    N = tile_img(ch, tw, th, size, bg, fg, False)
    O = tile_img(ch, tw, th, size, bg, fg, True)
    if p <= 0:
        return O
    if p >= 1:
        return N
    Wt, Ht = N.size
    half = Ht // 2
    out = Image.new("RGBA", (Wt, Ht), (0, 0, 0, 0))
    out.paste(N.crop((0, 0, Wt, half)), (0, 0))
    out.paste(O.crop((0, half, Wt, Ht)), (0, half))
    c = math.cos(math.pi * p)
    if c > 0:                                    # old top flap folding down onto the hinge
        h = max(1, int(half * c))
        f = O.crop((0, 0, Wt, half)).resize((Wt, h), Image.BICUBIC)
        out.paste(f, (0, half - h), f)
    else:                                        # new bottom half swinging down from the hinge
        h = max(1, int(half * -c))
        f = N.crop((0, half, Wt, Ht)).resize((Wt, h), Image.BICUBIC)
        out.paste(f, (0, half), f)
    return out


def put(img, rgba, x0, y0, shadow=0.26):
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


def flap_row(img, text, x, yc, t, t_out, g, tw=58, th=86, size=56, gap=6, bg=RED8, fg=(255, 255, 255),
             align="l", step=0.035):
    chars = list(text)
    n = len(chars)
    sw = tw // 2
    total = sum(sw if c == " " else tw for c in chars) + gap * (n - 1)
    if align == "c":
        x = (W - total) / 2
    row = Image.new("RGBA", (int(total + 2) * SS, th * SS), (0, 0, 0, 0))
    cx = 0
    any_ = False
    for i, ch in enumerate(chars):
        if ch == " ":
            cx += sw + gap
            continue
        ti = t - step * i
        grow = eoc(prog(ti, 0.0, 0.10))                                  # tile opens from the split line
        p = eio(prog(ti, 0.08, 0.26))
        if t_out is not None:
            to = g - t_out - step * 0.6 * i
            p *= 1 - eio(prog(to, 0.0, 0.16))
            grow *= 1 - eic(prog(to, 0.14, 0.26))
        if grow > 0.01:
            any_ = True
            tile = flap_tile(ch, p, tw, th, size, bg, fg)
            hgt = max(2, int(th * SS * grow))
            tile = tile.resize((tw * SS, hgt), Image.BICUBIC)
            row.paste(tile, (int(cx * SS), (th * SS - hgt) // 2), tile)
        cx += tw + gap
    if not any_:
        return img
    row = row.resize((int(total + 2), th), Image.LANCZOS)
    return put(img, np.asarray(row, np.float32) / 255.0, int(round(x)), int(round(yc - th / 2)))


def label(img, g):
    for text, i0, i1 in E.GROUPS:
        first, last = E.SHOTS[i0], E.SHOTS[i1]
        lead = {"cube": 0.45, "open": 0.55, "whip": 0.28}.get(first["tin"], 0.10)
        t_in = first["t0"] + lead
        t_out = last["t0"] + last["d"] - 0.30 - 0.021 * len(text)
        if not (t_in <= g < t_out + 0.6):
            continue
        img = flap_row(img, text, 60, H * 0.835, g - t_in, t_out, g)
    return img


def end_logo(img, g):
    if g < E.LOGO_IN:
        return img
    t = g - E.LOGO_IN
    img = flap_row(img, "GENERAL", 0, H * 0.155, t, None, g, tw=104, th=150, size=100, gap=10, align="c", step=0.05)
    img = flap_row(img, "TOBACCO", 0, H * 0.155 + 162, t - 0.18, None, g, tw=104, th=150, size=100, gap=10,
                   align="c", step=0.05)
    t2 = g - E.LOGO_HIT
    if t2 > 0:
        img = flap_row(img, "KARACHI", 0, H * 0.155 + 162 + 128, t2, None, g, tw=58, th=80, size=50, gap=6,
                       align="c", bg=(253, 252, 250), fg=RED8, step=0.04)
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
        img = transition(tin, A_fn, B_fn, k)
    else:
        img = footage(sh, tl)
    img = np.ascontiguousarray(img, np.float32)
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
