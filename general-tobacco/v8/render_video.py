"""Render picture for v8 "REEL TO REEL".  usage: python3 render_video.py WORK_DIR OUT.mp4 [--frames a,b]
WORK_DIR holds shots/<name>/ (de-stuttered, stabilised PNGs from prep.py) and cc.json (per-shot colour correction
from cc.py).

Colour: the footage keeps its own look (client) — only a neutral per-shot correction (white balance from neutral
greys, black/white points, exposure), constant over each shot so nothing flickers. No grade, vignette or grain.
Signature: everything turns like a reel. Section changes open as an iris out of a reel hub (red rim), sweep round
as a clock wipe with a red hand and hub, or zoom straight through the frame. Labels: a red reel badge with the step
number spins in and unspools a red film tape carrying the 1-2 word process name (bottom-left). End logo on the
same tape; ends on white.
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


# ------------------------------------------------------------ transitions

def ring_mask(cx, cy, r, w, soft=1.2):
    d = np.sqrt((XX - cx) ** 2 + (YY - cy) ** 2)
    return np.clip((w / 2 - np.abs(d - r)) / soft + 0.5, 0, 1)[..., None]


def transition(kind, A_fn, B_fn, k, foc):
    n = max(1, E.TDUR[kind])
    q = prog(k, 0, n)
    fx, fy = foc[0] * W, foc[1] * H
    if kind == "cut":
        return B_fn(1 + 0.035 * (1 - eoc(prog(k, 0, 5))), 0.0)
    if kind in ("iris", "open"):
        e = eio(q)
        rmax = max(math.hypot(fx - x, fy - y) for x in (0, W) for y in (0, H)) + 30
        r = rmax * e
        B = B_fn(1 + 0.12 * (1 - eoc(q)), -7 * (1 - eoc(q)))         # reel spin settles inside the iris
        A = np.empty_like(B)
        A[:] = PAPER
        if kind == "iris":
            A = A_fn(1 + 0.07 * e, 0.0)                                  # outgoing pushes in behind (parallax)
        d = np.sqrt((XX - fx) ** 2 + (YY - fy) ** 2)
        m = np.clip((r - d) / 1.4 + 0.5, 0, 1)[..., None]
        out = A * (1 - m) + B * m
        if 0 < q < 1:
            fade = 1 - eic(prog(q, 0.75, 1.0))
            out = comp(out, ring_mask(fx, fy, r + 2, 12) * fade, RED)
            out = comp(out, ring_mask(fx, fy, r + 22, 3) * 0.9 * fade, PAPER)
        return out
    if kind == "clock":
        e = eio(q)
        th = -math.pi / 2 + 2 * math.pi * e                                # sweep clockwise from 12 o'clock
        ang = np.arctan2(YY - fy, XX - fx)                                  # -pi..pi, 0 = 3 o'clock
        rel = (ang + math.pi / 2) % (2 * math.pi)                           # 0 at 12 o'clock, clockwise
        sweep = 2 * math.pi * e
        dist = np.sqrt((XX - fx) ** 2 + (YY - fy) ** 2) + 1e-3
        edge_px = (sweep - rel) * dist                                      # arc distance to the hand
        m = np.clip(edge_px / 1.5 + 0.5, 0, 1)[..., None]
        if e >= 0.999:
            m[:] = 1
        B = B_fn(1 + 0.05 * (1 - eoc(q)), 0.0)
        A = A_fn(1 + 0.03 * e, 0.0)
        out = A * (1 - m) + B * m
        if 0 < q < 1:
            fade = 1 - eic(prog(q, 0.82, 1.0))
            hx, hy = math.cos(th), math.sin(th)
            along = (XX - fx) * hx + (YY - fy) * hy                         # distance along the hand
            perp = np.abs(-(XX - fx) * hy + (YY - fy) * hx)
            hand = np.clip((6 - perp) / 1.2 + 0.5, 0, 1) * (along > 0)
            hair = np.clip((1.5 - np.abs(perp - 11)) / 1.0 + 0.5, 0, 1) * (along > 0) * (
                ((XX - fx) * -hy + (YY - fy) * hx) < 0)
            out = comp(out, hand[..., None] * fade, RED)
            out = comp(out, hair[..., None] * 0.85 * fade, PAPER)
            hub = np.clip((26 - dist) / 1.2 + 0.5, 0, 1)[..., None] * fade
            dot = np.clip((7 - dist) / 1.2 + 0.5, 0, 1)[..., None] * fade
            out = comp(out, ring_mask(fx, fy, 34, 3) * fade, PAPER)
            out = comp(comp(out, hub, RED), dot, PAPER)
        return out
    if kind == "zoom":
        if q < 0.5:
            s = 1 + 0.45 * eic(q / 0.5)
            base, fnc = s, A_fn
        else:
            s = 1 + 0.45 * (1 - eoc((q - 0.5) / 0.5))
            base, fnc = s, B_fn
        blur = (s - 1) * 0.10
        if blur < 0.004:
            return fnc(base, 0.0)
        acc = None
        for j in range(4):                                                  # radial streak = stacked zooms
            im = fnc(base * (1 + blur * j / 3), 0.0)
            acc = im if acc is None else acc + im
        return acc / 4
    return B_fn(1.0, 0.0)


# ------------------------------------------------------------ reel badge + film tape (kinetic type)

SS = 2   # supersampling for the vector layer


def tape_layer(text, num, cx, cy, t, t_out, g, size=62, R=56, tape_h=88, small=None):
    """Returns (rgba np array of a band, top y).  Badge spins in, tape unspools to the right with the word."""
    f = font(F_BLACK, size * SS)
    tw = f.getlength(text) / SS
    full = R + 26 + tw + 36
    qb = prog(t, 0.0, 0.32)
    sb = eob(qb) if qb < 1 else 1.0
    qt = eoc(prog(t, 0.14, 0.62))
    qo_t = eic(prog(g, t_out, t_out + 0.28)) if t_out is not None else 0.0
    qo_b = eic(prog(g, t_out + 0.2, t_out + 0.42)) if t_out is not None else 0.0
    L = full * qt * (1 - qo_t)
    sb = sb * (1 - qo_b)
    if sb <= 0.01 and L < 1:
        return None, 0
    band_top = int(cy - R * 1.35 - 20)
    bh = int(R * 2.7 + 40)
    S = SS
    lay = Image.new("RGBA", (W * S, bh * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    ly = (cy - band_top) * S
    # tape
    if L > 1:
        x0, x1 = cx * S, (cx + L) * S
        d.rounded_rectangle((x0, ly - tape_h / 2 * S, x1, ly + tape_h / 2 * S), radius=10 * S, fill=RED8 + (255,))
        # film perforations
        px = cx + R + 6
        while px + 8 < cx + L - 8:
            for yy in (ly - (tape_h / 2 - 9) * S, ly + (tape_h / 2 - 15) * S):
                d.rectangle((px * S, yy, (px + 6) * S, yy + 6 * S), fill=(255, 255, 255, 120))
            px += 22
        # word, clipped by the tape, letters rising
        T = Image.new("L", lay.size, 0)
        td = ImageDraw.Draw(T)
        rise = (1 - eoc(prog(t, 0.22, 0.62))) * size * 0.6
        td.text(((cx + R + 26) * S, ly + (size * 0.36 + rise) * S), text, font=f, fill=255, anchor="ls")
        clip = Image.new("L", lay.size, 0)
        ImageDraw.Draw(clip).rectangle((x0, ly - (tape_h / 2 - 4) * S, x1 - 14 * S, ly + (tape_h / 2 - 4) * S),
                                       fill=255)
        T = Image.fromarray((np.asarray(T, np.uint16) * np.asarray(clip, np.uint16) // 255).astype(np.uint8))
        lay.paste((255, 255, 255, 255), (0, 0), T)
    # badge (drawn over the tape start)
    if sb > 0.01:
        r = R * sb
        bx, by = cx * S, ly
        d.ellipse((bx - r * S, by - r * S, bx + r * S, by + r * S), fill=RED8 + (255,))
        # spinning white reel rim with three gaps
        spin = -200 * (1 - eoc(qb)) + 0.9 * L                                   # turns while the tape unspools
        rr = r * 0.80
        for k in range(3):
            a0 = spin + k * 120 + 14
            d.arc((bx - rr * S, by - rr * S, bx + rr * S, by + rr * S), a0, a0 + 92, fill=(255, 255, 255, 255),
                  width=max(1, int(3.5 * S * sb)))
        # outer red ring pulse
        pr = r * (1.0 + 0.30 * eoc(prog(t, 0.05, 0.5)))
        pa = int(255 * (1 - prog(t, 0.25, 0.55)) * sb)
        if pa > 0:
            d.ellipse((bx - pr * S, by - pr * S, bx + pr * S, by + pr * S), outline=RED8 + (pa,), width=3 * S)
        if num:
            fn = font(F_BLACK, int(size * 0.62 * sb * S) + 1)
            d.text((bx, by), num, font=fn, fill=(255, 255, 255, 255), anchor="mm")
    lay = lay.resize((W, bh), Image.LANCZOS)
    return np.asarray(lay, np.float32) / 255.0, band_top


def put(img, rgba, top):
    if rgba is None:
        return img
    h = rgba.shape[0]
    y0, y1 = max(0, top), min(H, top + h)
    a = rgba[y0 - top:y1 - top, :, 3:4]
    # soft contact shadow for legibility on bright machines
    sh = to_np(Image.fromarray((a[..., 0] * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(12)))[..., None]
    reg = img[y0:y1]
    reg = reg * (1 - sh * 0.28)
    img[y0:y1] = reg * (1 - a) + rgba[y0 - top:y1 - top, :, :3] * a
    return img


def label(img, g):
    for n, (text, i0, i1) in enumerate(E.GROUPS):
        first, last = E.SHOTS[i0], E.SHOTS[i1]
        lead = {"iris": 0.22, "clock": 0.22, "zoom": 0.18, "open": 0.45}.get(first["tin"], 0.12)
        t_in = first["t0"] + lead
        t_out = last["t0"] + last["d"] - 0.12            # rewinds through the next transition
        if not (t_in <= g < t_out + 0.5):
            continue
        rgba, top = tape_layer(text, f"{n + 1:02d}", 64 + 56, int(H * 0.865), g - t_in, t_out, g)
        img = put(img, rgba, top)
    return img


def end_logo(img, g):
    if g < E.LOGO_IN:
        return img
    t = g - E.LOGO_IN
    size, R = 74, 62
    f = font(F_BLACK, size)
    full = R + 26 + f.getlength("GENERAL TOBACCO") + 36
    cx = (W - (full + R)) / 2 + R
    rgba, top = tape_layer("GENERAL TOBACCO", None, cx, int(H * 0.13), t, None, g, size=size, R=R, tape_h=104)
    img = put(img, rgba, top)
    # KARACHI: white tape with red word, unspools under the main tape on the logo hit
    t2 = g - E.LOGO_HIT
    if t2 > 0:
        f2 = font(F_XB, 54)
        tw = f2.getlength("KARACHI")
        q = eoc(prog(t2, 0.0, 0.45))
        x0 = cx + R + 10
        bw = (tw + 48) * q
        lay = Image.new("RGBA", (W * SS, 120 * SS), (0, 0, 0, 0))
        d = ImageDraw.Draw(lay)
        y_top = int(H * 0.13) + 52 + 14
        d.rounded_rectangle((x0 * SS, 6 * SS, (x0 + bw) * SS, 86 * SS), radius=8 * SS, fill=(253, 252, 250, 255))
        T = Image.new("L", lay.size, 0)
        rise = (1 - eoc(prog(t2, 0.1, 0.5))) * 30
        ImageDraw.Draw(T).text(((x0 + 24) * SS, (46 + 20 + rise) * SS), "KARACHI", font=font(F_XB, 54 * SS), fill=255,
                               anchor="ls")
        clip = Image.new("L", lay.size, 0)
        ImageDraw.Draw(clip).rectangle((x0 * SS, 10 * SS, (x0 + bw - 6) * SS, 82 * SS), fill=255)
        T = Image.fromarray((np.asarray(T, np.uint16) * np.asarray(clip, np.uint16) // 255).astype(np.uint8))
        lay.paste(RED8 + (255,), (0, 0), T)
        lay = lay.resize((W, 120), Image.LANCZOS)
        img = put(img, np.asarray(lay, np.float32) / 255.0, y_top)
    return img


# ------------------------------------------------------------ frame

def render_frame(fi):
    t = (fi + 0.5) / FPS
    idx = max(i for i, s in enumerate(E.SHOTS) if s["t0"] <= t)
    sh = E.SHOTS[idx]
    tl = t - sh["t0"]
    k = tl * FPS
    tin = sh["tin"]
    if tin and (k < E.TDUR[tin] + 1 or tin == "cut" and k < 6):
        prev = E.SHOTS[idx - 1] if idx > 0 else None
        A_fn = (lambda z, r: footage(prev, prev["d"] + tl, z, r)) if prev else None
        B_fn = lambda z, r: footage(sh, tl, z, r)
        img = transition(tin, A_fn, B_fn, k, sh["foc"])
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
