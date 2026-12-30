"""Render picture for v18 "PRINT & PANEL".  usage: python3 render_video.py WORK_DIR OUT.mp4 [--frames a,b]
WORK_DIR holds shots/<name>/ (720x1280 PNGs), slow/<name>/ (motion-interpolated slow motion) and cc.json.

Colour: the footage keeps its own look (client) — only a neutral per-shot correction, constant per shot.
Concept: a packer's desk — prints, panels and labels, like the cartons being boxed. Section changes either
  - COLLAGE: the shot shrinks into a white-bordered print and tilts away; the next shot drops in on top as a second
    print from the upper right, straightens and grows until its border leaves the frame (soft paper background);
  - SPLIT: three vertical panels of the next shot slide in one after another, alternately from the top and the
    bottom, the picture moving slower than its panel (parallax), a thin red edge on each panel.
No black or white gaps, so the colour theme never changes. Cuts inside a section are hard cuts on beats.
Type: bottom-left, a white sticker label with a red hairline border and red letters slaps on (drops from a little
above the frame, tilted, settles with a small bounce at -2.5 degrees) and peels off to leave. Logo: the same sticker,
large and centred: GENERAL TOBACCO, KARACHI below; ends on white.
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
        r = 7.0 * eio(prog(tl, 0.0, 1.6))
        if r > 0.3:
            src = src.filter(ImageFilter.GaussianBlur(r))
    out = src.resize((W, H), Image.LANCZOS, box=(bx, by, bx + cw, by + ch))
    out = out.filter(ImageFilter.UnsharpMask(radius=1.6, percent=40, threshold=3))
    return correct(to_np(out), sh["src"])


# ------------------------------------------------------------ transitions

def soft_bg(B, r=6):
    p = to_pil(B).resize((W // 8, H // 8), Image.BILINEAR).filter(ImageFilter.GaussianBlur(r))
    return p.resize((W, H), Image.BILINEAR)


def paste_card(o, img_p, cx, cy, sc, ang, border, shadow=0.22, radius=6):
    """paste picture img_p (PIL, WxH) as a print: scaled by sc, white border, rotated by ang, centred at cx, cy"""
    w, h = max(2, int(W * sc)), max(2, int(H * sc))
    bw = int(border)
    card = Image.new("RGB", (w + 2 * bw, h + 2 * bw), tuple(int(c * 255) for c in PAPER))
    card.paste(img_p.resize((w, h), Image.BILINEAR if sc < 0.98 else Image.LANCZOS), (bw, bw))
    m = Image.new("L", card.size, 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, card.size[0] - 1, card.size[1] - 1], radius=radius, fill=255)
    card = card.rotate(ang, Image.BICUBIC, expand=True)
    m = m.rotate(ang, Image.BICUBIC, expand=True)
    x0, y0 = int(cx - card.size[0] / 2), int(cy - card.size[1] / 2)
    if shadow > 0:
        sm = m.resize((m.size[0] // 4 + 1, m.size[1] // 4 + 1)).filter(ImageFilter.GaussianBlur(5))
        sm = sm.resize(m.size).point(lambda v: int(v * shadow))
        o.paste(Image.new("RGB", m.size, (70, 60, 55)), (x0 + 10, y0 + 16), sm)
    o.paste(card, (x0, y0), m)


def collage(A, B, q):
    e1 = eio(prog(q, 0.0, 0.5))
    e2 = eoc(prog(q, 0.12, 0.6))
    e3 = eio(prog(q, 0.55, 1.0))
    o = soft_bg(A, 10)
    o = Image.blend(o, Image.new("RGB", (W, H), tuple(int(c * 255) for c in PAPER)), 0.45)
    Ap, Bp = to_pil(A), to_pil(B)
    # the current shot becomes a print and tilts away (it is covered by the end)
    if e3 < 0.95:
        paste_card(o, Ap, W / 2 - 50 * e1, H / 2 + 30 * e1, lerp(1.0, 0.74, e1), lerp(0, 4.5, e1), 24 * e1,
                   shadow=0.22 * e1)
    # the next one drops in from the upper right, straightens and grows to fill the frame
    if e2 > 0:
        sc = lerp(0.74, 1.0, e3)
        border = 24 * (1 - e3)
        cx = lerp(W * 1.25, W / 2 + 40, e2) + (W / 2 - (W / 2 + 40)) * e3
        cy = lerp(-H * 0.35, H / 2 - 30, e2) + 30 * e3
        ang = lerp(-12, -3, e2) * (1 - e3)
        if e3 >= 0.999:
            return B
        paste_card(o, Bp, cx, cy, sc, ang, border, shadow=0.22 * (1 - e3))
    return to_np(o)


def split(A, B, q, flip=False):
    out = A.copy()
    n = 3
    pw = W / n
    for i in range(n):
        e = eio(prog(q, i * 0.14, 0.72 + i * 0.14))
        if e <= 0:
            continue
        d = -1 if (i % 2 == 0) != flip else 1            # alternately from the top and from the bottom
        off = (1 - e) * H * 1.02 * d
        par = off * 0.35                                  # picture moves slower than its panel
        x0, x1 = int(round(i * pw)), int(round((i + 1) * pw))
        y0 = int(round(off))
        ya, yb = max(0, y0), min(H, y0 + H)
        if yb <= ya:
            continue
        sy = np.clip(np.arange(ya, yb) - int(round(par)), 0, H - 1)
        out[ya:yb, x0:x1] = B[sy, x0:x1]
        if e < 0.995:
            edge = ya if d < 0 else yb
            ey = (yb - 4) if d < 0 else ya
            ey = min(max(0, ey), H - 4)
            out[ey:ey + 4, x0:x1] = RED
            if i > 0:
                out[ya:yb, x0:x0 + 3] = comp(out[ya:yb, x0:x0 + 3], 0.9, PAPER)
    return out


_cur = [None]


def transition(kind, A_fn, B_fn, k):
    n = max(1, E.TDUR[kind])
    q = prog(k, 0, n)
    if kind in ("cut", "cont") or q >= 1:
        return B_fn(1.0, 0.0)
    B = B_fn(1.0, 0.0)
    if kind == "open":
        A = np.broadcast_to(PAPER, (H, W, 3)).astype(np.float32).copy()
        return split(A, B, q)
    A = A_fn(1.0, 0.0)
    if kind == "collage":
        return collage(A, B, q)
    order = [s["name"] for s in E.SHOTS if s["tin"] == "split"]
    return split(A, B, q, flip=(order.index(_cur[0]) % 2 == 0))


# ------------------------------------------------------------ type

LAB_X, LAB_Y = 70, int(H * 0.84)


@lru_cache(maxsize=64)
def sticker(lines, sizes, fonts, tracks, pad_x, pad_y, gap):
    """RGBA sticker: paper white, red hairline inner border, red lines of text"""
    ims = []
    for text, size, fnt, tr in zip(lines, sizes, fonts, tracks):
        f = font(fnt, size * SS)
        adv = [f.getlength(c) for c in text]
        tw = sum(adv) + tr * SS * (len(text) - 1)
        h = int(size * 1.2 * SS)
        m = Image.new("L", (int(tw) + 4 * SS, h), 0)
        d = ImageDraw.Draw(m)
        x = 2 * SS
        for c, a in zip(text, adv):
            d.text((x, h / 2 + size * 0.36 * SS), c, font=f, fill=255, anchor="ls")
            x += a + tr * SS
        ims.append(m.resize((m.size[0] // SS, m.size[1] // SS), Image.LANCZOS))
    tw = max(m.size[0] for m in ims)
    th = sum(m.size[1] for m in ims) + gap * (len(ims) - 1)
    sw, sh = tw + 2 * pad_x, th + 2 * pad_y
    img = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    base = Image.new("L", (sw * 2, sh * 2), 0)
    ImageDraw.Draw(base).rounded_rectangle([0, 0, sw * 2 - 1, sh * 2 - 1], radius=16, fill=255)
    base = base.resize((sw, sh), Image.LANCZOS)
    red = tuple(int(c * 255) for c in RED)
    img.paste(Image.new("RGBA", (sw, sh), tuple(int(c * 255) for c in PAPER) + (255,)), (0, 0), base)
    bd = Image.new("L", (sw * 2, sh * 2), 0)
    ImageDraw.Draw(bd).rounded_rectangle([18, 18, sw * 2 - 19, sh * 2 - 19], radius=22, outline=255, width=5)
    img.paste(Image.new("RGBA", (sw, sh), red + (255,)), (0, 0), bd.resize((sw, sh), Image.LANCZOS))
    y = pad_y
    for m in ims:
        img.paste(Image.new("RGBA", m.size, red + (255,)), ((sw - m.size[0]) // 2, y), m)
        y += m.size[1] + gap
    return img


def slap(img, stk, x, y, t, dur, base_ang=-2.5, anchor="left"):
    """drop the sticker on with a small bounce, peel it off at the end; x,y = left-centre (or centre)"""
    if t < 0 or t > dur:
        return img
    a_in = prog(t, 0.0, 0.22)
    s = lerp(1.32, 1.0, eic(a_in) if a_in < 1 else 1.0)
    if a_in >= 1:                                                 # bounce after it lands
        tb = t - 0.22
        s = 1 - 0.035 * math.sin(min(1.0, tb / 0.22) * math.pi) * math.exp(-tb * 4)
    ang = lerp(-9, base_ang, eoc(a_in))
    alpha = clamp(a_in * 3)
    po = eic(prog(t, dur - 0.32, dur))                            # peel off
    s *= 1 + 0.06 * po
    ang += 6 * po
    alpha *= 1 - po
    dx, dy = 50 * po, -40 * po - 30 * (1 - eic(a_in)) if a_in < 1 else -40 * po
    if alpha <= 0.01:
        return img
    sw, sh = stk.size
    st = stk.resize((max(1, int(sw * s)), max(1, int(sh * s))), Image.BICUBIC).rotate(ang, Image.BICUBIC, expand=True)
    al = st.split()[3]
    cx = (x + sw / 2 if anchor == "left" else x) + dx
    cy = y + dy
    x0, y0 = int(cx - st.size[0] / 2), int(cy - st.size[1] / 2)
    o = to_pil(img)
    lift = 1 - eic(a_in) * 0.6
    sh_m = al.resize((al.size[0] // 3 + 1, al.size[1] // 3 + 1)).filter(ImageFilter.GaussianBlur(4)).resize(al.size)
    o.paste(Image.new("RGB", st.size, (60, 50, 45)), (x0 + int(6 + 14 * lift), y0 + int(9 + 18 * lift)),
            sh_m.point(lambda v: int(v * 0.25 * alpha)))
    o.paste(st.convert("RGB"), (x0, y0), al.point(lambda v: int(v * alpha)))
    return to_np(o)


def label(img, g):
    for text, t_in, t_end in LTIMES:
        if t_in <= g < t_end:
            stk = sticker((text,), (60,), (F_BLACK,), (2,), 34, 22, 0)
            img = slap(img, stk, LAB_X, LAB_Y, g - t_in, t_end - t_in)
    return img


# --- end logo

def end_logo(img, g):
    if g < E.LOGO_IN:
        return img
    t = g - E.LOGO_IN
    stk = sticker(("GENERAL", "TOBACCO"), (124, 124), (F_BLACK, F_BLACK), (3, 3), 70, 54, -14)
    img = slap(img, stk, W / 2, H * 0.44, t, 99.0, base_ang=-2.0, anchor="centre")
    ts = g - E.LOGO_SUB
    if ts > 0:
        k = sticker(("KARACHI",), (44,), (F_XB,), (20,), 30, 14, 0)
        img = slap(img, k, W / 2 + 40, H * 0.44 + 245, ts, 99.0, base_ang=2.0, anchor="centre")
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
    if tin in ("open", "collage", "split") and k < E.TDUR[tin] + 1:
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
