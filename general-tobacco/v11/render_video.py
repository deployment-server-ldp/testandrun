"""Render picture for v11 "FOLD & RULE".  usage: python3 render_video.py WORK_DIR OUT.mp4 [--frames a,b]
WORK_DIR holds shots/<name>/ (720x1280 PNGs: stabilised where it helped, else original) and cc.json.

Colour: the footage keeps its own look (client) — only a neutral per-shot correction, constant per shot.
Concept: editorial print. Section changes turn like a page in 3D (the right half folds over the spine in
perspective and lands as the next shot's left half), or the frame is sliced on a steep diagonal and the two pieces
slide apart along the cut (red cut edges) revealing the next shot; beat cut-ins inside a flow. Type: a red rule
draws, and the 1-2 word process name in red Black type with a white halo slides out from behind the rule with its
tracking closing up; it slides back into the rule to leave. Logo: GENERAL and TOBACCO slide out of one central rule in
opposite directions over the source's own defocus, KARACHI below. Ends on white.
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
def count(d):
    return len(os.listdir(os.path.join(WORK, d)))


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
    i = max(1, min(count(sh["dir"]), i))
    u = clamp(tl / sh["d"], -0.3, 1.3)
    e = eio(clamp(u)) * 0.5 + clamp(u) * 0.5
    (x0, y0, z0), (x1, y1, z1) = sh["cam"]
    cx, cy, z = lerp(x0, x1, e), lerp(y0, y1, e), max(1.0, lerp(z0, z1, e)) * zoom_extra
    cw, ch = SW / z, SH / z
    bx = min(max(cx * SW - cw / 2, 0), SW - cw) if z >= 1 else cx * SW - cw / 2
    by = min(max(cy * SH - ch / 2, 0), SH - ch) if z >= 1 else cy * SH - ch / 2
    src = load(os.path.join(WORK, sh["dir"], f"{i:05d}.png"))
    if rot:
        src = src.rotate(rot, Image.BICUBIC, center=(cx * SW, cy * SH), fillcolor=(250, 250, 248))
    out = src.resize((W, H), Image.LANCZOS, box=(bx, by, bx + cw, by + ch))
    out = out.filter(ImageFilter.UnsharpMask(radius=1.6, percent=45, threshold=3))
    return correct(to_np(out), sh["name"])




# ------------------------------------------------------------ transitions (page fold, diagonal slice, punch)

def coeffs(dst, src):
    A, b = [], []
    for (x, y), (u, v) in zip(dst, src):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
    return np.linalg.solve(np.array(A, float), np.array(b, float)).tolist()


def warp(img_pil, quad, src_rect, out):
    """paste src_rect of img_pil onto out (PIL) inside quad, perspective-correct, anti-aliased edge"""
    x0, y0, x1, y1 = src_rect
    c = coeffs(quad, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    face = img_pil.transform((W, H), Image.PERSPECTIVE, c, Image.BICUBIC)
    m = Image.new("L", (W * 2, H * 2), 0)
    ImageDraw.Draw(m).polygon([(x * 2, y * 2) for x, y in quad], fill=255)
    out.paste(face, (0, 0), m.resize((W, H), Image.LANCZOS))


def fold(A, B, q):
    phi = math.pi * eio(q)
    D = 2.6 * W
    hx, hh = W / 2, H / 2
    zoom = 1.0

    def P(x, y, z):
        s = D / (D + z) * zoom
        return ((x - hx) * s + hx, (y - hh) * s + hh)

    left = A if phi < math.pi else B
    base = np.concatenate([left[:, : W // 2], B[:, W // 2:]], axis=1)
    # soft shadow the turning page throws onto the half it is about to cover / has just left
    sh = math.sin(phi) * 0.22
    side = (XX < hx) if phi > math.pi / 2 else (XX > hx)
    dist = np.abs(XX - hx) / (W / 2)
    shade = 1 - sh * np.clip(1 - dist / max(0.15, abs(math.cos(phi))), 0, 1) * side
    out = to_pil(base * shade[..., None])
    fx = hx + (W / 2) * math.cos(phi)
    fz = -(W / 2) * math.sin(phi)
    ht, hb = P(hx, 0, 0), P(hx, H, 0)
    ft, fb = P(fx, 0, fz), P(fx, H, fz)
    light = 0.86 + 0.14 * abs(math.cos(phi))
    if phi < math.pi / 2:
        warp(to_pil(A * light), [ht, ft, fb, hb], (W // 2, 0, W, H), out)
    elif phi < math.pi - 1e-3:
        warp(to_pil(B * light), [ft, ht, hb, fb], (0, 0, W // 2, H), out)
    o = to_np(out)
    if 0.02 < q < 0.98:                                            # red spine
        o = comp(o, np.clip((2.0 - np.abs(XX - ht[0])) / 1.0, 0, 1)[..., None] * math.sin(math.pi * q), RED)
    return o


def shift(img, dx, dy):
    dx, dy = int(round(dx)), int(round(dy))
    out = np.empty_like(img)
    out[:] = PAPER
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    if H - abs(dy) > 0 and W - abs(dx) > 0:
        out[yd, xd] = img[ys, xs]
    return out


ANG = math.radians(62)                                             # steep diagonal cut
TX, TY = math.cos(ANG), -math.sin(ANG)                             # along the cut (up-right)
NX, NY = math.sin(ANG), math.cos(ANG)                              # normal


def split(A, B, q):
    e = eio(q)
    sep = e * W * 0.95
    rel = (XX - W / 2) * NX + (YY - H / 2) * NY                    # signed distance from the cut
    # each piece slides along the cut in opposite directions and drifts apart along the normal
    a1 = shift(A, -TX * sep * 0.6 - NX * sep * 0.5, -TY * sep * 0.6 - NY * sep * 0.5)
    a2 = shift(A, TX * sep * 0.6 + NX * sep * 0.5, TY * sep * 0.6 + NY * sep * 0.5)
    r1 = rel + sep * 0.5
    r2 = rel - sep * 0.5
    m1 = np.clip(-r1 / 1.2 + 0.5, 0, 1)[..., None]
    m2 = np.clip(r2 / 1.2 + 0.5, 0, 1)[..., None]
    out = B * (1 - m1) * (1 - m2) + a1 * m1 + a2 * m2
    if 0 < q < 1:
        f = (1 - eic(prog(q, 0.75, 1.0))) * eoc(prog(q, 0.0, 0.12))
        for r in (r1, r2):
            out = comp(out, np.clip((3.0 - np.abs(r)) / 1.0, 0, 1)[..., None] * f, RED)
    return out


def transition(kind, A_fn, B_fn, k):
    n = max(1, E.TDUR[kind])
    q = prog(k, 0, n)
    if kind in ("cut", "cont"):
        return B_fn(1.0, 0.0)
    if q >= 1:
        return B_fn(1.0, 0.0)
    B = B_fn(1.05 - 0.05 * eoc(prog(q, 0.3, 1.0)), 0.0)             # incoming settles (parallax)
    if kind in ("fold", "open"):
        A = A_fn(1.0, 0.0) if kind == "fold" else np.broadcast_to(PAPER, (H, W, 3)).astype(np.float32)
        return fold(A, B, q)
    if kind == "split":
        return split(A_fn(1.0 + 0.04 * eio(q), 0.0), B, q)
    return B


# ------------------------------------------------------------ rule + type

SS = 2


def put(img, rgba, x0, y0, halo=0.85, blur=10):
    """composite with a soft white halo (keeps red type legible on any machine)"""
    h, w = rgba.shape[:2]
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if X1 <= X0 or Y1 <= Y0:
        return img
    sub = rgba[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
    a = sub[..., 3:4]
    if halo:
        ha = to_np(Image.fromarray((a[..., 0] * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(blur)))[..., None]
        ha = np.clip(ha * 2.2, 0, 1)
        img[Y0:Y1, X0:X1] = comp(img[Y0:Y1, X0:X1], ha * halo, PAPER)
    img[Y0:Y1, X0:X1] = img[Y0:Y1, X0:X1] * (1 - a) + sub[..., :3] * a
    return img


def spaced_text(d, x, y, text, f, track, fill):
    for ch in text:
        d.text((x, y), ch, font=f, fill=fill, anchor="ls")
        x += f.getlength(ch) + track
    return x


def rule_word(img, text, lx, yc, t, t_out, g, size=80, rule_h=118, direction=1, fnt=None, col=RED8, rule=True,
              gap=26, slow=1.0):
    """red rule at lx; the word slides out of it (direction +1 = to the right, -1 = to the left)"""
    f = font(fnt or F_BLACK, size * SS)
    qr = eoc(prog(t, 0.0, 0.30 * slow))
    qt = eoc(prog(t, 0.15 * slow, 0.85 * slow))
    qo = eic(prog(g, t_out, t_out + 0.22)) if t_out is not None else 0.0
    qro = eic(prog(g, t_out + 0.12, t_out + 0.3)) if t_out is not None else 0.0
    vis = qt * (1 - qo)
    rh = rule_h * qr * (1 - qro)
    if rh < 1 and vis < 0.01:
        return img
    track = 14 * (1 - qt) * SS
    tw = sum(f.getlength(c) for c in text) / SS + (len(text) - 1) * track / SS
    bw = int(tw + gap + 40)
    bh = int(rule_h + 40)
    lay = Image.new("RGBA", (bw * SS, bh * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    base_y = (bh / 2 + size * 0.36) * SS
    if vis > 0.01:
        off = (1 - vis) * (tw + gap)
        x = (gap + 20 - off) * SS if direction > 0 else (bw - 20 - gap - tw + off) * SS
        T = Image.new("L", lay.size, 0)
        spaced_text(ImageDraw.Draw(T), x, base_y, text, f, track, 255)
        clip = Image.new("L", lay.size, 0)                         # only on the open side of the rule
        if direction > 0:
            ImageDraw.Draw(clip).rectangle((14 * SS, 0, bw * SS, bh * SS), fill=255)
        else:
            ImageDraw.Draw(clip).rectangle((0, 0, (bw - 14) * SS, bh * SS), fill=255)
        T = Image.fromarray((np.asarray(T, np.uint16) * np.asarray(clip, np.uint16) // 255).astype(np.uint8))
        lay.paste(col + (255,), (0, 0), T)
    if rule and rh >= 1:
        rx = 6 * SS if direction > 0 else (bw - 6) * SS
        d.rectangle((rx - 4 * SS, (bh / 2 - rh / 2) * SS, rx + 4 * SS, (bh / 2 + rh / 2) * SS), fill=RED8 + (255,))
    lay = lay.resize((bw, bh), Image.LANCZOS)
    arr = np.asarray(lay, np.float32) / 255.0
    x0 = int(lx - 6) if direction > 0 else int(lx - bw + 6)
    return put(img, arr, x0, int(yc - bh / 2))


LAB_X, LAB_Y, LAB_SIZE, LAB_PAD, LAB_H = 64, int(H * 0.835), 62, 34, 110


@lru_cache(maxsize=16)
def label_art(text):
    """white Black-weight text on a solid brand-red block (2x supersampled)"""
    f = font(F_BLACK, LAB_SIZE * SS)
    track = 2 * SS
    tw = sum(f.getlength(c) for c in text) + (len(text) - 1) * track
    bw = int(tw / SS + 2 * LAB_PAD)
    T = Image.new("L", (bw * SS, LAB_H * SS), 0)
    spaced_text(ImageDraw.Draw(T), LAB_PAD * SS, (LAB_H / 2 + LAB_SIZE * 0.36) * SS, text, f, track, 255)
    return bw, np.asarray(T.resize((bw, LAB_H), Image.LANCZOS), np.float32)[..., None] / 255.0


def tag(img, text, t, dur):
    """red block wipes in from the left revealing the white word with it (the word eases up a few px);
    at the end the block wipes off to the right, taking the word with it — the block is never empty"""
    bw, T = label_art(text)
    qi = eoc(prog(t, 0.0, 0.6))                       # block + word in
    qb = eio(prog(t, dur - 0.45, dur))                # block + word out (to the right)
    xl = int(round(bw * qb))
    xr = int(round(bw * qi))
    if xr - xl < 1:
        return img
    x0, y0 = LAB_X, LAB_Y - LAB_H // 2
    reg = img[y0:y0 + LAB_H, x0:x0 + bw]
    blk = np.zeros((LAB_H, bw, 1), np.float32)
    blk[:, xl:xr] = 1.0
    reg[:] = reg * (1 - 0.16 * blk)                   # soft lift so it separates from busy machinery
    reg[:] = comp(reg, blk, RED)
    dy = int(round((1 - eoc(prog(t, 0.0, 0.7))) * 18))
    a = np.zeros_like(T)
    a[dy:] = T[: LAB_H - dy]
    reg[:] = comp(reg, a * blk, np.ones(3, np.float32))
    img[y0:y0 + LAB_H, x0:x0 + bw] = reg
    return img


def label(img, g):
    for text, i0, i1 in E.GROUPS:
        first, last = E.SHOTS[i0], E.SHOTS[i1]
        t_in = first["t0"] + (E.TDUR[first["tin"]] / FPS * 0.55 if first["tin"] in ("fold", "split", "open") else 0.15)
        t_end = last["t0"] + last["d"] - 0.04
        if t_in <= g < t_end:
            img = tag(img, text, g - t_in, t_end - t_in)
    return img


def end_logo(img, g):
    if g < E.LOGO_IN:
        return img
    t = g - E.LOGO_IN
    yc = H * 0.42
    img = rule_word(img, "GENERAL", W / 2 - 4, yc, t, None, g, size=86, rule_h=132, direction=-1, gap=26, slow=1.4)
    img = rule_word(img, "TOBACCO", W / 2 + 4, yc, t - 0.08, None, g, size=86, rule_h=132, direction=1, gap=26, slow=1.4)
    t2 = g - E.LOGO_HIT
    if t2 > 0:
        img = rule_word(img, "K A R A C H I", W / 2 - 150, yc + 150, t2, None, g, size=46, rule_h=0,
                        direction=1, fnt=F_XB, rule=False, gap=10, slow=1.4)
    return img


# ------------------------------------------------------------ frame

def render_frame(fi):
    t = (fi + 0.5) / FPS
    idx = max(i for i, s in enumerate(E.SHOTS) if s["t0"] <= t)
    sh = E.SHOTS[idx]
    tl = t - sh["t0"]
    k = tl * FPS
    tin = sh["tin"]
    if tin and k < E.TDUR[tin] + 1:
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
