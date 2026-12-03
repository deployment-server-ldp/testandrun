#!/usr/bin/env python3
"""Orchid Spare Parts - cinematic CNC commercial renderer.

Theme: "Cyan Blueprint / Precision Noir" - teal-steel grade, blueprint HUD,
kinetic typography, 2.5D camera moves (zoom/rotate/keystone), speed ramps,
zoom-through, whip and light-flash transitions. Human shots are excluded.

usage: render_video.py SOURCE.mp4 WORKDIR OUT_SILENT.mp4
"""
import math, os, subprocess, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SRC, WORK, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
W, H, FPS = 1080, 1920, 30
SW, SH = 720, 1280
DUR = 22.0
NF = int(DUR * FPS)
CYAN = np.array([0.12, 0.80, 0.92], np.float32)
FONT_BOLD = "/usr/share/fonts/opentype/inter/InterDisplay-Bold.otf"
FONT_XB = "/usr/share/fonts/opentype/inter/Inter-ExtraBold.otf"
FONT_MED = "/usr/share/fonts/opentype/inter/Inter-Medium.otf"
FONT_LIGHT = "/usr/share/fonts/opentype/inter/Inter-ExtraLight.otf"

# ---------------------------------------------------------------- timeline
# (out_start, out_end, src_a, src_b, speed_profile, camera)
# camera: dict of start->end values: s zoom, cx/cy centre offset (src px),
#         r rotation deg, k vertical keystone, kx horizontal keystone
SHOTS = [
    dict(t=(2.0, 4.0), src=(3.30, 4.45), v=[1.0, 0.8],
         cam=dict(s=(1.12, 1.30), cx=(40, 0), cy=(60, 40), r=(-2.0, 0.4), k=(0.05, 0.0), kx=(0.0, -0.02))),
    dict(t=(4.0, 5.5), src=(7.20, 8.95), v=[1.4, 1.0],
         cam=dict(s=(1.25, 1.12), cx=(0, 0), cy=(-30, 10), r=(1.2, -0.6), k=(0.0, 0.03), kx=(0.03, 0.0))),
    dict(t=(5.5, 7.0), src=(9.10, 10.45), v=[1.0, 0.8],
         cam=dict(s=(1.10, 1.26), cx=(0, 0), cy=(0, -20), r=(0.0, -1.2), k=(0.02, -0.02), kx=(0.0, 0.0))),
    dict(t=(7.0, 9.0), src=(10.60, 13.60), v=[2.0, 1.0, 0.9],
         cam=dict(s=(1.30, 1.14), cx=(30, -30), cy=(0, 0), r=(-1.5, 0.8), k=(0.0, 0.0), kx=(-0.03, 0.03))),
    dict(t=(9.0, 10.5), src=(14.30, 16.95), v=[1.0, 1.4, 2.2],
         cam=dict(s=(1.15, 1.32), cx=(0, 20), cy=(20, 60), r=(0.6, -0.8), k=(0.03, 0.0), kx=(0.0, 0.0))),
    dict(t=(10.5, 12.0), src=(17.10, 18.15), v=[0.6, 0.9],
         cam=dict(s=(1.35, 1.18), cx=(0, 0), cy=(-40, 0), r=(0.0, 1.0), k=(-0.02, 0.02), kx=(0.0, 0.0))),
    dict(t=(12.0, 13.5), src=(18.30, 20.05), v=[1.0, 1.2],
         cam=dict(s=(1.14, 1.26), cx=(-20, 30), cy=(0, 0), r=(1.4, -0.4), k=(0.0, 0.0), kx=(0.03, -0.02))),
    dict(t=(13.5, 16.5), src=(20.70, 23.70), v=[1.8, 0.35, 0.35, 1.6],
         cam=dict(s=(1.32, 1.12), cx=(30, -10), cy=(40, -20), r=(-1.2, 1.2), k=(0.03, -0.02), kx=(-0.03, 0.03))),
    dict(t=(16.5, 18.0), src=(4.55, 5.35), v=[1.0, 0.7],
         cam=dict(s=(1.45, 1.62), cx=(-20, -60), cy=(60, 30), r=(-1.0, 0.6), k=(0.0, 0.03), kx=(0.02, 0.0))),
]
END_BG_SRC = (22.40, 23.70)  # living background for brand lockup
# transition at the start of shot i (index into SHOTS; 0 = from intro)
TRANS_IN = ["zoom", "whip_up", "zoom", "whip_left", "flash", "zoom", "whip_right", "zoom", "flash"]
IMPACTS = [2.0, 10.5, 18.0]


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def ease_out(x, p=3):
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** p


def lerp(a, b, x):
    return a + (b - a) * x


# ---------------------------------------------------------------- decoding
def decode(a, b, name):
    path = os.path.join(WORK, name + ".npy")
    meta = os.path.join(WORK, name + ".meta")
    if not os.path.exists(path):
        start = max(a - 0.1, 0)
        cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{b - start + 0.3:.3f}", "-i", SRC,
               "-vf", f"fps={FPS},scale={SW}:{SH}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        raw = subprocess.run(cmd, check=True, stdout=subprocess.PIPE).stdout
        arr = np.frombuffer(raw, np.uint8).reshape(-1, SH, SW, 3)
        np.save(path, arr)
        open(meta, "w").write(str(start))
    return np.load(path, mmap_mode="r"), float(open(meta).read())


def speed_map(v):
    """Normalised cumulative source progress for a piecewise-linear speed profile."""
    us = np.linspace(0, 1, 1001)
    vs = np.interp(us, np.linspace(0, 1, len(v)), v)
    cum = np.concatenate([[0], np.cumsum((vs[1:] + vs[:-1]) / 2)])
    return us, cum / cum[-1]


CLIPS = None
END_CLIP = None
MAPS = [speed_map(s["v"]) for s in SHOTS]


def load_all():
    global CLIPS, END_CLIP
    CLIPS = [decode(*s["src"], f"shot{i}") for i, s in enumerate(SHOTS)]
    END_CLIP = decode(*END_BG_SRC, "endbg")


def sample(clip, src_t):
    arr, start = clip
    f = (src_t - start) * FPS
    f = min(max(f, 0), len(arr) - 1.001)
    i0 = int(f)
    a = f - i0
    if a < 0.12:
        return np.asarray(arr[i0])
    if a > 0.88:
        return np.asarray(arr[i0 + 1])
    return (arr[i0].astype(np.float32) * (1 - a) + arr[i0 + 1].astype(np.float32) * a).astype(np.uint8)


# ---------------------------------------------------------------- camera
def quad(s, cx, cy, r, k, kx):
    """Source quad (UL, LL, LR, UR) for PIL QUAD; auto-grows zoom so no border shows."""
    for _ in range(40):
        hw, hh = SW / 2 / s, SH / 2 / s
        pts = [(-hw * (1 + k), -hh * (1 + kx)), (-hw * (1 - k), hh * (1 + kx)),
               (hw * (1 - k), hh * (1 - kx)), (hw * (1 + k), -hh * (1 - kx))]
        c, si = math.cos(math.radians(r)), math.sin(math.radians(r))
        out = [(SW / 2 + cx + x * c - y * si, SH / 2 + cy + x * si + y * c) for x, y in pts]
        if all(1 <= x <= SW - 1 and 1 <= y <= SH - 1 for x, y in out):
            return out
        s *= 1.015
    return out


def shake(t):
    dx = dy = dr = 0.0
    for ti in IMPACTS:
        d = t - ti
        if 0 <= d < 0.6:
            a = math.exp(-d * 7)
            dx += a * 9 * math.sin(d * 83)
            dy += a * 12 * math.sin(d * 61 + 1)
            dr += a * 0.6 * math.sin(d * 47)
    return dx, dy, dr


# ---------------------------------------------------------------- precomputed
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
rr = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 * 0.85 + ((yy - H / 2) / (H / 2)) ** 2)
VIGNETTE = (1 - 0.55 * np.clip(rr - 0.35, 0, 1) ** 1.6)[..., None].astype(np.float32)
del yy, xx, rr
RNG = np.random.default_rng(7)
GRAIN = [RNG.normal(0, 1, (H // 2, W // 2)).astype(np.float32) for _ in range(6)]
# particles: x, y, depth, size, vx, vy, phase
NP = 70
PART = np.column_stack([RNG.uniform(0, W, NP), RNG.uniform(0, H, NP), RNG.uniform(0.2, 1.0, NP),
                        RNG.uniform(1.5, 6, NP), RNG.uniform(-12, 12, NP), RNG.uniform(-40, -8, NP),
                        RNG.uniform(0, 6.28, NP)])


def grade(img):
    """img float32 0..1 -> graded (teal shadows, warm-steel highlights, filmic contrast)."""
    y = img[..., 0] * 0.2126 + img[..., 1] * 0.7152 + img[..., 2] * 0.0722
    y = y[..., None]
    img = y + (img - y) * 0.92                       # slight desat for premium look
    img = img + (img - 0.5) * 0.18                   # contrast
    img = img * img * (3 - 2 * img) * 0.35 + img * 0.65  # filmic S
    sh = (1 - y) ** 2
    hi = y ** 2
    img = img + sh * np.array([-0.035, 0.012, 0.045], np.float32) + hi * np.array([0.035, 0.012, -0.03], np.float32)
    img = 0.025 + img * 0.955                        # lifted blacks / rolled whites
    return np.clip(img, 0, 1)


def glow(img, strength=1.0):
    small = Image.fromarray((img * 255).astype(np.uint8)).resize((270, 480), Image.BILINEAR)
    s = np.asarray(small).astype(np.float32) / 255
    lum = s.max(axis=2)
    hl = np.clip((lum - 0.72) / 0.28, 0, 1) ** 2
    # bloom
    bl = Image.fromarray((s * hl[..., None] * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(7))
    # anamorphic streak (horizontal)
    c = np.cumsum(np.pad(hl, ((0, 0), (60, 60))), axis=1)
    streak = (c[:, 120:] - c[:, :-120])[:, :270] / 60.0
    st = np.clip(streak, 0, 1)[..., None] * np.array([0.35, 0.75, 1.0], np.float32)
    add = np.asarray(bl).astype(np.float32) / 255 * 0.45 + st * 0.30
    add = np.asarray(Image.fromarray((np.clip(add, 0, 1) * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR))
    return img + add.astype(np.float32) / 255 * strength


def dir_blur(img, length, axis):
    L = int(length)
    if L < 2:
        return img
    pad = [(0, 0)] * 3
    pad[axis] = (L, L)
    p = np.pad(img, pad, mode="edge")
    c = np.cumsum(p, axis=axis, dtype=np.float32)
    n = img.shape[axis]
    sl = lambda a, b: tuple(slice(a, b) if i == axis else slice(None) for i in range(3))
    return (c[sl(L + L // 2, L + L // 2 + n)] - c[sl(L // 2, L // 2 + n)]) / L


def zoom_blur(img, amount, k=6):
    if amount < 0.01:
        return img
    pil = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    acc = img.copy()
    for i in range(1, k):
        sc = 1 + amount * i / (k - 1)
        w2, h2 = int(W * sc), int(H * sc)
        z = pil.resize((w2, h2), Image.BILINEAR).crop(((w2 - W) // 2, (h2 - H) // 2, (w2 - W) // 2 + W, (h2 - H) // 2 + H))
        acc += np.asarray(z).astype(np.float32) / 255
    return acc / k


def chroma(img, px):
    px = int(px)
    if px < 1:
        return img
    out = img.copy()
    out[..., 0] = np.roll(img[..., 0], px, axis=1)
    out[..., 2] = np.roll(img[..., 2], -px, axis=1)
    return out


# ---------------------------------------------------------------- shot render
def render_shot(i, t, extra_s=1.0, off=(0, 0)):
    sh = SHOTS[i]
    t0, t1 = sh["t"]
    u = (t - t0) / (t1 - t0)
    us, cum = MAPS[i]
    a, b = sh["src"]
    src_t = a + (b - a) * float(np.interp(u, us, cum))
    frame = sample(CLIPS[i], src_t)
    cam = sh["cam"]
    e = ease(u) * 0.7 + u * 0.3
    g = {k: lerp(v[0], v[1], e) for k, v in cam.items()}
    dx, dy, dr = shake(t)
    s = g["s"] * extra_s
    q = quad(s, g["cx"] + dx + off[0] * SW / W / s, g["cy"] + dy + off[1] * SH / H / s,
             g["r"] + dr, g["k"], g["kx"])
    im = Image.fromarray(frame).transform((W, H), Image.QUAD, [c for p in q for c in p], Image.BICUBIC)
    return np.asarray(im).astype(np.float32) / 255


def shot_frame(t):
    """Footage frame (graded) at time t with transitions applied."""
    idx = next(i for i, s in enumerate(SHOTS) if s["t"][0] <= t < s["t"][1])
    t0, t1 = SHOTS[idx]["t"]
    d_in, d_out = t - t0, t1 - t
    tin = TRANS_IN[idx]
    tout = TRANS_IN[idx + 1] if idx + 1 < len(SHOTS) else "end"
    extra, off, zb, mb, ca, gain = 1.0, [0, 0], 0.0, (0, 0), 0.0, 0.0
    mix_other = None
    TW = 0.2
    # ---- incoming
    if d_in < TW:
        p = 1 - d_in / TW
        if tin == "zoom":
            extra *= 1 + 0.45 * p ** 3
            zb = max(zb, 0.18 * p ** 2)
            ca = max(ca, 10 * p)
            gain += 0.5 * p ** 3
        elif tin.startswith("whip"):
            v = {"whip_up": (0, 1), "whip_left": (1, 0), "whip_right": (-1, 0)}[tin]
            off[0] -= v[0] * 160 * p ** 2
            off[1] -= v[1] * 160 * p ** 2
            mb = (420 * p ** 1.5, 0 if v[1] else 1)
            if d_in < 2 / FPS and idx > 0:
                mix_other = (idx - 1, t - 1 / FPS, 0.5)
        elif tin == "flash":
            gain += 1.6 * math.exp(-(d_in / 0.07) ** 2)
    # ---- outgoing
    if d_out < TW:
        p = 1 - d_out / TW
        if tout == "zoom":
            extra *= 1 + 0.6 * p ** 2.5
            zb = max(zb, 0.25 * p ** 2)
            ca = max(ca, 10 * p)
            gain += 0.4 * p ** 3
        elif tout.startswith("whip"):
            v = {"whip_up": (0, 1), "whip_left": (1, 0), "whip_right": (-1, 0)}[tout]
            off[0] += v[0] * 160 * p ** 2
            off[1] += v[1] * 160 * p ** 2
            mb = (420 * p ** 1.5, 0 if v[1] else 1)
        elif tout == "flash":
            gain += 1.6 * math.exp(-(d_out / 0.07) ** 2)
        elif tout == "end":
            gain += 2.5 * p ** 3
            zb = max(zb, 0.12 * p ** 2)
    img = render_shot(idx, t, extra, off)
    if mix_other is not None:
        j, tt, w = mix_other
        other = render_shot(j, SHOTS[j]["t"][1] - 1e-3, 1.0, (0, 0))
        img = img * (1 - w) + other * w
    if mb[0] > 2:
        img = dir_blur(img, mb[0], mb[1])
    img = grade(img)
    img = glow(img)
    if zb > 0:
        img = zoom_blur(img, zb)
    if ca > 0:
        img = chroma(img, ca)
    if gain > 0:
        img = img + gain * np.array([1.0, 0.92, 0.82], np.float32) * (0.35 + img)
    return img, idx


# ---------------------------------------------------------------- graphics
_fonts = {}


def font(path, size):
    key = (path, size)
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(path, size)
    return _fonts[key]


def kinetic_word(text, fpath, size, t, t_start, center, tracking=0.2, stagger=0.045, dur=0.45,
                 t_out=None, out_dur=0.3, rise=1.0, track_grow=0.0):
    """Returns RGBA-ish (mask L image, alpha float) - letters rise from a clip line with stagger."""
    f = font(fpath, size)
    trk = size * (tracking + track_grow * max(0, t - t_start))
    widths = [f.getlength(ch) for ch in text]
    total = sum(widths) + trk * (len(text) - 1)
    asc, desc = f.getmetrics()
    lh = asc + desc
    mask = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(mask)
    x = center[0] - total / 2
    top = center[1] - lh / 2
    for n, ch in enumerate(text):
        p = ease_out((t - t_start - n * stagger) / dur, 4)
        if t_out is not None:
            q = ease((t - t_out - n * stagger * 0.5) / out_dur)
        else:
            q = 0
        if p > 0 and q < 1:
            letter = Image.new("L", (int(widths[n]) + 8, lh), 0)
            ImageDraw.Draw(letter).text((4, 0), ch, font=f, fill=int(255 * min(1, p * 1.4) * (1 - q)))
            yoff = int((1 - p) * lh * rise - q * lh * 0.6)
            # clip window: letters appear from behind a baseline mask
            win = Image.new("L", letter.size, 0)
            win.paste(letter, (0, yoff))  # paste clips -> masked reveal
            mask.paste(win, (int(x) - 4, int(top)), win)
        x += widths[n] + trk
    return mask


def composite(img, mask, color, alpha=1.0, sweep=None):
    m = np.asarray(mask).astype(np.float32)[..., None] / 255 * alpha
    col = np.broadcast_to(np.array(color, np.float32), img.shape).copy()
    if sweep is not None:  # metallic light sweep (diagonal band)
        ys, xs = np.ogrid[0:H, 0:W]
        band = np.exp(-(((xs + ys * 0.35) - sweep) / 70.0) ** 2).astype(np.float32)[..., None]
        grad = (0.78 + 0.22 * (1 - np.arange(H, dtype=np.float32) / H))[:, None, None]
        col = col * grad + band * 0.8
    return img * (1 - m) + col * m


def hud(img, t, alpha):
    if alpha <= 0.01:
        return img
    lay = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(lay)
    m, L = 64, 70
    grow = ease_out((t - 2.0) / 0.6)
    L = int(L * grow)
    for (cx, cy, sx, sy) in [(m, m + 120, 1, 1), (W - m, m + 120, -1, 1), (m, H - m - 160, 1, -1), (W - m, H - m - 160, -1, -1)]:
        d.line([(cx, cy), (cx + sx * L, cy)], fill=255, width=3)
        d.line([(cx, cy), (cx, cy + sy * L)], fill=255, width=3)
    # scrolling ruler on the right (parallax graphic)
    off = (t * 55) % 28
    for n in range(-1, 36):
        y = 520 + n * 28 + off
        if 520 <= y <= 1400:
            ln = 22 if (n % 5 == 0) else 10
            d.line([(W - m - ln, y), (W - m, y)], fill=150, width=2)
    # centre focus ticks
    c = (W // 2, H // 2)
    g = 14
    for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
        d.line([(c[0] + dx * g, c[1] + dy * g), (c[0] + dx * (g + 16), c[1] + dy * (g + 16))], fill=170, width=2)
    m_ = np.asarray(lay).astype(np.float32)[..., None] / 255 * (alpha * 0.45)
    return img * (1 - m_) + np.array([0.85, 0.97, 1.0], np.float32) * m_


def particles(img, t, alpha=1.0):
    lay = Image.new("L", (W // 2, H // 2), 0)
    d = ImageDraw.Draw(lay)
    for x0, y0, z, sz, vx, vy, ph in PART:
        x = ((x0 + vx * t * z * 3 + math.sin(t * 0.7 + ph) * 25 * z) % W) / 2
        y = ((y0 + vy * t * z * 2.5) % H) / 2
        r = sz * z * 0.8
        tw = 0.5 + 0.5 * math.sin(t * 2.2 + ph * 3)
        d.ellipse([x - r, y - r, x + r, y + r], fill=int(255 * z * (0.4 + 0.6 * tw)))
    lay = lay.filter(ImageFilter.GaussianBlur(1.6)).resize((W, H), Image.BILINEAR)
    m = np.asarray(lay).astype(np.float32)[..., None] / 255 * 0.35 * alpha
    return img + m * np.array([1.0, 0.88, 0.7], np.float32)


def blueprint_grid(img, t, alpha):
    lay = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(lay)
    step = 72
    for n in range(-14, 15):
        p = ease_out((t - abs(n) * 0.025) / 0.7)
        if p <= 0:
            continue
        x = W / 2 + n * step
        y = H / 2 + n * step
        lh = H / 2 * p
        lw = W / 2 * p
        wcol = 120 if n % 4 == 0 else 55
        d.line([(x, H / 2 - lh), (x, H / 2 + lh)], fill=wcol, width=1)
        if abs(n) <= 14:
            d.line([(W / 2 - lw, y), (W / 2 + lw, y)], fill=wcol, width=1)
    m = np.asarray(lay).astype(np.float32)[..., None] / 255 * alpha
    return img + m * CYAN * 0.55


def scanline(img, y, alpha):
    ys = np.arange(H, dtype=np.float32)[:, None, None]
    band = np.exp(-((ys - y) / 6) ** 2) * 1.0 + np.exp(-((ys - y) / 90) ** 2) * 0.18
    return img + band * CYAN * alpha


# ---------------------------------------------------------------- frames
def intro_frame(t):
    img = np.zeros((H, W, 3), np.float32) + np.array([0.01, 0.025, 0.035], np.float32)
    # faint living footage of the CAD screen deep behind
    bg = render_shot(0, 2.0, 1.6, (0, 0))
    bg = np.asarray(Image.fromarray((bg * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(28))).astype(np.float32) / 255
    img = img + bg * 0.16 * ease(t / 1.2)
    img = blueprint_grid(img, t, 0.9 * (1 - ease((t - 1.55) / 0.4)))
    img = scanline(img, lerp(-100, H + 100, ease(t / 1.9)), 0.55 * (1 - ease((t - 1.7) / 0.3)))
    img = particles(img, t, 0.7)
    mask = kinetic_word("PRECISION", FONT_BOLD, 150, t, 0.35, (W / 2, H / 2), tracking=0.06,
                       stagger=0.05, dur=0.5, track_grow=0.06)
    # thin line under word drawing outwards
    ln = Image.new("L", (W, H), 0)
    p = ease_out((t - 0.55) / 0.7)
    ImageDraw.Draw(ln).line([(W / 2 - 330 * p, H / 2 + 105), (W / 2 + 330 * p, H / 2 + 105)], fill=255, width=3)
    img = composite(img, ln, CYAN, 0.9)
    img = composite(img, mask, (0.96, 0.98, 1.0), 1.0, sweep=lerp(-400, W + H * 0.35 + 400, ease((t - 0.9) / 0.8)))
    # punch through at the end
    p2 = max(0.0, (t - 1.75) / 0.25)
    if p2 > 0:
        sc = 1 + 2.5 * p2 ** 2
        pil = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
        w2, h2 = int(W * sc), int(H * sc)
        img = np.asarray(pil.resize((w2, h2), Image.BILINEAR).crop(((w2 - W) // 2, (h2 - H) // 2, (w2 - W) // 2 + W, (h2 - H) // 2 + H))).astype(np.float32) / 255
        img = zoom_blur(img, 0.3 * p2)
        img = img + 1.8 * p2 ** 3
    return img


def end_frame(t):
    u = t - 18.0
    src_t = lerp(END_BG_SRC[0], END_BG_SRC[1], u / 4.0)
    frame = sample(END_CLIP, src_t)
    s = lerp(1.25, 1.40, u / 4.0)
    q = quad(s, 0, 0, lerp(0.5, -0.5, u / 4), 0.0, 0.0)
    bg = Image.fromarray(frame).transform((W // 2, H // 2), Image.QUAD, [c for p in q for c in p], Image.BILINEAR)
    bg = bg.filter(ImageFilter.GaussianBlur(14)).resize((W, H), Image.BILINEAR)
    img = grade(np.asarray(bg).astype(np.float32) / 255)
    img = img * 0.32 + np.array([0.0, 0.02, 0.035], np.float32)
    img = blueprint_grid(img, u + 0.2, 0.25)
    img = particles(img, t, 1.0)
    cy = H / 2 + 40
    # emblem: precision ring drawing on
    em = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(em)
    pe = ease_out((u - 0.15) / 0.8)
    R, ec = 78, (W / 2, cy - 260)
    if pe > 0:
        d.arc([ec[0] - R, ec[1] - R, ec[0] + R, ec[1] + R], -90, -90 + 360 * pe, fill=255, width=4)
        d.arc([ec[0] - R + 18, ec[1] - R + 18, ec[0] + R - 18, ec[1] + R - 18], 90, 90 + 300 * pe, fill=150, width=2)
        for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            a0, a1 = R - 12, R + 22 * pe
            d.line([(ec[0] + dx * a0, ec[1] + dy * a0), (ec[0] + dx * a1, ec[1] + dy * a1)], fill=255, width=3)
        rr = 7 * ease_out((u - 0.6) / 0.3)
        d.ellipse([ec[0] - rr, ec[1] - rr, ec[0] + rr, ec[1] + rr], fill=255)
    img = composite(img, em, CYAN, 1.0)
    # line
    ln = Image.new("L", (W, H), 0)
    pl = ease_out((u - 0.1) / 0.6)
    ImageDraw.Draw(ln).line([(W / 2 - 360 * pl, cy + 20), (W / 2 + 360 * pl, cy + 20)], fill=255, width=2)
    img = composite(img, ln, CYAN, 0.8)
    m1 = kinetic_word("ORCHID", FONT_BOLD, 175, t, 18.2, (W / 2, cy - 75), tracking=0.10, stagger=0.06,
                      dur=0.55, track_grow=0.012)
    img = composite(img, m1, (0.97, 0.98, 1.0), 1.0, sweep=lerp(-500, W + H * 0.35 + 300, ease((u - 1.3) / 1.1)))
    m2 = kinetic_word("SPARE PARTS", FONT_MED, 50, t, 18.75, (W / 2, cy + 85), tracking=0.62, stagger=0.035,
                      dur=0.4, rise=-1.0, track_grow=0.01)
    img = composite(img, m2, CYAN * 1.05, 1.0)
    # flash in
    img = img + 2.5 * math.exp(-(u / 0.09) ** 2) + glow_soft(u)
    # fade out
    img = img * (1 - ease((u - 3.35) / 0.65))
    return img


def glow_soft(u):
    return 0.0


def render_frame(n):
    t = n / FPS
    if t < 2.0:
        img = intro_frame(t)
    elif t < 18.0:
        img, idx = shot_frame(t)
        img = particles(img, t, 0.8)
        hud_a = ease((t - 2.0) / 0.4) * (1 - ease((t - 17.6) / 0.4))
        img = hud(img, t, hud_a)
        if 10.5 <= t < 12.0:
            mk = kinetic_word("ENGINEERED", FONT_XB, 118, t, 10.6, (W / 2 - (t - 10.5) * 30, H * 0.27),
                              tracking=0.16, stagger=0.04, dur=0.4, t_out=11.62, out_dur=0.28, track_grow=0.03)
            img = composite(img, mk, (0.98, 0.99, 1.0), 0.92)
    else:
        img = end_frame(t)
    img = img * VIGNETTE
    gr = GRAIN[n % 6]
    gr = np.asarray(Image.fromarray(((gr * 0.18 + 0.5).clip(0, 1) * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)).astype(np.float32) / 255 - 0.5
    img = img + gr[..., None] * 0.07
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def worker(args):
    a, b, path = args
    load_all()
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                          "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "14",
                          "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
    for n in range(a, b):
        p.stdin.write(render_frame(n).tobytes())
        if n % 30 == 0:
            print("frame", n, flush=True)
    p.stdin.close()
    p.wait()
    return path


if __name__ == "__main__":
    os.makedirs(WORK, exist_ok=True)
    load_all()
    if len(sys.argv) > 4 and sys.argv[4] == "preview":
        for tt in [float(x) for x in sys.argv[5].split(",")]:
            Image.fromarray(render_frame(int(tt * FPS))).save(os.path.join(WORK, f"prev_{tt:05.2f}.jpg"), quality=88)
        sys.exit(0)
    nw = 4
    bounds = np.linspace(0, NF, nw + 1).astype(int)
    jobs = [(bounds[i], bounds[i + 1], os.path.join(WORK, f"chunk{i}.mp4")) for i in range(nw)]
    with Pool(nw) as pool:
        parts = pool.map(worker, jobs)
    lst = os.path.join(WORK, "chunks.txt")
    open(lst, "w").write("".join(f"file '{p}'\n" for p in parts))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", OUT], check=True)
    print("done", OUT)
