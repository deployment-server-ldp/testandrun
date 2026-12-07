"""Render picture for v4 RED (bright, red-theme revision of v4 Blueprint).  usage: python3 render_video.py FRAMES_DIR OUT.mp4 [--frames a,b]"""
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
SW, SH = 720, 1280
NSRC = 1272
NFRAMES = int(round(E.TOTAL * FPS))
RED = np.array(E.RED, np.float32)
PAPER = np.array(E.PAPER, np.float32)
WHITE = np.array([0.97, 0.98, 1.0], np.float32)
F_BRAND = "/usr/share/fonts/opentype/inter/InterDisplay-Black.otf"
F_THIN = "/usr/share/fonts/opentype/inter/InterDisplay-Light.otf"
F_SEMI = "/usr/share/fonts/opentype/inter/InterDisplay-SemiBold.otf"
F_LABEL = "/usr/share/fonts/opentype/inter/InterDisplay-BlackItalic.otf"
F_MONO = "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf"
F_MONO_B = "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-ExtraBold.ttf"
FRAMES_DIR = None
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def lerp(a, b, t):
    return a + (b - a) * t


def prog(t, a, b):
    return clamp((t - a) / (b - a))


def eo(t):
    t = clamp(t)
    return 1.0 if t >= 1 else 1 - 2 ** (-10 * t)


def eio(t):
    t = clamp(t)
    return 0.5 - 0.5 * math.cos(math.pi * t)


def eoc(t):
    t = clamp(t)
    return 1 - (1 - t) ** 3


def ei3(t):
    t = clamp(t)
    return t ** 3


# ------------------------------------------------------------ source / camera

@lru_cache(maxsize=40)
def load_src(i):
    i = int(max(0, min(NSRC - 1, i)))
    return np.asarray(Image.open(os.path.join(FRAMES_DIR, f"{i:05d}.png")).convert("RGB"))


def src_frame(t):
    return load_src(int(round(t * FPS))).astype(np.float32) / 255


def cam_matrix(cx, cy, z, r, yaw, pitch, dx=0.0, dy=0.0):
    s0 = W / SW
    T_src = np.array([[1, 0, -cx * SW], [0, 1, -cy * SH], [0, 0, 1]], np.float64)
    S = np.diag([s0 * z, s0 * z, 1.0])
    c, s = math.cos(math.radians(r)), math.sin(math.radians(r))
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    P = np.array([[1, 0, 0], [0, 1, 0], [yaw, pitch, 1]])
    T_out = np.array([[1, 0, W / 2 + dx], [0, 1, H / 2 + dy], [0, 0, 1]])
    return T_out @ P @ R @ S @ T_src


def covers(M):
    Mi = np.linalg.inv(M)
    for X, Y in ((0, 0), (W, 0), (0, H), (W, H)):
        p = Mi @ np.array([X, Y, 1.0])
        sx, sy = p[0] / p[2], p[1] / p[2]
        if sx < 0 or sy < 0 or sx > SW - 1 or sy > SH - 1:
            return False
    return True


def cam_at(cam, u):
    e = eio(u) * 0.6 + u * 0.4
    g = lambda k, d0: lerp(cam.get(k, (d0, d0))[0], cam.get(k, (d0, d0))[1], e)
    c = cam.get("c", (0.5, 0.5))
    return dict(cx=c[0], cy=c[1], z=g("z", 1.0), r=g("r", 0.0), yaw=g("yaw", 0.0), pitch=g("pitch", 0.0))


_fix = {}


def zoom_fix(i, cam):
    if i in _fix:
        return _fix[i]
    need = 1.0
    for u in np.linspace(-0.1, 1.1, 13):
        p = cam_at(cam, u)
        m = 1.0
        while not covers(cam_matrix(p["cx"], p["cy"], p["z"] * m, p["r"], p["yaw"], p["pitch"])) and m < 2.5:
            m *= 1.01
        need = max(need, m)
    _fix[i] = need * 1.03
    return _fix[i]


def warp(img, p, fix=1.0, extra_z=1.0, dx=0.0, dy=0.0):
    """Clean push-in: one LANCZOS resample straight from the source pixels (no rotation / perspective resampling)."""
    z = max(1.0, p["z"] * extra_z)
    cw, ch = SW / z, SH / z
    x0 = min(max(p["cx"] * SW - cw / 2 - dx / (W / SW) / z, 0), SW - cw)
    y0 = min(max(p["cy"] * SH - ch / 2 - dy / (H / SH) / z, 0), SH - ch)
    pil = Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8))
    out = pil.resize((W, H), Image.LANCZOS, box=(x0, y0, x0 + cw, y0 + ch))
    out = out.filter(ImageFilter.UnsharpMask(radius=1.3, percent=60, threshold=3))
    return np.asarray(out, np.float32) / 255.0


def punch(img, z):
    """Scale a rendered frame about its centre (used only inside fast transitions)."""
    if z <= 1.001:
        return img
    cw, ch = W / z, H / z
    pil = Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8))
    return np.asarray(pil.resize((W, H), Image.BICUBIC, box=((W - cw) / 2, (H - ch) / 2, (W + cw) / 2, (H + ch) / 2)), np.float32) / 255


def zoom_blur(img, z, s):
    acc = np.zeros_like(img)
    for k in range(5):
        acc += punch(img, z * (1 + s * k / 4))
    return acc / 5


# ------------------------------------------------------------ look: clean bright natural

_rad = np.sqrt(((XX - W / 2) / (W * 0.62)) ** 2 + ((YY - H / 2) / (H * 0.62)) ** 2)
VIGNETTE = np.clip(1.0 - 0.3 * np.clip(_rad - 0.4, 0, None) ** 1.6, 0.4, 1.0)[..., None].astype(np.float32)
del _rad
_rng = np.random.default_rng(12)
GRAIN = [_rng.standard_normal((H // 2, W // 2)).astype(np.float32) for _ in range(6)]


def grade(x):
    x = np.clip(x, 0, 1)
    # crisp, airy commercial look: lifted mids, clean whites, rich (not neon) machine green, warm tobacco
    x = x ** 0.97
    sm = x * x * (3 - 2 * x)
    x = x + (sm - x) * 0.32
    lum = x[..., 0:1] * 0.2126 + x[..., 1:2] * 0.7152 + x[..., 2:3] * 0.0722
    x = lum + (x - lum) * 1.08
    x = x + (1 - lum) ** 3 * np.array([-0.01, 0.0, 0.025], np.float32)   # cool clean shadows
    x = x * np.array([1.0, 0.995, 0.985], np.float32)
    x = np.clip(x, 0, 1)
    x = np.minimum(x, 0.965 + (x - 0.965) * 0.4)  # highlight shoulder
    s = Image.fromarray((x * 255).astype(np.uint8)).resize((W // 4, H // 4), Image.BILINEAR)
    sa = np.asarray(s, np.float32) / 255.0
    hi = np.clip((sa.mean(2, keepdims=True) - 0.78) / 0.22, 0, 1) * sa
    hb = Image.fromarray((hi * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(10)).resize((W, H), Image.BILINEAR)
    x = x + np.asarray(hb, np.float32) / 255.0 * 0.12
    return np.clip(x * VIGNETTE, 0, 1)


def add_grain(img, fi):
    g = np.roll(GRAIN[fi % 6], (fi * 29) % (H // 2), axis=0)
    g = np.asarray(Image.fromarray(g).resize((W, H), Image.BILINEAR))[..., None]
    return img


def blur(img, r):
    if r < 0.3:
        return img
    p = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    return np.asarray(p.filter(ImageFilter.GaussianBlur(r)), np.float32) / 255.0


# ------------------------------------------------------------ red-ink line art (bright)

def edges(img):
    g = img.mean(2)
    small = Image.fromarray((g * 255).astype(np.uint8)).resize((W // 2, H // 2), Image.BILINEAR)
    small = small.filter(ImageFilter.GaussianBlur(1.0))
    a = np.asarray(small, np.float32) / 255
    gx = np.zeros_like(a)
    gy = np.zeros_like(a)
    gx[:, 1:-1] = a[:, 2:] - a[:, :-2]
    gy[1:-1] = a[2:] - a[:-2]
    mag = np.clip((np.sqrt(gx ** 2 + gy ** 2) - 0.035) / 0.12, 0, 1)
    e = Image.fromarray((mag * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)
    core = np.asarray(e, np.float32)[..., None] / 255
    soft = np.asarray(e.filter(ImageFilter.GaussianBlur(3)), np.float32)[..., None] / 255
    return core, soft


def redline_of(img):
    """Footage as a red-ink technical drawing on warm white paper."""
    core, soft = edges(blur(img, 1.6))
    paper = PAPER * (0.97 + 0.03 * img.mean(2, keepdims=True))
    out = paper * (1 - soft * 0.35) + RED * soft * 0.35
    out = out * (1 - core) + RED * core
    return np.clip(out, 0, 1)


# ------------------------------------------------------------ text

@lru_cache(maxsize=16)
def font(path, size):
    return ImageFont.truetype(path, size)


def comp(img, a, col):
    return img * (1 - a) + col * a


GLYPHS = "ABCDEFGHJKLMNPRSTUVWXYZ0123456789#/%+<>"


def scramble(text, q, seed):
    rng = np.random.default_rng(seed)
    out = []
    n = len(text)
    for i, ch in enumerate(text):
        if ch == " ":
            out.append(" ")
            continue
        st = 0.7 * i / n
        if q >= st + 0.3:
            out.append(ch)
        elif q >= st:
            out.append(GLYPHS[int(rng.integers(len(GLYPHS)))])
        else:
            out.append(" ")
    return "".join(out)


def text_alpha(text, path, size, x, yb, tracking=0, anchor="ls"):
    L = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(L)
    f = font(path, size)
    if tracking == 0:
        d.text((x, yb), text, font=f, fill=255, anchor=anchor)
        w = f.getlength(text)
    else:
        adv = [f.getlength(c) for c in text]
        w = sum(adv) + tracking * (len(text) - 1)
        cx = x - w / 2 if anchor[0] == "m" else x
        for c, a in zip(text, adv):
            d.text((cx, yb), c, font=f, fill=255, anchor="l" + anchor[1])
            cx += a + tracking
    return np.asarray(L, np.float32)[..., None] / 255, w


def soft_shadow(a, r=10):
    return np.asarray(Image.fromarray((a[..., 0] * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(r)), np.float32)[..., None] / 255


def step_label(img, g):
    """Kinetic step tag: slanted crimson bar shoots in, big white Black Italic word rises letter-by-letter inside it,
    a small white index tab ("01") sits on its top-left; exit: text drops, bar retracts to the right."""
    for n, (b0, b1, text, _) in enumerate(E.LABELS):
        t0, t1 = b0 * E.BEAT + 0.25, b1 * E.BEAT - 0.3
        if not (t0 <= g < t1 + 0.45):
            continue
        t = g - t0
        size = 78 if len(text) <= 13 else 68
        f = font(F_LABEL, size)
        tw = f.getlength(text)
        x0, yb = 78, int(H * 0.835)
        pad = 34
        bw = tw + 2 * pad + 30
        top, bot = yb - size * 0.73 - 26, yb + 26
        slant = (bot - top) * 0.21
        q_in = eoc(prog(t, 0.0, 0.42))
        q_out = ei3(prog(g, t1, t1 + 0.4))
        xa = x0 + bw * q_out
        xb = x0 + bw * q_in
        bar = np.zeros((H, W, 1), np.float32)
        if xb > xa + 1:
            sh = (YY[..., None] - top) / (bot - top)  # slanted (parallelogram) edges
            xs = XX[..., None] + slant * (1 - sh)
            bar = ((YY[..., None] >= top) & (YY[..., None] < bot) & (xs >= xa) & (xs < xb)).astype(np.float32)
            bar = np.asarray(Image.fromarray((bar[..., 0] * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.7)),
                             np.float32)[..., None] / 255
        img = img * (1 - soft_shadow(bar, 16) * 0.3)
        img = comp(img, bar, RED)
        # letters rise inside the bar, staggered; drop out on exit
        L = Image.new("L", (W, H), 0)
        d = ImageDraw.Draw(L)
        cx = x0 + pad + slant * 0.5
        for k, c in enumerate(text):
            rq = eoc(prog(t, 0.18 + 0.028 * k, 0.5 + 0.028 * k))
            oq = ei3(prog(g, t1 - 0.12 + 0.012 * k, t1 + 0.2 + 0.012 * k))
            dy = (1 - rq) * size * 0.9 + oq * size * 0.9
            d.text((cx, yb + dy), c, font=f, fill=255, anchor="ls")
            cx += f.getlength(c)
        ta = np.asarray(L, np.float32)[..., None] / 255 * bar
        img = comp(img, ta, PAPER)
        # index tab: small white plate with red number above the bar's left end
        tq = eo(prog(t, 0.3, 0.6)) * (1 - q_out)
        if tq > 0:
            
            num = f"{n + 1:02d}"
            tab = np.zeros((H, W, 1), np.float32)
            tx0, ty1 = int(x0 + slant + 4), int(top - 8)
            tab[ty1 - 54:ty1, tx0:tx0 + int(104 * tq)] = 1
            img = img * (1 - soft_shadow(tab, 10) * 0.25)
            img = comp(img, tab * 0.97, PAPER)
            na, _ = text_alpha(num, F_BRAND, 36, tx0 + 52, ty1 - 13, tracking=3, anchor="ms")
            img = comp(img, na * tab, RED)
            # thin red tick line from tab to the right
            tick = np.zeros((H, W, 1), np.float32)
            lx = tx0 + 118
            tick[ty1 - 29:ty1 - 25, lx:lx + int(160 * tq)] = 1
            img = comp(img, tick * 0.9, PAPER)
    return img


# ------------------------------------------------------------ brand: intro + end logo

def brand_band(img, t_in, t_lock, t_out, g, yc, big=128, sub_seed=0):
    """Crimson band wipes in, white Black-weight brand rises inside it, KARACHI decodes under it."""
    if g < t_in or (t_out is not None and g > t_out + 0.5):
        return img
    q_in = eo(prog(g, t_in, t_in + 0.45))
    q_out = ei3(prog(g, t_out, t_out + 0.45)) if t_out is not None else 0.0
    bh = big * 2 + 150
    y0, y1 = int(yc - bh / 2), int(yc + bh / 2)
    x_a = W * q_out
    x_b = W * q_in
    band = np.zeros((H, W, 1), np.float32)
    if x_b > x_a:
        band[y0:y1, int(x_a):int(x_b)] = 1
    hit = math.exp(-max(0, g - t_lock) * 5) if g >= t_lock else 0
    img = img * (1 - soft_shadow(band, 22) * 0.35)
    img = comp(img, band * 0.95, RED + (1 - RED) * hit * 0.25)
    f = font(F_BRAND, big)
    L = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(L)
    for k, (word, yb) in enumerate((("GENERAL", yc - 20), ("TOBACCO", yc - 20 + big * 1.02))):
        rq = eoc(prog(g, t_in + 0.25 + 0.12 * k, t_lock + 0.05 * k))
        d.text((W / 2, yb + (1 - rq) * big * 1.1), word, font=f, fill=int(255 * min(1, rq * 1.5)), anchor="ms")
    ta = np.asarray(L, np.float32)[..., None] / 255
    ta = ta * band  # masked by the band
    img = comp(img, ta, PAPER)
    ka, _ = text_alpha("KARACHI", F_SEMI, 38, W / 2, y1 - 26 + 14 * (1 - eo(prog(g, t_lock + 0.1, t_lock + 0.6))),
                       tracking=int(lerp(40, 20, eo(prog(g, t_lock + 0.1, t_lock + 0.8)))), anchor="ms")
    img = comp(img, ka * band * 0.95 * eo(prog(g, t_lock + 0.1, t_lock + 0.5)), PAPER)
    # white rule under the brand
    rule = np.zeros((H, W, 1), np.float32)
    rw = 230 * eo(prog(g, t_lock, t_lock + 0.4))
    yr = int(yc - 20 + big * 1.02 + 30)
    rule[yr:yr + 4, int(W / 2 - rw):int(W / 2 + rw)] = 1
    img = comp(img, rule * band, PAPER)
    return img


# ------------------------------------------------------------ shots

def src_time(sh, tl):
    return min(sh["s"] + clamp(tl / sh["d"], 0, 1.0) * (sh["e"] - sh["s"]), sh["e"] - 1.0 / FPS)


def footage(sh, tl, extra_z=1.0, dx=0.0, dy=0.0):
    u = tl / sh["d"]
    p = cam_at(sh["cam"], clamp(u, -0.1, 1.1))
    t = min(max(src_time(sh, tl), 0), (NSRC - 1) / FPS)
    return grade(warp(src_frame(t), p, 1.0, extra_z, dx, dy))


def core(idx, tl):
    return footage(E.SHOTS[idx], tl)


# ------------------------------------------------------------ transitions (all bright)

TDUR = {"zoom": 10, "scan": 12, "slide": 11, "sweep": 12}
PRE = 7


def transition(kind, A, B, k):
    n = TDUR[kind]
    q = prog(k, 0, n)
    if kind == "zoom":
        if q < 0.5:
            u = eio(q * 2)
            out = zoom_blur(A, 1 + 0.35 * u, 0.06 * u)
        else:
            u = eio((q - 0.5) * 2)
            out = zoom_blur(B, 1.3 - 0.3 * u, 0.06 * (1 - u))
        light = math.exp(-((q - 0.5) / 0.16) ** 2)
        return np.clip(out + light * 0.16, 0, 1)
    if kind == "scan":
        sy = lerp(-20, H + 20, eio(q))
        m = (YY < sy)[..., None].astype(np.float32)
        out = A * (1 - m) + B * m
        band = np.exp(-((YY - sy) / 5.0) ** 2)[..., None]
        glow = np.exp(-((YY - sy) / 60.0) ** 2)[..., None]
        out = comp(out, band, RED)
        return np.clip(out + glow * 0.15, 0, 1)
    if kind == "slide":
        e = eio(q)
        off = int((1 - e) * H)
        out = A.copy()
        half = W // 2
        if off < H:
            out[: H - off, :half] = B[off:, :half]
            out[off:, half:] = B[: H - off, half:]
        seam = np.zeros((H, W, 1), np.float32)
        seam[:, half - 3:half + 3] = 1 - q
        return comp(out, seam, RED)
    if kind == "sweep":
        pos = lerp(-0.35, 1.4, eio(q)) * (W + 0.5 * H)
        s = XX + 0.5 * YY
        m = np.clip((pos - s) / 30 + 0.5, 0, 1)[..., None]
        out = A * (1 - m) + B * m
        red_band = np.clip(1 - np.abs(s - pos + 40) / 36, 0, 1)[..., None]
        white = np.exp(-((s - pos + 110) / 50.0) ** 2)[..., None]
        out = np.clip(out + white * 0.6, 0, 1)
        return comp(out, red_band, RED)
    return B


def pre_redline(img, k_out):
    e = eio(1 - k_out / PRE)
    return np.clip(img * (1 - e) + redline_of(img) * e, 0, 1)


# ------------------------------------------------------------ frame

def render_frame(fi):
    t = (fi + 0.5) / FPS
    idx = max(i for i, s in enumerate(E.SHOTS) if s["t0"] <= t)
    sh = E.SHOTS[idx]
    tl = t - sh["t0"]
    k = tl * FPS
    img = core(idx, tl)
    nxt = E.SHOTS[idx + 1] if idx + 1 < len(E.SHOTS) else None
    k_out = (sh["d"] - tl) * FPS
    tin = sh["tin"]
    if tin and k < TDUR[tin] + 1:
        prev = E.SHOTS[idx - 1]
        img = transition(tin, core(idx - 1, prev["d"] + tl), img, k)
    # intro brand over the opening shot, end logo over the quality-check shot
    img = brand_band(img, 0.15, E.TITLE_LOCK, E.TITLE_LOCK + 1.6, t, H * 0.45)
    img = brand_band(img, E.LOGO_IN, E.LOGO_HIT, None, t, H * 0.24, big=118, sub_seed=7)
    img = step_label(img, t)
    # end: fade to warm white, not black
    img = comp(img, np.full((H, W, 1), eio(prog(t, E.TOTAL - 0.7, E.TOTAL - 0.03)), np.float32), PAPER)
    img = add_grain(img, fi)
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8).tobytes()


def init(fd):
    global FRAMES_DIR
    FRAMES_DIR = fd


def main():
    fd, out = sys.argv[1], sys.argv[2]
    if "--frames" in sys.argv:
        init(fd)
        for f in [int(x) for x in sys.argv[sys.argv.index("--frames") + 1].split(",")]:
            Image.frombytes("RGB", (W, H), render_frame(f)).save(f"{out}_{f:04d}.jpg", quality=90)
        return
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-tune", "film", "-profile:v", "high",
                           "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    with Pool(4, initializer=init, initargs=(fd,)) as pool:
        for n, buf in enumerate(pool.imap(render_frame, range(NFRAMES), chunksize=2)):
            ff.stdin.write(buf)
            if n % 60 == 0:
                print(f"frame {n}/{NFRAMES}", flush=True)
    ff.stdin.close()
    ff.wait()


if __name__ == "__main__":
    main()
