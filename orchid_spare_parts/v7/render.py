#!/usr/bin/env python3
"""Orchid Spare Parts - spot #6 "Orbit" (infeed drum, big / king size).

The drum is the motif: process words wrap around a virtual 3D drum and rotate into
view inside a tilted red orbit ring; transitions are flute slats that flip like the
drum's grooves, a cylinder roll, a rotational spin and a zoom push, all cut on a
104 BPM percussive score. Original colour tone is kept. Human shots are cut out and
the finished-part shots are cropped below the background people.
usage: render.py SOURCE.mp4 WORKDIR OUT_SILENT.mp4 LOGO_DIR [preview t,..]
"""
import math, os, subprocess, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SRC, WORK, OUT, LOGO = sys.argv[1:5]
W, H, FPS = 1080, 1920, 30
SW, SH = 720, 1280
BEAT = 60 / 104
RED = np.array([196, 22, 28], np.float32) / 255
WHITE = np.array([0.97, 0.97, 0.96], np.float32)
F_BIG = "/usr/share/fonts/opentype/inter/InterDisplay-Black.otf"

C = dict
# (beats, src_a, src_b, transition_in, word, camera)
SHOT_LIST = [
    (4, 0.20, 2.50, "open", "TURNING", C(s=(1.25, 1.40), cx=(-20, 10), cy=(0, -20), r=(-1.0, 0.5), k=(0.03, 0.0))),
    (3, 3.00, 4.70, "slats", "BORING", C(s=(1.30, 1.42), cx=(10, -10), cy=(-40, -20), r=(0.8, -0.4), kx=(0.03, 0.0))),
    (4, 12.20, 14.60, "spin", "GROOVING", C(s=(1.20, 1.34), cx=(0, 20), cy=(40, 60), r=(-0.8, 0.6), k=(-0.03, 0.0))),
    (2, 14.80, 16.60, "zoom", None, C(s=(1.55, 1.70), cx=(0, -20), cy=(80, 90), r=(1.0, -0.4))),
    (4, 17.00, 19.40, "roll", "FLUTE MILLING", C(s=(1.20, 1.34), cx=(-20, 0), cy=(60, 40), r=(-0.6, 0.5), kx=(0.03, -0.01))),
    (2, 20.00, 21.40, "zoom", None, C(s=(1.30, 1.45), cx=(0, 0), cy=(0, -20), r=(1.0, -0.4), k=(0.02, 0.0))),
    (4, 22.30, 26.90, "spin", None, C(s=(1.15, 1.30), cx=(10, -10), cy=(100, 110), r=(-0.8, 0.6), k=(0.03, -0.01))),
    (2, 27.50, 29.40, "slats", None, C(s=(1.35, 1.48), cx=(-60, -50), cy=(160, 150), r=(0.8, -0.4))),
    (2, 29.60, 31.60, "zoom", None, C(s=(1.20, 1.32), cx=(-20, -30), cy=(100, 90), r=(-0.6, 0.4), kx=(0.02, 0.0))),
    (4, 33.00, 35.60, "roll", "FINISHED", C(s=(1.50, 1.62), cx=(-10, 10), cy=(170, 180), r=(-1.2, 0.5), k=(0.03, 0.0))),
    (3, 35.80, 38.60, "slats", None, C(s=(1.55, 1.68), cx=(40, 70), cy=(170, 180), r=(1.0, -0.4), kx=(0.02, 0.0))),
]
CLEAN_TOP = {9, 10}  # finished-part shots: darken the top band (background)
END_BEATS = 8
SHOTS, t = [], 0.0
for beats, a, b, tr, word, cam in SHOT_LIST:
    SHOTS.append(dict(t=(t, t + beats * BEAT), src=(a, b), tr=tr, word=word, cam=cam))
    t += beats * BEAT
END_T = t
DUR = END_T + END_BEATS * BEAT
NF = int(round(DUR * FPS))
HITS = [s["t"][0] for s in SHOTS if s["word"]][1:] + [END_T]


def clamp(x, a=0.0, b=1.0): return min(max(x, a), b)
def ease(x): x = clamp(x); return x * x * (3 - 2 * x)
def ease_out(x, p=3): return 1 - (1 - clamp(x)) ** p
def ease_in(x, p=3): return clamp(x) ** p
def ease_io(x): x = clamp(x); return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2
def lerp(a, b, x): return a + (b - a) * x
def to_pil(a): return Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))
def to_np(im): return np.asarray(im).astype(np.float32) / 255


def decode(a, b, name):
    path = os.path.join(WORK, name + ".npy")
    if not os.path.exists(path):
        start = max(a - 0.05, 0)
        cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{b - start + 0.05:.3f}", "-i", SRC,
               "-vf", f"fps={FPS},scale={SW}:{SH}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        raw = subprocess.run(cmd, check=True, stdout=subprocess.PIPE).stdout
        np.save(path, np.frombuffer(raw, np.uint8).reshape(-1, SH, SW, 3))
        open(path + ".start", "w").write(str(start))
    return np.load(path, mmap_mode="r"), float(open(path + ".start").read())


CLIPS = []


def load_all():
    CLIPS.clear()
    for i, s in enumerate(SHOTS):
        CLIPS.append(decode(*s["src"], f"s{i:02d}"))


def sample(i, src_t):
    arr, start = CLIPS[i]
    a, b = SHOTS[i]["src"]
    src_t = min(max(src_t, a), b)
    f = min(max((src_t - start) * FPS, 0), len(arr) - 1.001)
    i0 = int(f); w = f - i0
    if w < 0.1: return np.asarray(arr[i0])
    if w > 0.9: return np.asarray(arr[i0 + 1])
    return (arr[i0] * (1 - w) + arr[i0 + 1] * w).astype(np.uint8)


def quad(s, cx, cy, r, k, kx):
    for _ in range(60):
        hw, hh = SW / 2 / s, SH / 2 / s
        pts = [(-hw * (1 + k), -hh * (1 + kx)), (-hw * (1 - k), hh * (1 + kx)),
               (hw * (1 - k), hh * (1 - kx)), (hw * (1 + k), -hh * (1 - kx))]
        c, si = math.cos(math.radians(r)), math.sin(math.radians(r))
        out = [(SW / 2 + cx + x * c - y * si, SH / 2 + cy + x * si + y * c) for x, y in pts]
        if all(1 <= x <= SW - 1 and 1 <= y <= SH - 1 for x, y in out): return out
        s *= 1.015
    return out


def shake(t):
    dx = dy = 0.0
    for ti in HITS:
        d = t - ti
        if 0 <= d < 0.4:
            a = math.exp(-d * 10); dx += a * 5 * math.sin(d * 80); dy += a * 7 * math.sin(d * 63 + 1)
    return dx, dy


yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
RAD = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 * 0.8 + ((yy - H / 2) / (H / 2)) ** 2)
VIGN = (1 - 0.42 * np.clip(RAD - 0.45, 0, 1) ** 1.5)[..., None].astype(np.float32)
TOPDARK = (1 - 0.72 * np.clip((0.30 - yy / H) / 0.22, 0, 1) ** 1.2)[..., None].astype(np.float32)


def frame_for(i, t):
    sh = SHOTS[i]; t0, t1 = sh["t"]
    u = (t - t0) / (t1 - t0)
    a, b = sh["src"]
    frame = sample(i, a + (b - a) * u)
    e = ease(u) * 0.5 + u * 0.5
    cam = sh["cam"]
    g = {k: lerp(*cam.get(k, (0, 0)), e) for k in ("cx", "cy", "r", "k", "kx")}
    dx, dy = shake(t)
    q = quad(lerp(*cam["s"], e), g["cx"] + dx, g["cy"] + dy, g["r"], g["k"], g["kx"])
    im = Image.fromarray(frame).transform((W, H), Image.QUAD, [c for p in q for c in p], Image.BICUBIC)
    img = to_np(im)
    if i in CLEAN_TOP: img = img * TOPDARK
    return img


# ----------------------------------------------------------------- transitions (no flash, no whoosh)
TW = {"slats": 0.30, "spin": 0.24, "zoom": 0.24, "roll": 0.30, "open": 0.0}


def footage(t):
    idx = max(i for i, s in enumerate(SHOTS) if s["t"][0] <= t + 1e-6)
    t0, t1 = SHOTS[idx]["t"]
    d = t - t0
    if idx + 1 < len(SHOTS):
        tr = SHOTS[idx + 1]["tr"]; h = TW[tr]
        if h and t > t1 - h:
            return trans(tr, idx, idx + 1, t, (t - (t1 - h)) / (2 * h))
    tr = SHOTS[idx]["tr"]; h = TW[tr]
    if h and d < h and idx > 0:
        return trans(tr, idx - 1, idx, t, (d + h) / (2 * h))
    img = frame_for(idx, t)
    if tr == "open": img = img * ease(d / 0.35)
    return img


def rotzoom(img, ang, s, cx=W / 2, cy=H / 2):
    """rotate (deg) and scale an output-size frame about (cx, cy)"""
    c, si = math.cos(math.radians(ang)) / s, math.sin(math.radians(ang)) / s
    return to_np(to_pil(img).transform((W, H), Image.AFFINE,
                                       (c, -si, cx - c * cx + si * cy, si, c, cy - si * cx - c * cy), Image.BILINEAR))


def trans(tr, a, b, t, p):
    p = clamp(p)
    if tr == "slats":  # vertical flute slats flip one after another (left -> right)
        A, B = to_pil(frame_for(a, t)), to_pil(frame_for(b, t))
        n = 9; sw = W / n
        out = Image.new("RGB", (W, H), (6, 6, 7))
        sh_ = np.ones((1, W, 1), np.float32)
        for j in range(n):
            q = ease_io((p - j / n * 0.45) / 0.55)
            x0, x1 = int(round(j * sw)), int(round((j + 1) * sw))
            src = A if q < 0.5 else B
            sc = abs(math.cos(math.pi * q))
            w2 = max(1, int((x1 - x0) * sc))
            strip = src.crop((x0, 0, x1, H)).resize((w2, H), Image.BILINEAR)
            out.paste(strip, (x0 + ((x1 - x0) - w2) // 2, 0))
            sh_[0, x0:x1, 0] = 0.45 + 0.55 * sc
        o = to_np(out) * sh_
        return o
    if tr == "spin":  # rotational whip with 3-sample motion blur
        acc = np.zeros((H, W, 3), np.float32)
        for dtau in (-0.035, 0.0, 0.035):
            pp = clamp(p + dtau)
            if pp < 0.5:
                e = ease_in(pp * 2, 2.5); img = rotzoom(frame_for(a, t), 28 * e, 1 + 0.45 * e)
            else:
                e = 1 - ease_out((pp - 0.5) * 2, 2.5); img = rotzoom(frame_for(b, t), -28 * e, 1 + 0.45 * e)
            acc += img
        return acc / 3
    if tr == "zoom":  # push through A into B, radial zoom blur
        w = ease((p - 0.4) / 0.2)
        acc = np.zeros((H, W, 3), np.float32)
        A = frame_for(a, t) if w < 1 else None
        B = frame_for(b, t) if w > 0 else None
        for k in (0.0, 0.5, 1.0):
            pa = ease_in(p, 2.2) * (0.6 + 0.06 * k)
            pb = (1 - ease_out(p, 2.2)) * (0.3 + 0.04 * k)
            img = 0
            if A is not None: img = img + rotzoom(A, 0, 1 + pa) * (1 - w)
            if B is not None: img = img + rotzoom(B, 0, 1 + pb) * w
            acc += img
        return acc / 3
    if tr == "roll":  # drum roll: A rotates up and away, B rotates in from below on a cylinder
        A, B = frame_for(a, t), frame_for(b, t)
        S = np.concatenate([A, B], 0)
        o = ease_io(p); bend = math.sin(math.pi * p)
        ys = np.arange(H, dtype=np.float32)
        ph = (ys / H - 0.5) * 1.3
        warped = (0.5 + 0.5 * np.sin(ph) / math.sin(0.65)) * H
        vel = 3 * (1 - abs(2 * p - 1)) ** 2  # ease_io speed profile (approx)
        acc = 0; seam = 0
        ks = np.linspace(-1, 1, 6) * 0.018 * vel
        for k in ks:
            rows = np.clip(o * H + k * H + lerp(ys, warped, bend), 0, 2 * H - 1)
            acc = acc + S[rows.astype(np.int32)]
            seam = seam + np.exp(-((rows - H) / 70) ** 2)
        shade = lerp(1.0, 0.55 + 0.45 * np.cos(ph * 1.6), bend) * (1 - 0.8 * seam / len(ks))
        return acc / len(ks) * shade[:, None, None]
    return frame_for(b, t)


# ----------------------------------------------------------------- drum text: letters on a rotating cylinder + orbit ring
_fonts, _chars = {}, {}


def font(p, s):
    if (p, s) not in _fonts: _fonts[(p, s)] = ImageFont.truetype(p, s)
    return _fonts[(p, s)]


def word_layout(word):
    if word not in _chars:
        size = 190
        for _ in range(30):
            f = font(F_BIG, size)
            trk = size * 0.05
            widths = [f.getlength(c) for c in word]
            total = sum(widths) + trk * (len(word) - 1)
            R = total / 1.55
            if 2 * R * math.sin(1.55 / 2) <= W * 0.86: break
            size -= 6
        asc, desc = f.getmetrics()
        glyphs, x = [], -total / 2
        for c, wd in zip(word, widths):
            im = None
            if c != " ":
                im = Image.new("L", (int(wd + 4), asc + desc), 0)
                ImageDraw.Draw(im).text((2, 0), c, font=f, fill=255)
            glyphs.append((im, x + wd / 2))
            x += wd + trk
        l, tp, r, bt = f.getbbox("H")
        _chars[word] = dict(glyphs=glyphs, R=R, h=asc + desc, cap=(tp, bt))
    return _chars[word]


TXT_Y = int(H * 0.70)


def drum_text(img, t, t0, t1, word):
    d = t - t0
    hold = min(2.3, t1 - t0 - 0.45)
    if d < 0 or d > hold + 0.5: return img
    L = word_layout(word)
    R = L["R"]
    phi_in = 2.0 * (1 - ease_out(d / 0.95, 3))
    phi_out = -2.0 * ease_in((d - hold) / 0.45, 2)
    phi = phi_in + phi_out
    vis = ease_out(d / 0.3) * (1 - ease((d - hold - 0.25) / 0.2))
    A = Image.new("L", (W, H), 0); Sm = Image.new("L", (W, H), 0)
    tp, bt = L["cap"]
    y0 = TXT_Y - (tp + bt) // 2
    for im, xc in L["glyphs"]:
        if im is None: continue
        ang = xc / R + phi
        c = math.cos(ang)
        if c < 0.04: continue
        w2 = max(1, int(im.width * c))
        g = im.resize((w2, im.height), Image.BILINEAR)
        x = W / 2 + R * math.sin(ang) - w2 / 2
        alpha = clamp(c * 1.6) * vis
        A.paste(Image.eval(g, lambda v, a_=alpha: int(v * a_)), (int(x), y0), g)
        Sm.paste(Image.new("L", g.size, int(255 * (0.5 + 0.5 * c))), (int(x), y0), g)
    a = to_np(A)[..., None]; s = to_np(Sm)[..., None]
    # readability band + soft shadow
    band = np.exp(-((np.arange(H, dtype=np.float32) - TXT_Y) / 230) ** 2)[:, None, None]
    img = img * (1 - 0.38 * band * vis)
    sh = to_np(A.resize((W // 4, H // 4)).filter(ImageFilter.GaussianBlur(5)).resize((W, H)))[..., None]
    img = img * (1 - 0.6 * np.clip(sh * 1.8, 0, 1))
    # orbit ring: tilted ellipse around the word, back half behind the letters, front half over them
    rx, ry = R * 1.2, 125
    cy_ = TXT_Y + 6
    sweep = 330 * ease_out(d / 1.0, 3)
    start = 120 + 140 * d
    back = Image.new("L", (W, H), 0); front = Image.new("L", (W, H), 0)
    db, df = ImageDraw.Draw(back), ImageDraw.Draw(front)
    step = 6
    th = 0.0
    while th < sweep:
        a0 = start + th; a1 = a0 + min(step, sweep - th) + 0.5
        dr = df if (a0 + step / 2) % 360 < 180 else db
        dr.arc([W / 2 - rx, cy_ - ry, W / 2 + rx, cy_ + ry], a0, a1, fill=255, width=6 if dr is df else 3)
        th += step
    if sweep > 5:  # bright satellite dot at the head of the orbit
        ah = math.radians(start + sweep)
        hx, hy = W / 2 + rx * math.cos(ah), cy_ + ry * math.sin(ah)
        (df if (start + sweep) % 360 < 180 else db).ellipse([hx - 9, hy - 9, hx + 9, hy + 9], fill=255)
    rv = vis * (1 - ease((d - hold) / 0.3))
    bk = to_np(back)[..., None] * rv * 0.75
    img = img * (1 - bk) + RED * bk
    img = img * (1 - a) + a * WHITE * s
    fr = to_np(front)[..., None] * rv
    img = img * (1 - fr) + RED * 1.1 * fr
    return img


WORDS = []
for i, s in enumerate(SHOTS):
    if s["word"]:
        nxt = [o["t"][0] for o in SHOTS[i + 1:] if o["word"]]
        WORDS.append((s["t"][0] + 0.08, (nxt[0] if nxt else END_T), s["word"]))


# ----------------------------------------------------------------- end card: slat-flip logo over the finished drum
_logo = {}


def logo():
    if not _logo:
        for n in ("bar", "orchid", "spare"):
            _logo[n] = np.asarray(Image.open(os.path.join(LOGO, n + ".png"))).astype(np.float32) / 255
    return _logo


def end_frame(t):
    u = t - END_T
    last = len(SHOTS) - 1
    a, b = SHOTS[last]["src"]
    fr = sample(last, lerp(b - 0.6, b, clamp(u / 4.6)))
    q = quad(lerp(1.68, 1.85, clamp(u / 4.6)), 70, 180, lerp(-0.4, 0.5, clamp(u / 4.6)), 0.02, 0)
    im = Image.fromarray(fr).transform((W, H), Image.QUAD, [c for pt in q for c in pt], Image.BICUBIC)
    bl = ease_io(u / 0.9)
    small = im.resize((W // 6, H // 6), Image.BILINEAR).filter(ImageFilter.GaussianBlur(lerp(0.01, 6, bl)))
    foot = to_np(im) * (1 - bl) + to_np(small.resize((W, H), Image.BILINEAR)) * bl
    foot = foot * TOPDARK * lerp(1.0, 0.22, bl)
    L = logo()
    lh, lw = L["bar"].shape
    sc = lerp(1.0, 1.035, ease(u / 4.6)) * 1.08
    tw_, th_ = min(int(lw * sc), W - 40), int(lh * sc)
    ox, oy = (W - tw_) // 2, int(H * 0.47) - th_ // 2

    def up(a_):
        return to_np(to_pil(a_).resize((tw_, th_), Image.LANCZOS))[..., None]
    mt = np.clip(up(L["orchid"]) + up(L["spare"]), 0, 1)
    mb = up(L["bar"])
    # letters flip in slat by slat (like the drum's flutes turning to face camera)
    n = 16; sw = tw_ / n
    flip = np.zeros((th_, tw_, 1), np.float32)
    shade = np.ones((1, tw_, 1), np.float32)
    mtp = to_pil(mt[..., 0])
    flipped = Image.new("L", (tw_, th_), 0)
    for j in range(n):
        q = ease_out((u - 0.55 - j * 0.045) / 0.4, 2)
        if q <= 0: continue
        x0, x1 = int(round(j * sw)), int(round((j + 1) * sw))
        w2 = max(1, int((x1 - x0) * q))
        flipped.paste(mtp.crop((x0, 0, x1, th_)).resize((w2, th_), Image.BILINEAR), (x0 + ((x1 - x0) - w2) // 2, 0))
        shade[0, x0:x1, 0] = 0.4 + 0.6 * q
    flip = to_np(flipped)[..., None]
    img = foot
    reg = img[oy:oy + th_, ox:ox + tw_]
    xs = np.arange(tw_, dtype=np.float32)[None, :, None]
    gx = xs + np.arange(th_, dtype=np.float32)[:, None, None] * 0.6
    gl = np.exp(-((gx - lerp(-200, tw_ + 200, ease((u - 2.3) / 0.9))) / 45) ** 2) * 0.35
    reg = reg * (1 - flip) + flip * (WHITE * shade + gl)
    pb = ease_out((u - 1.25) / 0.5, 4)
    bx = np.where((mb[..., 0] > 0.05).any(0))[0]
    bm = mb.copy()
    if len(bx):
        bm[:, int(bx[0] + (bx[-1] - bx[0] + 2) * pb):] = 0
    reg = reg * (1 - bm) + (RED + gl * 0.5) * bm
    img[oy:oy + th_, ox:ox + tw_] = reg
    # orbit ring closes around the logo
    ring = Image.new("L", (W, H), 0)
    ext = 360 * ease_out((u - 1.0) / 1.2, 3)
    if ext > 1:
        rx, ry = W * 0.47, 58
        st = 100 + 30 * u
        ImageDraw.Draw(ring).arc([W / 2 - rx, oy + th_ * 0.55 - ry + 130, W / 2 + rx, oy + th_ * 0.55 + ry + 130], st, st + ext, fill=255, width=3)
    rg = to_np(ring)[..., None] * 0.8
    img = img * (1 - rg) + RED * rg
    return img * (1 - ease((u - (END_BEATS * BEAT - 0.5)) / 0.5))


# ----------------------------------------------------------------- assembly
def render_frame(n):
    t = n / FPS
    if t < END_T:
        img = footage(t)
        for t0, t1, w in WORDS:
            img = drum_text(img, t, t0, t1, w)
        img = img * VIGN
    else:
        img = end_frame(t) * (0.6 + 0.4 * VIGN)
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def worker(job):
    a, b, path = job
    load_all()
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                          "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "14",
                          "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
    for n in range(a, b):
        p.stdin.write(render_frame(n).tobytes())
    p.stdin.close(); p.wait()
    return path


if __name__ == "__main__":
    os.makedirs(WORK, exist_ok=True)
    load_all()
    print(f"duration {DUR:.2f}s end {END_T:.2f}s cuts {[round(s['t'][0], 2) for s in SHOTS]}")
    if len(sys.argv) > 6 and sys.argv[5] == "preview":
        for tt in [float(x) for x in sys.argv[6].split(",")]:
            Image.fromarray(render_frame(int(round(tt * FPS)))).save(os.path.join(WORK, f"prev_{tt:05.2f}.jpg"), quality=88)
        sys.exit(0)
    bounds = np.linspace(0, NF, 5).astype(int)
    jobs = [(bounds[i], bounds[i + 1], os.path.join(WORK, f"chunk{i}.mp4")) for i in range(4)]
    with Pool(4) as pool:
        parts = pool.map(worker, jobs)
    lst = os.path.join(WORK, "chunks.txt")
    open(lst, "w").write("".join(f"file '{p}'\n" for p in parts))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", OUT], check=True)
    print("done", OUT)
