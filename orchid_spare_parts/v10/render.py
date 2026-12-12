#!/usr/bin/env python3
"""Orchid Spare Parts - spot #9 "Three Holes" (full reel re-edit, people kept).

The part's three drilled holes are the motif: shots open through three staggered circular
"drill" windows, process words are revealed letter by letter through growing circles under a
row of three red dots, and the logo is drilled out of black on the end card. Other transitions:
rack focus, vertical push and a thin-edge 3D turn, cut on a 122 BPM pizzicato / hybrid score.
The whole reel is kept in its original order and colour; only the source's own transition frames
(whip blur, dissolves, orange light leak) are dropped. Each shot is retimed slightly to the beat.
usage: render.py SOURCE.mp4 WORKDIR OUT_SILENT.mp4 LOGO_DIR [preview t,..]
"""
import math, os, subprocess, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SRC, WORK, OUT, LOGO = sys.argv[1:5]
W, H, FPS = 1080, 1920, 30
SW, SH = 720, 1280
BEAT = 60 / 122
RED = np.array([196, 22, 28], np.float32) / 255
WHITE = np.array([0.97, 0.97, 0.96], np.float32)
F_TXT = "/usr/share/fonts/opentype/inter/InterDisplay-SemiBold.otf"

C = dict
# (beats, src_a, src_b, transition_in, word, camera)  -- the full reel, in order
SHOT_LIST = [
    (6, 0.00, 3.17, "open", None, C(s=(1.06, 1.14), cx=(0, 0), cy=(0, -10), r=(-0.6, 0.3), k=(0.02, 0.0))),
    (6, 3.24, 6.10, "holes", "CAD DESIGN", C(s=(1.06, 1.14), cx=(0, 0), cy=(10, 0), r=(0.5, -0.3), kx=(0.02, 0.0))),
    (2, 6.16, 6.88, "focus", "CNC SETUP", C(s=(1.08, 1.14), cx=(0, 0), cy=(0, 10), r=(-0.4, 0.2))),
    (4, 7.15, 9.02, "cut", None, C(s=(1.06, 1.14), cx=(0, 0), cy=(0, 10), r=(0.5, -0.3), k=(0.02, 0.0))),
    (3, 9.06, 10.48, "turn", None, C(s=(1.06, 1.12), cx=(0, 0), cy=(0, 0), r=(-0.5, 0.3))),
    (6, 10.54, 13.58, "holes", "CNC MILLING", C(s=(1.06, 1.14), cx=(0, 0), cy=(0, 10), r=(0.5, -0.3), kx=(0.02, 0.0))),
    (6, 14.02, 17.02, "focus", None, C(s=(1.06, 1.14), cx=(0, 0), cy=(10, 0), r=(-0.5, 0.3), k=(0.02, 0.0))),
    (2, 17.08, 18.19, "cut", None, C(s=(1.08, 1.14), cx=(0, 0), cy=(0, 0), r=(0.4, -0.2))),
    (4, 18.25, 20.15, "turn", "CONTOURING", C(s=(1.06, 1.14), cx=(0, 0), cy=(0, 10), r=(-0.5, 0.3), kx=(0.02, 0.0))),
    (8, 20.45, 23.80, "focus", None, C(s=(1.06, 1.18), cx=(0, 0), cy=(0, 10), r=(0.6, -0.4), k=(0.02, 0.0))),
    (2, 23.86, 25.03, "cut", None, C(s=(1.06, 1.12), cx=(0, 0), cy=(0, 0), r=(-0.4, 0.2))),
    (3, 25.09, 26.38, "push", None, C(s=(1.06, 1.12), cx=(0, 0), cy=(0, 0), r=(0.4, -0.2))),
    (6, 26.85, 29.60, "holes", "FINISHED", C(s=(1.06, 1.14), cx=(0, 0), cy=(0, -10), r=(-0.6, 0.3), k=(0.02, 0.0))),
    (6, 29.60, 32.78, "turn", None, C(s=(1.06, 1.14), cx=(0, 0), cy=(0, 0), r=(0.5, -0.3), kx=(0.02, 0.0))),
]
END_BEATS = 8
SHOTS, t = [], 0.0
for beats, a, b, tr, word, cam in SHOT_LIST:
    SHOTS.append(dict(t=(t, t + beats * BEAT), src=(a, b), tr=tr, word=word, cam=cam))
    t += beats * BEAT
END_T = t
DUR = END_T + END_BEATS * BEAT
NF = int(round(DUR * FPS))
HITS = [s["t"][0] for s in SHOTS if s["word"]] + [END_T]


def clamp(x, a=0.0, b=1.0): return min(max(x, a), b)
def ease(x): x = clamp(x); return x * x * (3 - 2 * x)
def ease_out(x, p=3): return 1 - (1 - clamp(x)) ** p
def ease_in(x, p=3): return clamp(x) ** p
def ease_io(x): x = clamp(x); return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2
def back(x, c1=1.5): x = clamp(x); return 1 + (c1 + 1) * (x - 1) ** 3 + c1 * (x - 1) ** 2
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
    for _ in range(80):
        hw, hh = SW / 2 / s, SH / 2 / s
        pts = [(-hw * (1 + k), -hh * (1 + kx)), (-hw * (1 - k), hh * (1 + kx)),
               (hw * (1 - k), hh * (1 - kx)), (hw * (1 + k), -hh * (1 - kx))]
        c, si = math.cos(math.radians(r)), math.sin(math.radians(r))
        out = [(SW / 2 + cx + x * c - y * si, SH / 2 + cy + x * si + y * c) for x, y in pts]
        if all(1 <= x <= SW - 1 and 1 <= y <= SH - 1 for x, y in out): return out
        s *= 1.01
    return out


def shake(t):
    dx = dy = 0.0
    for ti in HITS:
        d = t - ti
        if 0 <= d < 0.35:
            a = math.exp(-d * 11); dx += a * 4 * math.sin(d * 80); dy += a * 6 * math.sin(d * 61 + 1)
    return dx, dy


yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
RAD = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 * 0.8 + ((yy - H / 2) / (H / 2)) ** 2)
VIGN = (1 - 0.35 * np.clip(RAD - 0.45, 0, 1) ** 1.5)[..., None].astype(np.float32)
ROWS = np.arange(H, dtype=np.float32)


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
    return to_np(im)


# ----------------------------------------------------------------- transitions (no flash, no whoosh)
TW = {"holes": 0.36, "focus": 0.26, "push": 0.22, "turn": 0.30, "cut": 0.0, "open": 0.0}
HOLES = [(0.30, 0.36), (0.50, 0.50), (0.70, 0.64)]  # three drill points on a diagonal, like the part's holes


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


def persp_coeffs(dst, src):
    A, B = [], []
    for (x, y), (u, v) in zip(dst, src):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); B.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); B.append(v)
    return np.linalg.solve(np.array(A, float), np.array(B, float)).tolist()


def holes_mask(p, pts=HOLES, rmax=1.35 * H, stag=0.12):
    m = np.zeros((H, W), np.float32); ring = np.zeros((H, W), np.float32)
    for j, (hx, hy) in enumerate(pts):
        q = ease_io((p - j * stag) / (1 - 2 * stag))
        if q <= 0: continue
        r = rmax * q ** 1.6
        dd = np.sqrt((xx - hx * W) ** 2 + (yy - hy * H) ** 2)
        m = np.maximum(m, np.clip((r - dd) / 2.5 + 0.5, 0, 1))
        if r < W * 0.6:
            ring = np.maximum(ring, np.clip(1 - np.abs(dd - r) / 3.0, 0, 1) * (1 - r / (W * 0.6)))
    return m[..., None], ring[..., None]


def blur(img, r):
    if r < 0.3: return img
    small = to_pil(img).resize((W // 4, H // 4), Image.BILINEAR).filter(ImageFilter.GaussianBlur(r / 4))
    return to_np(small.resize((W, H), Image.BILINEAR))


def trans(tr, a, b, t, p):
    p = clamp(p)
    if tr == "holes":  # B is drilled through three staggered holes that widen until they meet
        A, B = frame_for(a, t), frame_for(b, t)
        m, ring = holes_mask(p)
        out = A * (1 - m) * lerp(1, 0.7, ease(p)) + B * m
        return out * (1 - ring) + RED * ring
    if tr == "focus":  # rack focus: A drifts soft and forward, B comes up out of the blur
        q = ease_io(p)
        if p < 0.5:
            img = blur(frame_for(a, t), 40 * ease_in(p * 2, 2))
            s = 1 + 0.05 * ease_in(p * 2, 2)
        else:
            img = blur(frame_for(b, t), 40 * ease_in((1 - p) * 2, 2))
            s = 1 + 0.05 * ease_in((1 - p) * 2, 2)
        w = ease((p - 0.4) / 0.2)
        if 0 < w < 1:  # soft overlap in the middle
            o = blur(frame_for(b if p < 0.5 else a, t), 40)
            img = img * (1 - (w if p < 0.5 else 1 - w) * 0.5) + o * (w if p < 0.5 else 1 - w) * 0.5
        if s > 1.001:
            img = to_np(to_pil(img).resize((int(W * s), int(H * s)), Image.BILINEAR).crop(
                (int(W * (s - 1) / 2), int(H * (s - 1) / 2), int(W * (s - 1) / 2) + W, int(H * (s - 1) / 2) + H)))
        return img
    if tr == "push":  # vertical push: B comes up from below and takes A with it
        A, B = frame_for(a, t), frame_for(b, t)
        S = np.concatenate([A, B], 0)
        acc = 0
        spd = 6 * p * (1 - p)
        for k in np.linspace(-1, 1, 6):
            o = clamp(ease_io(p) + k * 0.03 * spd)
            y = int(o * H)
            acc = acc + S[y:y + H]
        return acc / 6
    if tr == "turn":  # the frame turns on its vertical axis like the thin part, showing its edge
        q = ease_io(p)
        img = to_pil(frame_for(a, t) if q < 0.5 else frame_for(b, t))
        ang = math.pi / 2 * (q * 2 if q < 0.5 else (2 - q * 2))
        c = math.cos(ang); dep = 0.16 * math.sin(ang)
        hw = W / 2 * c
        sign = 1 if q < 0.5 else -1
        # near edge grows, far edge shrinks (perspective)
        lt, rt = (dep, -dep) if sign > 0 else (-dep, dep)
        dst = [(W / 2 - hw, H * (lt / 2)), (W / 2 + hw, H * (rt / 2)), (W / 2 + hw, H * (1 - rt / 2)), (W / 2 - hw, H * (1 - lt / 2))]
        out = np.zeros((H, W, 3), np.float32) + 0.02
        if hw > 3:
            co = persp_coeffs(dst, [(0, 0), (W, 0), (W, H), (0, H)])
            im = img.transform((W, H), Image.PERSPECTIVE, co, Image.BILINEAR)
            m = Image.new("L", (W, H), 0); ImageDraw.Draw(m).polygon(dst, fill=255)
            mm = to_np(m)[..., None]
            out = out * (1 - mm) + to_np(im) * mm * lerp(1.0, 0.5, math.sin(ang))
        # thin bright edge when the frame is near edge-on
        e = math.sin(ang) ** 6
        if e > 0.02:
            x0 = int(W / 2 - max(hw, 2)); x1 = int(W / 2 + max(hw, 2))
            out[:, max(x0 - 2, 0):x0 + 1] = out[:, max(x0 - 2, 0):x0 + 1] * (1 - e) + RED * e
            out[:, x1 - 1:min(x1 + 2, W)] = out[:, x1 - 1:min(x1 + 2, W)] * (1 - e) + RED * e
        return out
    return frame_for(b, t)


# ----------------------------------------------------------------- words drilled open letter by letter, three dots above
_fonts, _glyphs = {}, {}


def font(p, s):
    if (p, s) not in _fonts: _fonts[(p, s)] = ImageFont.truetype(p, s)
    return _fonts[(p, s)]


TY = int(H * 0.78)


def glyphs(word):
    if word not in _glyphs:
        size = 132
        while True:
            f = font(F_TXT, size); trk = size * 0.05
            total = sum(f.getlength(c) for c in word) + trk * (len(word) - 1)
            if total <= W * 0.84: break
            size -= 4
        l, tp, r, bt = f.getbbox("H")
        cap = bt - tp
        m = Image.new("L", (W, cap + 20), 0); d = ImageDraw.Draw(m)
        x = (W - total) / 2; centres = []
        for c in word:
            adv = f.getlength(c)
            if c != " ":
                d.text((x, 10 - tp), c, font=f, fill=255)
                centres.append(x + adv / 2)
            x += adv + trk
        _glyphs[word] = dict(mask=to_np(m), cap=cap, centres=centres, x0=(W - total) / 2, total=total)
    return _glyphs[word]


def word_overlay(img, t, t0, t1, word):
    d = t - t0
    hold = min(2.3, t1 - t0 - 0.4)
    if d < 0 or d > hold + 0.5: return img
    G = glyphs(word); cap = G["cap"]
    mh = cap + 20
    y0 = TY - 10
    lx = np.arange(W, dtype=np.float32)[None, :]
    ly = np.arange(mh, dtype=np.float32)[:, None]
    reveal = np.zeros((mh, W), np.float32)
    n = len(G["centres"])
    for i, cx in enumerate(G["centres"]):
        q = ease_out((d - 0.08 - i * 0.04) / 0.38, 3) * (1 - ease_in((d - hold - (n - 1 - i) * 0.02) / 0.3, 2))
        if q <= 0: continue
        r = q * cap * 0.95
        dd = np.sqrt((lx - cx) ** 2 + (ly - mh / 2) ** 2)
        reveal = np.maximum(reveal, np.clip((r - dd) / 2 + 0.5, 0, 1))
    a = (G["mask"] * reveal)[..., None]
    vis = ease_out(d / 0.3) * (1 - ease((d - hold - 0.1) / 0.4))
    band = np.exp(-((ROWS - (TY + cap / 2)) / 280) ** 2)[:, None, None]
    img = img * (1 - 0.42 * band * vis)
    full = np.zeros((H, W, 1), np.float32); full[y0:y0 + mh] = a
    sh = to_np(to_pil(full[..., 0]).resize((W // 4, H // 4)).filter(ImageFilter.GaussianBlur(4)).resize((W, H)))[..., None]
    img = img * (1 - 0.5 * np.clip(sh * 1.8, 0, 1))
    img = img * (1 - full) + full * WHITE
    # three red dots above the word, drilled one after another
    dots = Image.new("L", (W, H), 0); dd_ = ImageDraw.Draw(dots)
    for j in range(3):
        q = back((d - 0.02 - j * 0.09) / 0.25, 2.0) * (1 - ease_in((d - hold - (2 - j) * 0.05) / 0.25, 2))
        if q <= 0: continue
        rr = 13 * q; cx = W / 2 + (j - 1) * 46; cy = TY - 58
        dd_.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=255)
    dm = to_np(dots)[..., None]
    return img * (1 - dm) + dm * RED


WORDS = []
for i, s in enumerate(SHOTS):
    if s["word"]:
        nxt = [o["t"][0] for o in SHOTS[i + 1:] if o["word"]]
        WORDS.append((s["t"][0] + 0.06, (nxt[0] if nxt else END_T), s["word"]))


# ----------------------------------------------------------------- end card: logo drilled out of black through three holes
_logo = {}


def logo():
    if not _logo:
        for n in ("bar", "orchid", "spare"):
            _logo[n] = to_np(Image.open(os.path.join(LOGO, n + ".png")))
    return _logo


def end_frame(t):
    u = t - END_T
    last = len(SHOTS) - 1
    a, b = SHOTS[last]["src"]
    fr = sample(last, b)
    sh = SHOTS[last]
    q = quad(lerp(sh["cam"]["s"][1], sh["cam"]["s"][1] + 0.08, clamp(u / 4)), 0, 0, lerp(-0.3, 0.3, clamp(u / 4)), 0, 0.02)
    im = Image.fromarray(fr).transform((W, H), Image.QUAD, [c for pt in q for c in pt], Image.BICUBIC)
    sharp = to_np(im)
    bl = ease_io(u / 0.8)
    soft = blur(sharp, 36)
    img = (sharp * (1 - bl) + soft * bl) * lerp(1.0, 0.2, bl)
    L = logo()
    lh, lw = L["bar"].shape
    sc = lerp(1.0, 1.03, ease(u / 4)) * 1.08
    tw_, th_ = min(int(lw * sc), W - 40), int(lh * sc)
    ox, oy = (W - tw_) // 2, int(H * 0.47) - th_ // 2

    def up(a_):
        return to_np(to_pil(a_).resize((tw_, th_), Image.LANCZOS))[..., None]
    mt = np.clip(up(L["orchid"]) + up(L["spare"]), 0, 1)
    mb = up(L["bar"])
    # three drill points across the logo; circles grow and merge
    pts = [((ox + tw_ * 0.18) / W, (oy + th_ * 0.6) / H), ((ox + tw_ * 0.5) / W, (oy + th_ * 0.6) / H), ((ox + tw_ * 0.82) / W, (oy + th_ * 0.6) / H)]
    m, ring = holes_mask(clamp((u - 0.5) / 1.1), pts, rmax=tw_ * 0.6, stag=0.15)
    reg = img[oy:oy + th_, ox:ox + tw_]
    mm = m[oy:oy + th_, ox:ox + tw_]
    gx = np.arange(tw_, dtype=np.float32)[None, :, None] + np.arange(th_, dtype=np.float32)[:, None, None] * 0.6
    gl = np.exp(-((gx - lerp(-200, tw_ + 200, ease((u - 2.3) / 0.9))) / 45) ** 2) * 0.35
    reg = reg * (1 - mt * mm) + mt * mm * (WHITE + gl)
    pb = ease_out((u - 1.3) / 0.5, 4)
    bx = np.where((mb[..., 0] > 0.05).any(0))[0]
    bm = mb.copy()
    if len(bx):
        bm[:, int(bx[0] + (bx[-1] - bx[0] + 2) * pb):] = 0
    reg = reg * (1 - bm) + (RED + gl * 0.5) * bm
    img[oy:oy + th_, ox:ox + tw_] = reg
    img = img * (1 - ring * 0.8) + RED * ring * 0.8
    # three dots under the logo, on the beat
    dots = Image.new("L", (W, H), 0); dd_ = ImageDraw.Draw(dots)
    for j in range(3):
        q2 = back((u - 1.8 - j * BEAT / 2) / 0.25, 2.0)
        if q2 <= 0: continue
        rr = 11 * q2; cx = W / 2 + (j - 1) * 40; cy = oy + th_ + 66
        dd_.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=255)
    dm = to_np(dots)[..., None]
    img = img * (1 - dm) + dm * RED
    return img * (1 - ease((u - (END_BEATS * BEAT - 0.5)) / 0.5))


# ----------------------------------------------------------------- assembly
def render_frame(n):
    t = n / FPS
    if t < END_T:
        img = footage(t)
        for t0, t1, w in WORDS:
            img = word_overlay(img, t, t0, t1, w)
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
