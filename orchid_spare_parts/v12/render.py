#!/usr/bin/env python3
"""Orchid Spare Parts - spot #11 "Toolpath" (full reel re-edit, people kept).

Everything is cut the way the machine cuts: process words are milled out of the frame by a
cutter that runs a zig-zag raster pass across each line (red cutter ring at the tool tip),
chapter changes are a full-frame raster pass that mills the next shot in, other cuts are a
stepped pocket that opens from the centre (like the stepped pockets on the finished plate),
a vertical push, or a hard cut with a punch-in on the beat. The logo is milled the same way on
the end card and the red bar is cut as a slot. 129 BPM melodic tech-house score.
The whole reel is kept in order and in its original colour; only the source's black dip
frames and its old logo slate are dropped. Each shot is retimed slightly to whole beats.
usage: render.py SOURCE.mp4 WORKDIR OUT_SILENT.mp4 LOGO_DIR [preview t,..]
"""
import math, os, subprocess, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SRC, WORK, OUT, LOGO = sys.argv[1:5]
W, H, FPS = 1080, 1920, 30
SW, SH = 720, 1280
BEAT = 60 / 129
RED = np.array([196, 22, 28], np.float32) / 255
WHITE = np.array([0.97, 0.97, 0.96], np.float32)
F_TXT = "/usr/share/fonts/opentype/inter/InterDisplay-ExtraBoldItalic.otf"

# every shot of the reel, in order (source scene boundaries; black dips and the old slate left out)
BOUNDS = [(0.00, 1.60), (1.84, 2.68), (2.68, 4.48), (4.48, 6.40), (6.40, 8.24), (8.24, 10.12), (10.12, 12.00),
          (12.00, 13.84), (13.84, 15.76), (15.76, 17.60), (17.60, 19.48), (19.48, 21.32), (21.32, 23.24),
          (23.24, 24.88), (25.16, 27.00), (27.00, 27.88), (27.88, 28.92), (28.92, 29.60), (29.60, 30.48)]
WORDS_AT = {0: "CLAMPING", 3: "ZEROING", 7: "FACE MILLING", 10: "POCKETING", 14: "FINISHED"}
TRANS_CYCLE = ["kick", "pocket", "kick", "drop"]
EXTRA = {0: 1, 13: 1, 17: 1}

SHOTS, t = [], 0.0
for i, (a, b) in enumerate(BOUNDS):
    a2, b2 = a + (0.04 if a > 0 else 0), b - 0.04
    beats = max(1, round((b2 - a2) / BEAT)) + EXTRA.get(i, 0)
    word = WORDS_AT.get(i)
    tr = "open" if i == 0 else ("raster" if word else TRANS_CYCLE[i % 4])
    sgn = 1 if i % 2 == 0 else -1
    mode = i % 3
    if mode == 0:   # slow push-in with a small roll
        cam = dict(s=(1.04, 1.13), cx=(0, 0), cy=(0, 0), r=(-0.6 * sgn, 0.4 * sgn), k=(0.0, 0.025 * sgn))
    elif mode == 1:  # lateral drift (parallax) with a perspective swing
        cam = dict(s=(1.10, 1.12), cx=(-14 * sgn, 14 * sgn), cy=(0, 0), r=(0.3 * sgn, -0.3 * sgn), k=(0.03 * sgn, -0.02 * sgn))
    else:           # pull-out with a vertical rise
        cam = dict(s=(1.14, 1.06), cx=(0, 0), cy=(12, -12), r=(0.4 * sgn, -0.2 * sgn), kx=(0.02, -0.01))
    SHOTS.append(dict(t=(t, t + beats * BEAT), src=(a2, b2), tr=tr, word=word, cam=cam, beats=beats))
    t += beats * BEAT
END_T = t
END_BEATS = 12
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


def frame_for(i, t, extra=1.0):
    sh = SHOTS[i]; t0, t1 = sh["t"]
    u = (t - t0) / (t1 - t0)
    a, b = sh["src"]
    frame = sample(i, a + (b - a) * u)
    e = ease(u) * 0.5 + u * 0.5
    cam = sh["cam"]
    g = {k: lerp(*cam.get(k, (0, 0)), e) for k in ("cx", "cy", "r", "k", "kx")}
    dx, dy = shake(t)
    if sh["tr"] == "kick":  # punch-in on the cut, settles in a quarter second
        extra *= 1 + 0.06 * (1 - ease_out((t - t0) / 0.28, 3))
    q = quad(lerp(*cam["s"], e) * extra, g["cx"] + dx, g["cy"] + dy, g["r"], g["k"], g["kx"])
    im = Image.fromarray(frame).transform((W, H), Image.QUAD, [c for p in q for c in p], Image.BICUBIC)
    return to_np(im)


# ----------------------------------------------------------------- toolpath helpers
def serpentine(p, w, h, rows, ys=None, xs=None):
    """Mask (h x w) of the area a flat cutter has cleared after fraction p of a zig-zag raster with
    `rows` passes. Returns mask and tool-tip position (x, y) and tool radius."""
    hh = h / rows
    s = clamp(p) * rows
    k = min(int(s), rows - 1); f = s - k if s < rows else 1.0
    if ys is None:
        ys = np.arange(h, dtype=np.float32)[:, None]; xs = np.arange(w, dtype=np.float32)[None, :]
    row = np.floor(ys / hh)
    hx = f * w if k % 2 == 0 else (1 - f) * w
    hy = (k + 0.5) * hh
    r = hh / 2 + 1
    inrow = (row == k)
    tail = (xs < hx) if k % 2 == 0 else (xs > hx)
    m = ((row < k) | (inrow & tail)).astype(np.float32)
    d = np.sqrt((xs - hx) ** 2 + (ys - hy) ** 2)
    m = np.maximum(m, np.clip(r - d + 0.5, 0, 1))
    if p >= 1: m = np.ones_like(m)
    if p <= 0: m = np.zeros_like(m)
    return m, (hx, hy), r


def cutter_ring(img, x, y, r, alpha, ox=0, oy=0, thick=4):
    """Red ring + small white spark at the tool tip, drawn in place on img."""
    if alpha < 0.02: return
    cx, cy = ox + x, oy + y
    x0, x1 = int(max(cx - r - 6, 0)), int(min(cx + r + 7, W)); y0, y1 = int(max(cy - r - 6, 0)), int(min(cy + r + 7, H))
    if x1 <= x0 or y1 <= y0: return
    gy, gx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    d = np.sqrt((gx - cx) ** 2 + (gy - cy) ** 2)
    ring = np.clip(thick / 2 - np.abs(d - r) + 0.5, 0, 1)[..., None] * alpha
    core = np.clip(5 - d + 0.5, 0, 1)[..., None] * alpha
    reg = img[y0:y1, x0:x1]
    reg[:] = reg * (1 - ring) + RED * ring
    reg[:] = reg * (1 - core) + WHITE * core


# ----------------------------------------------------------------- transitions (no flash, no whoosh)
TW = {"raster": 0.34, "pocket": 0.28, "drop": 0.24, "kick": 0.0, "open": 0.0}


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


def rrect(cx, cy, a, b, rad):
    """Soft mask of a rounded rectangle with half sizes a, b."""
    qx = np.abs(xx - cx) - (a - rad); qy = np.abs(yy - cy) - (b - rad)
    out = np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2) + np.minimum(np.maximum(qx, qy), 0) - rad
    return out  # signed distance, < 0 inside


def trans(tr, a, b, t, p):
    p = clamp(p)
    if tr == "raster":  # the next shot is milled in by four zig-zag passes of a wide cutter
        A, B = frame_for(a, t), frame_for(b, t * 1.0)
        q = ease_io(p)
        m, (hx, hy), r = serpentine(q, W, H, 4, yy, xx)
        # machined edge: thin bright rim and a soft shadow just inside the cleared area
        out = A * (1 - m[..., None]) + B * m[..., None]
        if 0 < q < 1:
            ring_d = np.sqrt((xx - hx) ** 2 + (yy - hy) ** 2)
            glow = np.exp(-((ring_d - r) / 10) ** 2) * 0.25
            out = out + glow[..., None] * WHITE
            cutter_ring(out, hx, hy, r, 1.0, thick=6)
        return out
    if tr == "pocket":  # stepped pocket opens from the centre in three steps; B sits deeper (parallax)
        A, B = frame_for(a, t, lerp(1.0, 1.08, ease(p))), frame_for(b, t, lerp(1.10, 1.0, ease_out(p)))
        steps = 3
        s = p * steps; k = int(min(s, steps - 1e-6)); f = ease_out((s - k) / 0.6, 4)
        frac = (k + f) / steps
        a_ = lerp(0, W * 0.62, frac); b_ = lerp(0, H * 0.62, frac)
        sd = rrect(W / 2, H / 2, max(a_, 1), max(b_, 1), min(60, a_ * 0.4 + 1))
        m = np.clip(-sd + 0.5, 0, 1)[..., None]
        wall = np.exp(np.minimum(sd, 0) / 26)[..., None] * m  # shading inside the pocket wall
        out = A * lerp(1, 0.75, p) * (1 - m) + B * (1 - 0.45 * wall) * m
        lip = np.exp(-(sd / 2.2) ** 2)[..., None] * (0.7 if p < 0.98 else 0)
        out = out * (1 - lip) + lip * WHITE
        # earlier step contours stay as faint lines (the stepped walls)
        for j in range(1, k + 1):
            fj = j / steps
            sj = rrect(W / 2, H / 2, W * 0.62 * fj, H * 0.62 * fj, min(60, W * 0.62 * fj * 0.4 + 1))
            ln = np.exp(-(sj / 1.6) ** 2)[..., None] * 0.35 * (1 - p)
            out = out * (1 - ln) + RED * ln
        return out
    if tr == "drop":  # B pushes up from below; A rises slower (parallax) and dims; red seam
        q = ease_io(p)
        A, B = frame_for(a, t), frame_for(b, t)
        ay = int(0.35 * H * q); by = int(H * (1 - q))
        out = np.zeros_like(A) + 0.02
        out[:H - ay] = A[ay:] * lerp(1.0, 0.45, q)
        if by < H:
            out[by:] = B[:H - by]
            out[max(by - 50, 0):by] *= np.linspace(1, 0.45, by - max(by - 50, 0))[:, None, None]
            out[by:by + 4] = RED
        return out
    return frame_for(b, t)


# ----------------------------------------------------------------- words milled by a raster pass
_fonts, _words = {}, {}


def font(p, s):
    if (p, s) not in _fonts: _fonts[(p, s)] = ImageFont.truetype(p, s)
    return _fonts[(p, s)]


TX = 84
TY = int(H * 0.70)


def word_data(word):
    if word not in _words:
        lines = word.split(" ")
        size = 200
        while True:
            f = font(F_TXT, size); trk = -size * 0.01
            widths = [sum(f.getlength(c) for c in ln) + trk * (len(ln) - 1) for ln in lines]
            if max(widths) <= W - 2 * TX - 30: break
            size -= 4
        l, tp, r, bt = f.getbbox("H")
        cap = bt - tp
        gap = int(cap * 0.32)
        out = []
        for li, ln in enumerate(lines):
            wd = int(widths[li]) + 40
            m = Image.new("L", (wd, cap + 8), 0); d = ImageDraw.Draw(m)
            x = 4
            for c in ln:
                d.text((x, 4 - tp), c, font=f, fill=255)
                x += f.getlength(c) + trk
            out.append(dict(mask=to_np(m), w=wd, h=cap + 8, y=li * (cap + gap)))
        total_h = len(lines) * cap + (len(lines) - 1) * gap
        _words[word] = dict(lines=out, cap=cap, total_h=total_h, maxw=max(widths))
    return _words[word]


def word_overlay(img, t, t0, t1, word):
    d = t - t0
    hold = min(2.3, t1 - t0 - 0.45)
    if d < 0 or d > hold + 0.5: return img
    D = word_data(word)
    y_top = TY - D["total_h"] // 2
    vis = ease_out(d / 0.25) * (1 - ease((d - hold - 0.1) / 0.35))
    # soft dark field behind the text, bottom-left
    band = np.exp(-((ROWS - (y_top + D["total_h"] / 2)) / (220 + D["total_h"] * 0.6)) ** 2)[:, None, None]
    side = np.clip(1.25 - xx[:1, :, None] / W, 0, 1)
    img = img * (1 - 0.5 * band * side * vis)
    full = np.zeros((H, W), np.float32)
    rings = []
    for li, L in enumerate(D["lines"]):
        # each line is milled by a 3-pass raster; second line starts a little later
        st = 0.08 + li * 0.22
        p = (d - st) / 0.42
        mask_rev, (hx, hy), r = serpentine(clamp(p), L["w"], L["h"], 3)
        # out: a fast reverse pass clears the line
        po = (d - hold - li * 0.08) / 0.3
        if po > 0:
            mo, (hx, hy), r = serpentine(clamp(po), L["w"], L["h"], 3)
            mask_rev = mask_rev * (1 - mo)
            if 0 < po < 1: rings.append((hx, hy, r, TX, y_top + L["y"]))
        elif 0 < p < 1:
            rings.append((hx, hy, r, TX, y_top + L["y"]))
        y0 = y_top + L["y"]
        full[y0:y0 + L["h"], TX:TX + L["w"]] = np.maximum(full[y0:y0 + L["h"], TX:TX + L["w"]], L["mask"] * mask_rev)
    sh = to_np(to_pil(full).resize((W // 4, H // 4)).filter(ImageFilter.GaussianBlur(5)).resize((W, H)))[..., None]
    sh = np.roll(np.roll(sh, 8, 0), 6, 1)
    img = img * (1 - 0.55 * np.clip(sh * 1.6, 0, 1))
    f3 = full[..., None]
    # brushed-metal fill: white with faint horizontal grain, like a faced surface
    grain = 1 - 0.06 * (0.5 + 0.5 * np.sin(ROWS * 0.9 + np.sin(ROWS * 0.13) * 3))[:, None, None]
    img = img * (1 - f3) + f3 * WHITE * grain
    for (hx, hy, r, ox, oy) in rings:
        cutter_ring(img, hx, hy, r, 1.0, ox, oy, thick=4)
    # red slot cut under the word, left to right, by the same cutter
    sp = ease_io((d - 0.3) / 0.55); so = ease_in((d - hold) / 0.3, 2)
    if sp > 0.01 and so < 0.99:
        yb = y_top + D["total_h"] + int(D["cap"] * 0.42) + 8
        xa = TX + 6 + int(so * D["maxw"] * 0.6); xb = TX + 6 + int(sp * min(D["maxw"] * 0.6, 360))
        if xb > xa:
            img[yb - 4:yb + 4, xa:xb] = RED
            if sp < 1: cutter_ring(img, xb - TX, 0, 9, 1.0, TX, yb, thick=3)
    return img


WORDS = []
for i, s in enumerate(SHOTS):
    if s["word"]:
        nxt = [o["t"][0] for o in SHOTS[i + 1:] if o["word"]]
        WORDS.append((s["t"][0] + 0.06, (nxt[0] if nxt else END_T), s["word"]))


# ----------------------------------------------------------------- end card: logo milled, bar cut as a slot
_logo = {}


def logo():
    if not _logo:
        for n in ("bar", "orchid", "spare"):
            _logo[n] = to_np(Image.open(os.path.join(LOGO, n + ".png")))
    return _logo


def blur(img, r):
    small = to_pil(img).resize((W // 4, H // 4), Image.BILINEAR).filter(ImageFilter.GaussianBlur(r / 4))
    return to_np(small.resize((W, H), Image.BILINEAR))


def bbox(m):
    ys_, xs_ = np.nonzero(m > 0.05)
    return xs_.min(), xs_.max() + 1, ys_.min(), ys_.max() + 1


def end_frame(t):
    u = t - END_T
    last = len(SHOTS) - 1
    a, b = SHOTS[last]["src"]
    fr = sample(last, b)
    q = quad(lerp(1.12, 1.2, clamp(u / 5)), 0, 0, lerp(-0.3, 0.3, clamp(u / 5)), 0.02, 0)
    sharp = to_np(Image.fromarray(fr).transform((W, H), Image.QUAD, [c for pt in q for c in pt], Image.BICUBIC))
    bl = ease_io(u / 0.8)
    img = (sharp * (1 - bl) + blur(sharp, 36) * bl) * lerp(1.0, 0.2, bl)
    L = logo()
    lh, lw = L["bar"].shape
    sc = lerp(1.0, 1.03, ease(u / 5)) * 1.08
    tw_, th_ = min(int(lw * sc), W - 40), int(lh * sc)
    ox, oy = (W - tw_) // 2, int(H * 0.47) - th_ // 2

    def up(a_):
        return to_np(to_pil(a_).resize((tw_, th_), Image.LANCZOS))
    mt = np.clip(up(L["orchid"]) + up(L["spare"]), 0, 1)
    mb = up(L["bar"])
    # lettering: 5-pass raster over its bounding box
    x0, x1, y0, y1 = bbox(mt)
    pr = (u - 0.6) / 1.3
    rev, (hx, hy), r = serpentine(clamp(ease_io(pr) if pr < 1 else 1), x1 - x0, y1 - y0, 5)
    rv = np.zeros((th_, tw_), np.float32); rv[y0:y1, x0:x1] = rev
    # bar: cut as one slot, left to right
    bx0, bx1, by0, by1 = bbox(mb)
    pb = ease_io((u - 2.0) / 0.55)
    bxe = bx0 + pb * (bx1 - bx0)
    bm = (np.arange(tw_)[None, :] < bxe).astype(np.float32)
    gx = np.arange(tw_, dtype=np.float32)[None, :, None] + np.arange(th_, dtype=np.float32)[:, None, None] * 0.6
    gl = np.exp(-((gx - lerp(-200, tw_ + 200, ease((u - 2.9) / 0.9))) / 45) ** 2) * 0.35
    reg = img[oy:oy + th_, ox:ox + tw_]
    a1 = (mt * rv)[..., None]; a2 = (mb * bm)[..., None]
    sh = to_np(to_pil(np.clip(a1[..., 0] + a2[..., 0], 0, 1)).filter(ImageFilter.GaussianBlur(6)))[..., None]
    reg = reg * (1 - 0.5 * np.roll(np.roll(sh, 6, 0), 4, 1))
    reg = reg * (1 - a1) + a1 * (WHITE + gl)
    reg = reg * (1 - a2) + a2 * (RED + gl * 0.5)
    img[oy:oy + th_, ox:ox + tw_] = reg
    if 0 < pr < 1: cutter_ring(img, hx, hy, r, 1.0, ox + x0, oy + y0, thick=4)
    if 0 < pb < 1: cutter_ring(img, bxe, (by0 + by1) / 2, (by1 - by0) / 2 + 3, 1.0, ox, oy, thick=4)
    return img * (1 - ease((u - (END_BEATS * BEAT - 0.6)) / 0.6))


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
    print(f"duration {DUR:.2f}s end {END_T:.2f}s ({END_T / BEAT:.1f} beats) beats {[s['beats'] for s in SHOTS]}")
    print("cut beats", [round(s['t'][0] / BEAT) for s in SHOTS], "chapters", [round(s['t'][0] / BEAT) for s in SHOTS if s['word']])
    print("speeds", [round((s['src'][1] - s['src'][0]) / (s['t'][1] - s['t'][0]), 2) for s in SHOTS])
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
