#!/usr/bin/env python3
"""Orchid Spare Parts - spot #8 "Index" (conveyor part for the Focke packing machine).

The conveyor is the motif: process words arrive letter by letter along a moving belt line and
lock into place with an indexing bounce, transitions push in indexed steps, slide in as belt
bands, swing open like a guard door or close down to a scope band; the finished parts sit in
a widescreen band. Cut to a 100 BPM synthwave drive. Original colour tone is kept; the operator /
handheld shots and the source's own corner watermark are cropped out.
usage: render.py SOURCE.mp4 WORKDIR OUT_SILENT.mp4 LOGO_DIR [preview t,..]
"""
import math, os, subprocess, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SRC, WORK, OUT, LOGO = sys.argv[1:5]
W, H, FPS = 1080, 1920, 30
SW, SH = 720, 1280
TOPMIN = 60  # keep the source's corner watermark out of frame
BEAT = 60 / 100
RED = np.array([196, 22, 28], np.float32) / 255
WHITE = np.array([0.97, 0.97, 0.96], np.float32)
F_TXT = "/usr/share/fonts/opentype/inter/Inter-Bold.otf"

C = dict
# (beats, src_a, src_b, transition_in, word, camera)   camera with band=(y0,y1): widescreen band shot
SHOT_LIST = [
    (4, 3.00, 4.85, "open", "CAD DESIGN", C(s=(2.30, 2.50), cx=(0, 10), cy=(50, 40), r=(-0.8, 0.4), k=(0.03, 0.0))),
    (3, 9.40, 11.20, "pivot", None, C(s=(2.10, 2.25), cx=(0, 0), cy=(-70, -60), r=(0.6, -0.4), kx=(0.03, 0.0))),
    (4, 11.60, 14.80, "index", "ROUGHING", C(s=(1.15, 1.28), cx=(0, 10), cy=(40, 60), r=(-0.8, 0.5), k=(0.03, 0.0))),
    (3, 16.00, 19.60, "bands", None, C(s=(1.20, 1.32), cx=(10, 0), cy=(60, 80), r=(0.8, -0.4), kx=(0.02, 0.0))),
    (4, 24.30, 28.20, "scope", None, C(s=(1.15, 1.28), cx=(0, -10), cy=(80, 100), r=(-0.6, 0.5), k=(0.02, 0.0))),
    (4, 28.50, 32.60, "index", "SLOTTING", C(s=(1.20, 1.34), cx=(0, 10), cy=(60, 80), r=(0.8, -0.4), k=(0.03, 0.0))),
    (4, 34.00, 38.00, "pivot", None, C(s=(1.20, 1.32), cx=(-20, 10), cy=(60, 70), r=(-0.6, 0.5), kx=(0.03, 0.0))),
    (4, 39.00, 42.90, "bands", "DETAILING", C(s=(1.15, 1.28), cx=(0, 0), cy=(40, 60), r=(0.8, -0.5), k=(0.03, 0.0))),
    (3, 47.40, 50.90, "index", None, C(s=(1.25, 1.36), cx=(0, -10), cy=(60, 70), r=(-0.6, 0.4), kx=(0.02, 0.0))),
    (4, 51.25, 54.95, "scope", "FINISHED", C(band=(938, 1280), s=(1.00, 1.08), cx=(0, -20), cy=(0, 0))),
    (3, 60.40, 64.40, "index", None, C(band=(938, 1280), s=(1.02, 1.10), cx=(10, -10), cy=(0, 0))),
]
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
        if all(1 <= x <= SW - 1 and TOPMIN <= y <= SH - 1 for x, y in out): return out
        s *= 1.015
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
VIGN = (1 - 0.38 * np.clip(RAD - 0.45, 0, 1) ** 1.5)[..., None].astype(np.float32)
ROWS = np.arange(H, dtype=np.float32)


def band_frame(frame, cam, e, t):
    """widescreen band: the clean strip of the source, full width, over its own blurred, darkened copy"""
    y0, y1 = cam["band"]
    strip = Image.fromarray(np.ascontiguousarray(frame[y0:y1]))
    s = lerp(*cam["s"], e)
    bw = int(W * s); bh = int((y1 - y0) * W / SW * s)
    dx, dy = shake(t)
    st = strip.resize((bw, bh), Image.BICUBIC)
    vis_h = min(bh, int(H * 0.36))
    ox = int((bw - W) / 2 + lerp(*cam["cx"], e) - dx)
    oy = int((bh - vis_h) / 2 - dy)
    ox = max(0, min(ox, bw - W)); oy = max(0, min(oy, bh - vis_h))
    crop = st.crop((ox, oy, ox + W, oy + vis_h))
    bg = strip.resize((90, 160), Image.BILINEAR).filter(ImageFilter.GaussianBlur(6)).resize((W, H), Image.BILINEAR)
    out = to_np(bg) * 0.28
    y = (H - vis_h) // 2
    out[y:y + vis_h] = to_np(crop)
    out[y - 3:y - 1] = RED; out[y + vis_h + 1:y + vis_h + 3] = RED
    return out


def frame_for(i, t):
    sh = SHOTS[i]; t0, t1 = sh["t"]
    u = (t - t0) / (t1 - t0)
    a, b = sh["src"]
    frame = sample(i, a + (b - a) * u)
    e = ease(u) * 0.5 + u * 0.5
    cam = sh["cam"]
    if "band" in cam: return band_frame(frame, cam, e, t)
    g = {k: lerp(*cam.get(k, (0, 0)), e) for k in ("cx", "cy", "r", "k", "kx")}
    dx, dy = shake(t)
    q = quad(lerp(*cam["s"], e), g["cx"] + dx, g["cy"] + dy, g["r"], g["k"], g["kx"])
    im = Image.fromarray(frame).transform((W, H), Image.QUAD, [c for p in q for c in p], Image.BICUBIC)
    return to_np(im)


# ----------------------------------------------------------------- transitions (no flash, no whoosh)
TW = {"index": 0.26, "bands": 0.32, "scope": 0.34, "pivot": 0.36, "open": 0.0}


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
    if tr == "open": img = img * ease(d / 0.4)
    return img


def persp_coeffs(dst, src):
    """coefficients for Image.PERSPECTIVE mapping output points dst -> input points src"""
    A, B = [], []
    for (x, y), (u, v) in zip(dst, src):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); B.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); B.append(v)
    return np.linalg.solve(np.array(A, float), np.array(B, float)).tolist()


def index_pos(p, steps=3):
    st = min(int(p * steps), steps - 1)
    return (st + back(p * steps - st, 1.2)) / steps


def trans(tr, a, b, t, p):
    p = clamp(p)
    if tr == "index":  # indexing conveyor: B pushes A left in three quick locked steps
        A, B = frame_for(a, t), frame_for(b, t)
        S = np.concatenate([A, B], 1)
        acc = 0
        for k in (-0.015, 0.0, 0.015):
            o = clamp(index_pos(clamp(p + k)), 0, 1.04)
            x = int(min(o, 1.0) * W)
            acc = acc + S[:, x:x + W]
        return acc / 3
    if tr == "bands":  # belt bands: horizontal strips carry B in, alternating direction, top to bottom
        A, B = frame_for(a, t), frame_for(b, t)
        out = A * lerp(1, 0.6, ease(p))
        n = 8; bh = H // n
        for j in range(n):
            q = ease_out((p - j * 0.05) / 0.6, 3)
            if q <= 0: continue
            y0, y1 = j * bh, (j + 1) * bh if j < n - 1 else H
            sgn = 1 if j % 2 == 0 else -1
            off = int((1 - q) * W) * sgn
            strip = 0
            for k in (0, 1, 2):  # short smear in the travel direction
                strip = strip + np.roll(B[y0:y1], off + sgn * k * int(40 * (1 - q)), axis=1)
            strip = strip / 3
            m = np.zeros((1, W, 1), np.float32)
            if off >= 0: m[:, off:] = 1
            else: m[:, :W + off] = 1
            out[y0:y1] = out[y0:y1] * (1 - m) + strip * m
            if 0 < q < 1:
                ex = off if off > 0 else W + off
                out[y0:y1, max(ex - 2, 0):min(ex + 2, W)] = RED
        return out
    if tr == "scope":  # bars close to a thin scope band, then open on B
        q = ease_io(p)
        half = lerp(H / 2, H * 0.035, math.sin(math.pi * q) ** 0.8)
        img = frame_for(a, t) if p < 0.5 else frame_for(b, t)
        out = np.zeros_like(img) + 0.015
        y0, y1 = int(H / 2 - half), int(H / 2 + half)
        out[y0:y1] = img[y0:y1]
        if half < H / 2 - 4:
            out[max(y0 - 3, 0):y0] = RED; out[y1:min(y1 + 3, H)] = RED
        return out
    if tr == "pivot":  # A swings away like a machine guard door hinged on the left; B waits behind
        q = ease_io(p)
        B = frame_for(b, t)
        sb = lerp(0.9, 1.0, q)
        Bi = to_pil(B).resize((int(W * sb), int(H * sb)), Image.BILINEAR)
        out = Image.new("RGB", (W, H), (5, 5, 6))
        out.paste(Bi, ((W - Bi.width) // 2, (H - Bi.height) // 2))
        out = to_np(out) * lerp(0.45, 1.0, q)
        if q < 0.98:
            A = to_pil(frame_for(a, t))
            th = math.radians(88 * q)
            xr = W * math.cos(th)
            dep = 0.28 * math.sin(th)  # far edge shrinks with depth
            dst = [(0, 0), (xr, H * dep / 2), (xr, H * (1 - dep / 2)), (0, H)]
            if xr > 4:
                co = persp_coeffs(dst, [(0, 0), (W, 0), (W, H), (0, H)])
                Aw = A.transform((W, H), Image.PERSPECTIVE, co, Image.BILINEAR)
                m = Image.new("L", (W, H), 0); ImageDraw.Draw(m).polygon(dst, fill=255)
                mm = to_np(m)[..., None]
                shade = lerp(1.0, 0.35, q)
                out = out * (1 - mm) + to_np(Aw) * shade * mm
                xe = int(xr)
                out[:, max(xe - 3, 0):xe] = RED
        return out
    return frame_for(b, t)


# ----------------------------------------------------------------- belt typography
_fonts, _glyphs = {}, {}


def font(p, s):
    if (p, s) not in _fonts: _fonts[(p, s)] = ImageFont.truetype(p, s)
    return _fonts[(p, s)]


TY = int(H * 0.76)
TSIZE = 118


def glyphs(word):
    if word not in _glyphs:
        size = TSIZE
        while True:
            f = font(F_TXT, size); trk = size * 0.22
            total = sum(f.getlength(c) for c in word) + trk * (len(word) - 1)
            if total <= W * 0.86: break
            size -= 4
        l, tp, r, bt = f.getbbox("H")
        gl, x = [], (W - total) / 2
        for c in word:
            adv = f.getlength(c)
            if c != " ":
                im = Image.new("L", (int(adv + 8), bt - tp + 8), 0)
                ImageDraw.Draw(im).text((4, 4 - tp), c, font=f, fill=255)
                gl.append((x, im))
            x += adv + trk
        _glyphs[word] = dict(gl=gl, cap=bt - tp)
    return _glyphs[word]


def belt(img, t, t0, t1, word):
    d = t - t0
    hold = min(2.2, t1 - t0 - 0.45)
    if d < 0 or d > hold + 0.75: return img
    G = glyphs(word); cap = G["cap"]
    n = len(G["gl"])
    m = Image.new("L", (W, H), 0)
    first_off = None
    for i, (tx, im) in enumerate(G["gl"]):
        arr = back((d - 0.05 - i * 0.055) / 0.42, 1.3)
        lv = ease_in((d - hold - i * 0.03) / 0.4, 2.4)
        x = lerp(W + 40, tx, arr) - lv * (tx + 200)
        if first_off is None: first_off = x - tx
        if arr <= 0 or x > W or x < -im.width: continue
        m.paste(im, (int(x), TY - 4), im)
    a = to_np(m)[..., None]
    vis = ease_out(d / 0.3) * (1 - ease((d - hold - 0.35) / 0.35))
    # legibility shade at the bottom
    band = np.exp(-((ROWS - (TY + cap / 2)) / 260) ** 2)[:, None, None]
    img = img * (1 - 0.42 * band * vis)
    sh = to_np(m.resize((W // 4, H // 4)).filter(ImageFilter.GaussianBlur(4)).resize((W, H)))[..., None]
    img = img * (1 - 0.5 * np.clip(sh * 1.8, 0, 1))
    img = img * (1 - a) + a * WHITE
    # the belt: a thin rail with red ticks that travel with the letters
    yb = TY + cap + 30
    span = ease_out(d / 0.5) * (1 - ease((d - hold - 0.2) / 0.45))
    xl, xr = W / 2 - W * 0.43 * span, W / 2 + W * 0.43 * span
    if xr - xl > 4:
        rail = Image.new("L", (W, H), 0); dr = ImageDraw.Draw(rail)
        dr.rectangle([xl, yb, xr, yb + 1], fill=200)
        tk = Image.new("L", (W, H), 0); dt = ImageDraw.Draw(tk)
        off = (first_off or 0) % 44
        x = xl + off
        while x < xr:
            dt.rectangle([x, yb - 9, x + 2, yb - 1], fill=255)
            x += 44
        r_ = to_np(rail)[..., None] * vis; k_ = to_np(tk)[..., None] * vis
        img = img * (1 - r_) + r_ * WHITE
        img = img * (1 - k_) + k_ * RED
    return img


WORDS = []
for i, s in enumerate(SHOTS):
    if s["word"]:
        nxt = [o["t"][0] for o in SHOTS[i + 1:] if o["word"]]
        WORDS.append((s["t"][0] + 0.06, (nxt[0] if nxt else END_T), s["word"]))


# ----------------------------------------------------------------- end card: logo indexes in on the belt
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
    fr = sample(last, lerp(b - 0.6, b, clamp(u / 4.8)))
    sharp = band_frame(fr, SHOTS[last]["cam"], 1.0 + 0.05 * clamp(u / 4.8), t)
    blur = to_np(to_pil(sharp).resize((W // 8, H // 8), Image.BILINEAR).filter(ImageFilter.GaussianBlur(4)).resize((W, H), Image.BILINEAR))
    bl = ease_io(u / 0.8)
    img = (sharp * (1 - bl) + blur * bl) * lerp(1.0, 0.25, bl)
    L = logo()
    lh, lw = L["bar"].shape
    sc = lerp(1.0, 1.03, ease(u / 4.8)) * 1.08
    tw_, th_ = min(int(lw * sc), W - 40), int(lh * sc)
    ox, oy = (W - tw_) // 2, int(H * 0.47) - th_ // 2

    def up(a_):
        return to_np(to_pil(a_).resize((tw_, th_), Image.LANCZOS))[..., None]
    mo, ms, mb = up(L["orchid"]), up(L["spare"]), up(L["bar"])
    full = np.zeros((H, W, 1), np.float32)

    def place(mask, dx, dy=0):
        out = np.zeros((H, W, 1), np.float32)
        x0, y0 = ox + int(dx), oy + int(dy)
        xs0, xs1 = max(0, -x0), min(tw_, W - x0)
        ys0, ys1 = max(0, -y0), min(th_, H - y0)
        if xs1 > xs0 and ys1 > ys0:
            out[y0 + ys0:y0 + ys1, x0 + xs0:x0 + xs1] = mask[ys0:ys1, xs0:xs1]
        return out
    p1 = index_pos(clamp((u - 0.55) / 0.55))  # ORCHID indexes in from the right in 3 steps
    p2 = back((u - 1.0) / 0.5, 1.3)          # Spare Parts follows
    pb = back((u - 1.45) / 0.4, 0.7)         # red bar drops in
    mt = np.clip(place(mo, (1 - p1) * (W - ox + 40)) * (p1 > 0) + place(ms, (1 - p2) * (W - ox + 40)) * (p2 > 0), 0, 1)
    mbb = place(mb, 0, -(1 - pb) * 140) * ease_out((u - 1.45) / 0.15)
    gx = xx[..., None] - ox + (yy[..., None] - oy) * 0.6
    gl = np.exp(-((gx - lerp(-200, tw_ + 200, ease((u - 2.4) / 0.9))) / 45) ** 2) * 0.35
    img = img * (1 - mt) + mt * (WHITE + gl)
    img = img * (1 - mbb) + mbb * (RED + gl * 0.5)
    # belt rail under the logo; ticks move while ORCHID indexes, then lock
    yb = oy + th_ + 44
    span = ease_out((u - 0.4) / 0.6)
    if span > 0.01:
        xl, xr = W / 2 - W * 0.38 * span, W / 2 + W * 0.38 * span
        rail = Image.new("L", (W, H), 0); dr = ImageDraw.Draw(rail)
        dr.rectangle([xl, yb, xr, yb + 1], fill=170)
        off = (-(p1 * 3 * 44)) % 44
        x = xl + off
        while x < xr:
            dr.rectangle([x, yb - 9, x + 2, yb - 1], fill=255)
            x += 44
        r_ = to_np(rail)[..., None]
        img = img * (1 - r_) + r_ * lerp(WHITE, RED, 0.5)
    return img * (1 - ease((u - (END_BEATS * BEAT - 0.5)) / 0.5))


# ----------------------------------------------------------------- assembly
def render_frame(n):
    t = n / FPS
    if t < END_T:
        img = footage(t)
        for t0, t1, w in WORDS:
            img = belt(img, t, t0, t1, w)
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
