#!/usr/bin/env python3
"""Orchid Spare Parts - spot #10 "Tiles" (full reel re-edit, people kept).

A modular-grid look: process words are built out of small square tiles that switch on in a
diagonal wave and are framed by red crop marks; chapter changes flip the whole frame tile by
tile, other cuts are stacked cards, a zoom into one grid tile, or hard cuts with a punch-in on
the beat. The logo is assembled from tiles on the end card. 90 BPM dark hybrid trap score.
The whole reel is kept in order and in its original colour; only the source's own flash/whip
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
BEAT = 60 / 90
RED = np.array([196, 22, 28], np.float32) / 255
WHITE = np.array([0.97, 0.97, 0.96], np.float32)
F_TXT = "/usr/share/fonts/opentype/inter/InterDisplay-Black.otf"

# every shot of the reel, in order (source scene boundaries; flash / whip frames left out)
BOUNDS = [(0.00, 4.833), (4.833, 7.833), (8.067, 11.10), (11.10, 11.90), (11.90, 13.167), (13.167, 14.567),
          (14.567, 15.90), (15.90, 17.167), (17.167, 18.467), (18.467, 19.80), (19.80, 21.167), (21.167, 22.50),
          (22.533, 23.933), (23.933, 25.10), (25.50, 26.433), (26.433, 27.70), (27.70, 28.967), (28.967, 29.60),
          (29.60, 30.367), (30.367, 31.70), (31.70, 32.967), (32.967, 34.367), (34.367, 35.633), (35.633, 37.00),
          (37.00, 38.267), (38.267, 39.60), (39.60, 41.00), (41.033, 42.267), (42.267, 43.533), (43.533, 44.90),
          (44.933, 46.20), (46.20, 47.40), (47.533, 48.833), (48.833, 50.10)]
WORDS_AT = {0: "CAD DESIGN", 3: "CNC MILLING", 17: "GROOVING", 25: "DETAILING", 30: "FINISHED"}
TRANS_CYCLE = ["kick", "stack", "kick", "zoomtile"]
EXTRA = {1: 1, 2: 1, 14: 1}

SHOTS, t = [], 0.0
for i, (a, b) in enumerate(BOUNDS):
    a2, b2 = a + (0.04 if a > 0 else 0), b - 0.04
    beats = max(1, round((b2 - a2) / BEAT))
    beats += EXTRA.get(i, 0)  # a little more air for the fastest shots, so the end card lands on a bar
    word = WORDS_AT.get(i)
    tr = "open" if i == 0 else ("tiles" if word else TRANS_CYCLE[i % 4])
    sgn = 1 if i % 2 == 0 else -1
    cam = dict(s=(1.05, 1.12), cx=(0, 0), cy=(0, 0), r=(-0.5 * sgn, 0.3 * sgn), k=(0.02 * sgn, 0.0))
    SHOTS.append(dict(t=(t, t + beats * BEAT), src=(a2, b2), tr=tr, word=word, cam=cam, beats=beats))
    t += beats * BEAT
END_T = t
END_BEATS = 8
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


# ----------------------------------------------------------------- transitions (no flash, no whoosh)
TW = {"tiles": 0.36, "stack": 0.26, "zoomtile": 0.30, "kick": 0.0, "open": 0.0}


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


GX, GY = 6, 10  # transition grid: 180 x 192 px tiles


def trans(tr, a, b, t, p):
    p = clamp(p)
    if tr == "tiles":  # every tile flips (squash-and-grow) from A to B in a diagonal wave
        A, B = to_pil(frame_for(a, t)), to_pil(frame_for(b, t))
        out = Image.new("RGB", (W, H), (6, 6, 7))
        cw, ch = W // GX, H // GY
        for j in range(GY):
            for i in range(GX):
                dlag = (i + j) / (GX + GY - 2)
                q = ease_io((p - dlag * 0.45) / 0.55)
                src = A if q < 0.5 else B
                sc = abs(math.cos(math.pi * q))
                x0, y0 = i * cw, j * ch
                w2, h2 = max(1, int((cw - 4) * sc)), max(1, int((ch - 4) * sc))
                tile = src.crop((x0, y0, x0 + cw, y0 + ch)).resize((w2, h2), Image.BILINEAR)
                out.paste(tile, (x0 + (cw - w2) // 2, y0 + (ch - h2) // 2))
        o = to_np(out)
        if 0.05 < p < 0.95:  # faint grid lines while the wave runs
            k = math.sin(math.pi * p) * 0.5
            for i in range(1, GX): o[:, i * cw - 1:i * cw + 1] = o[:, i * cw - 1:i * cw + 1] * (1 - k) + RED * k
            for j in range(1, GY): o[j * ch - 1:j * ch + 1] = o[j * ch - 1:j * ch + 1] * (1 - k) + RED * k
        return o
    if tr == "stack":  # B slides in from the right as a card over A; A drifts left slower (parallax) and dims
        q = ease_io(p)
        A, B = frame_for(a, t), frame_for(b, t)
        ax = int(-0.3 * W * q)
        out = np.zeros_like(A) + 0.02
        if ax < 0: out[:, :W + ax] = A[:, -ax:]
        else: out = A.copy()
        out *= lerp(1.0, 0.45, q)
        bx = int(W * (1 - q))
        if bx < W:
            sh_w = 60
            xs = np.arange(max(bx - sh_w, 0), bx)
            if len(xs): out[:, xs] *= (1 - 0.6 * ((xs - (bx - sh_w)) / sh_w))[None, :, None]
            out[:, bx:] = B[:, :W - bx]
            out[:, bx:bx + 3] = RED
        return out
    if tr == "zoomtile":  # grid appears on A, camera dives into the centre tile, which holds B
        q = ease_io(p)
        zoom = math.exp(math.log(GX) * q)  # 1 -> GX: the centre tile becomes the full frame
        cw, ch = W / GX, H / GY
        cx, cy = W / 2, H / 2
        A = frame_for(a, t)
        Az = to_np(to_pil(A).transform((W, H), Image.AFFINE, (1 / zoom, 0, cx - cx / zoom, 0, 1 / zoom, cy - cy / zoom), Image.BILINEAR))
        out = Az * lerp(1, 0.5, q)
        tw_, th_ = int(cw * zoom), int(ch * zoom * GY / GX * (W / H) * (H / W))
        th_ = int(tw_ * H / W)
        if tw_ > 4:
            Bs = to_np(to_pil(frame_for(b, t)).resize((min(tw_, W), min(th_, H)), Image.BILINEAR))
            x0, y0 = (W - Bs.shape[1]) // 2, (H - Bs.shape[0]) // 2
            al = ease(p / 0.2)
            reg = out[y0:y0 + Bs.shape[0], x0:x0 + Bs.shape[1]]
            out[y0:y0 + Bs.shape[0], x0:x0 + Bs.shape[1]] = reg * (1 - al) + Bs * al
            if 0.1 < p and q < 0.95:
                out[y0:y0 + 2, x0:x0 + Bs.shape[1]] = RED; out[y0 + Bs.shape[0] - 2:y0 + Bs.shape[0], x0:x0 + Bs.shape[1]] = RED
                out[y0:y0 + Bs.shape[0], x0:x0 + 2] = RED; out[y0:y0 + Bs.shape[0], x0 + Bs.shape[1] - 2:x0 + Bs.shape[1]] = RED
        # grid lines on A, zooming with it
        k = math.sin(math.pi * min(p * 1.6, 1)) * 0.45
        if k > 0.02:
            for i in range(-GX, 2 * GX):
                x = int(cx + (i * cw - cx) * zoom)
                if 0 < x < W - 1: out[:, x - 1:x + 1] = out[:, x - 1:x + 1] * (1 - k) + WHITE * k * 0.6
        return out
    return frame_for(b, t)


# ----------------------------------------------------------------- words built from tiles, framed by crop marks
_fonts, _words = {}, {}


def font(p, s):
    if (p, s) not in _fonts: _fonts[(p, s)] = ImageFont.truetype(p, s)
    return _fonts[(p, s)]


TY = int(H * 0.79)
CELL = 14


def word_data(word):
    if word not in _words:
        size = 140
        while True:
            f = font(F_TXT, size); trk = size * 0.03
            total = sum(f.getlength(c) for c in word) + trk * (len(word) - 1)
            if total <= W * 0.82: break
            size -= 4
        l, tp, r, bt = f.getbbox("H")
        cap = bt - tp
        m = Image.new("L", (W, cap + 2 * CELL), 0); d = ImageDraw.Draw(m)
        x = (W - total) / 2
        for c in word:
            d.text((x, CELL - tp), c, font=f, fill=255)
            x += f.getlength(c) + trk
        mask = to_np(m)
        hh, ww = mask.shape
        ny, nx = hh // CELL + 1, ww // CELL + 1
        rnd = np.random.default_rng(len(word)).uniform(0, 1, (ny, nx))
        _words[word] = dict(mask=mask, cap=cap, x0=(W - total) / 2, total=total, rnd=rnd)
    return _words[word]


def word_overlay(img, t, t0, t1, word):
    d = t - t0
    hold = min(2.4, t1 - t0 - 0.4)
    if d < 0 or d > hold + 0.55: return img
    D = word_data(word); cap = D["cap"]; mask = D["mask"]; hh, ww = mask.shape
    ny, nx = D["rnd"].shape
    # per-cell on/off with a left->right diagonal wave plus jitter; each cell grows from its centre
    gy, gx = np.mgrid[0:ny, 0:nx].astype(np.float32)
    lag = (gx - D["x0"] / CELL) / max(D["total"] / CELL, 1) * 0.45 + gy * 0.01 + D["rnd"] * 0.12
    on = np.clip((d - 0.05 - lag) / 0.14, 0, 1) * (1 - np.clip((d - hold - lag * 0.6) / 0.12, 0, 1))
    cell = np.zeros((hh, ww), np.float32)
    yy_, xx_ = np.mgrid[0:hh, 0:ww]
    cy_, cx_ = yy_ // CELL, xx_ // CELL
    fy, fx = (yy_ % CELL) / CELL - 0.5, (xx_ % CELL) / CELL - 0.5
    s = on[cy_, cx_] * 0.5
    cell = ((np.abs(fy) <= s) & (np.abs(fx) <= s)).astype(np.float32)
    a = (mask * cell)[..., None]
    vis = ease_out(d / 0.3) * (1 - ease((d - hold - 0.15) / 0.4))
    y0 = TY - CELL
    band = np.exp(-((ROWS - (TY + cap / 2)) / 280) ** 2)[:, None, None]
    img = img * (1 - 0.42 * band * vis)
    full = np.zeros((H, W, 1), np.float32); full[y0:y0 + hh] = a
    sh = to_np(to_pil(full[..., 0]).resize((W // 4, H // 4)).filter(ImageFilter.GaussianBlur(4)).resize((W, H)))[..., None]
    img = img * (1 - 0.5 * np.clip(sh * 1.8, 0, 1))
    img = img * (1 - full) + full * WHITE
    # red crop marks at the corners of the word box
    cm = ease_out((d - 0.25) / 0.4) * (1 - ease_in((d - hold) / 0.3, 2))
    if cm > 0.01:
        L = int(34 * cm); pad = 26
        x0, x1 = int(D["x0"] - pad), int(D["x0"] + D["total"] + pad)
        ya, yb = int(TY - pad), int(TY + cap + pad)
        for (x, y, dx, dy) in ((x0, ya, 1, 1), (x1, ya, -1, 1), (x0, yb, 1, -1), (x1, yb, -1, -1)):
            xs = sorted((x, x + dx * L)); ys = sorted((y, y + dy * L))
            img[y - 2:y + 2, xs[0]:xs[1]] = RED
            img[ys[0]:ys[1], x - 2:x + 2] = RED
    return img


WORDS = []
for i, s in enumerate(SHOTS):
    if s["word"]:
        nxt = [o["t"][0] for o in SHOTS[i + 1:] if o["word"]]
        WORDS.append((s["t"][0] + 0.06, (nxt[0] if nxt else END_T), s["word"]))


# ----------------------------------------------------------------- end card: logo assembled from tiles
_logo = {}


def logo():
    if not _logo:
        for n in ("bar", "orchid", "spare"):
            _logo[n] = to_np(Image.open(os.path.join(LOGO, n + ".png")))
    return _logo


def blur(img, r):
    small = to_pil(img).resize((W // 4, H // 4), Image.BILINEAR).filter(ImageFilter.GaussianBlur(r / 4))
    return to_np(small.resize((W, H), Image.BILINEAR))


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
        return to_np(to_pil(a_).resize((tw_, th_), Image.LANCZOS))[..., None]
    mt = np.clip(up(L["orchid"]) + up(L["spare"]), 0, 1)
    mb = up(L["bar"])
    C2 = 12
    yy_, xx_ = np.mgrid[0:th_, 0:tw_]
    cy_, cx_ = yy_ // C2, xx_ // C2
    rnd = np.random.default_rng(7).uniform(0, 1, (th_ // C2 + 1, tw_ // C2 + 1))
    lag = cx_ / (tw_ / C2) * 0.7 + rnd[cy_, cx_] * 0.25
    on = np.clip((u - 0.6 - lag) / 0.15, 0, 1)
    fy, fx = (yy_ % C2) / C2 - 0.5, (xx_ % C2) / C2 - 0.5
    cell = ((np.abs(fy) <= on * 0.5) & (np.abs(fx) <= on * 0.5)).astype(np.float32)[..., None]
    lagb = cx_ / (tw_ / C2) * 0.35 + rnd[cy_, cx_] * 0.15
    onb = np.clip((u - 1.4 - lagb) / 0.12, 0, 1)
    cellb = ((np.abs(fy) <= onb * 0.5) & (np.abs(fx) <= onb * 0.5)).astype(np.float32)[..., None]
    gx = np.arange(tw_, dtype=np.float32)[None, :, None] + np.arange(th_, dtype=np.float32)[:, None, None] * 0.6
    gl = np.exp(-((gx - lerp(-200, tw_ + 200, ease((u - 2.6) / 0.9))) / 45) ** 2) * 0.35
    reg = img[oy:oy + th_, ox:ox + tw_]
    reg = reg * (1 - mt * cell) + mt * cell * (WHITE + gl)
    reg = reg * (1 - mb * cellb) + mb * cellb * (RED + gl * 0.5)
    img[oy:oy + th_, ox:ox + tw_] = reg
    # crop marks frame the logo
    cm = ease_out((u - 0.3) / 0.5)
    if cm > 0.01:
        Lm = int(44 * cm); pad = 40
        x0, x1, ya, yb = ox - pad, ox + tw_ + pad, oy - pad, oy + th_ + pad
        for (x, y, dx, dy) in ((x0, ya, 1, 1), (x1, ya, -1, 1), (x0, yb, 1, -1), (x1, yb, -1, -1)):
            xs = sorted((x, x + dx * Lm)); ys = sorted((y, y + dy * Lm))
            img[y - 2:y + 2, xs[0]:xs[1]] = RED
            img[ys[0]:ys[1], x - 2:x + 2] = RED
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
    print(f"duration {DUR:.2f}s end {END_T:.2f}s beats {[s['beats'] for s in SHOTS]}")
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
