#!/usr/bin/env python3
"""Orchid Spare Parts - spot #7 "Silhouette" (transfer frame for HLP cigarette packing machine).

The part's own outline (lifted from the CAD screen) is the motif: it opens as a window between
shots, traces itself in red on the end card and becomes the frame the logo rises out of.
Editorial left-aligned process words rise out of a clip line as outlines and fill solid; transitions
are silhouette iris, whip pan, luma-matte dissolve and staggered triptych panels, cut to a 118 BPM
cinematic house score. Original colour tone is kept; the operator shots and handheld part shots
are left out.
usage: render.py SOURCE.mp4 WORKDIR OUT_SILENT.mp4 LOGO_DIR SILHOUETTE.png [preview t,..]
"""
import math, os, subprocess, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SRC, WORK, OUT, LOGO, SIL = sys.argv[1:6]
W, H, FPS = 1080, 1920, 30
SW, SH = 720, 1280
BEAT = 60 / 118
RED = np.array([196, 22, 28], np.float32) / 255
WHITE = np.array([0.97, 0.97, 0.96], np.float32)
F_BIG = "/usr/share/fonts/opentype/inter/InterDisplay-ExtraBold.otf"

C = dict
# (beats, src_a, src_b, transition_in, word, camera)
SHOT_LIST = [
    (4, 0.10, 2.75, "open", "CAD DESIGN", C(s=(1.18, 1.32), cx=(10, 30), cy=(60, 40), r=(-1.0, 0.4), k=(0.03, 0.0))),
    (4, 9.70, 11.40, "shape", "CNC MILLING", C(s=(1.15, 1.30), cx=(-10, 10), cy=(60, 80), r=(0.8, -0.4), kx=(0.03, 0.0))),
    (4, 11.40, 12.95, "pan", None, C(s=(1.55, 1.70), cx=(-40, -30), cy=(170, 180), r=(-0.6, 0.6), k=(-0.02, 0.0))),
    (4, 16.80, 20.20, "luma", None, C(s=(1.20, 1.34), cx=(0, -10), cy=(40, 60), r=(0.8, -0.4), kx=(0.02, -0.01))),
    (4, 20.50, 24.50, "split", None, C(s=(1.20, 1.32), cx=(10, 0), cy=(80, 100), r=(-0.8, 0.5), k=(0.03, 0.0))),
    (4, 24.75, 26.10, "shape", "POCKET MILLING", C(s=(1.15, 1.30), cx=(0, 10), cy=(20, 40), r=(-1.0, 0.4), k=(0.02, 0.0))),
    (4, 26.30, 28.50, "pan", None, C(s=(1.15, 1.28), cx=(0, 0), cy=(0, 30), r=(0.8, -0.6), kx=(0.03, 0.0))),
    (4, 28.70, 30.35, "luma", "PROFILING", C(s=(1.18, 1.32), cx=(0, 10), cy=(60, 80), r=(-0.8, 0.5), k=(0.03, 0.0))),
    (4, 26.90, 28.50, "split", None, C(s=(1.60, 1.78), cx=(40, 60), cy=(200, 210), r=(1.0, -0.4), kx=(0.02, 0.0))),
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
        if 0 <= d < 0.35:
            a = math.exp(-d * 11); dx += a * 4 * math.sin(d * 80); dy += a * 6 * math.sin(d * 61 + 1)
    return dx, dy


yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
RAD = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 * 0.8 + ((yy - H / 2) / (H / 2)) ** 2)
VIGN = (1 - 0.38 * np.clip(RAD - 0.45, 0, 1) ** 1.5)[..., None].astype(np.float32)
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


# ----------------------------------------------------------------- silhouette of the part
SILIM = Image.open(SIL).convert("L")
SIL_W, SIL_H = SILIM.size


def sil_mask(cx, cy, height, ang=0.0):
    """silhouette rendered into an output-size mask, centred at (cx, cy), `height` px tall, rotated ang deg"""
    s = height / SIL_H
    c, si = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    a_, b_ = c / s, si / s
    d_, e_ = -si / s, c / s
    data = (a_, b_, SIL_W / 2 - a_ * cx - b_ * cy, d_, e_, SIL_H / 2 - d_ * cx - e_ * cy)
    return SILIM.transform((W, H), Image.AFFINE, data, Image.BILINEAR)


def edge_of(m, w=5):
    return to_np(m.filter(ImageFilter.MaxFilter(w))) - to_np(m)


# ----------------------------------------------------------------- transitions (no flash, no whoosh)
TW = {"shape": 0.36, "pan": 0.22, "luma": 0.34, "split": 0.34, "open": 0.0}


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


def shift(img, dx):
    dx = int(round(dx)); out = np.zeros_like(img)
    if dx >= 0: out[:, dx:] = img[:, :W - dx] if dx < W else 0
    else: out[:, :W + dx] = img[:, -dx:]
    return out


def trans(tr, a, b, t, p):
    p = clamp(p)
    if tr == "shape":  # B opens inside the part's silhouette, which grows and turns until it fills the frame
        A, B = frame_for(a, t), frame_for(b, t)
        q = ease_io(p)
        hgt = H * lerp(0.05, 6.5, q ** 2.2)
        m = sil_mask(W / 2, H * 0.48, hgt, lerp(-35, 0, q))
        mm = np.maximum(to_np(m)[..., None], ease((p - 0.78) / 0.22))
        out = A * (1 - mm) * lerp(1, 0.6, q) + B * mm
        if p < 0.8:
            e = edge_of(m, 7)[..., None] * (1 - ease((p - 0.55) / 0.25))
            out = out * (1 - e) + RED * e
        return out
    if tr == "pan":  # whip pan: both shots travel left together, motion blurred
        A, B = frame_for(a, t), frame_for(b, t)
        S = np.concatenate([A, B], 1)
        acc = 0
        spd = 6 * p * (1 - p)
        for k in np.linspace(-1, 1, 7):
            o = clamp(ease_io(p) + k * 0.045 * spd)
            x = int(o * W)
            acc = acc + S[:, x:x + W]
        return acc / 7
    if tr == "luma":  # B's highlights burn through first, then mids, then shadows
        A, B = frame_for(a, t), frame_for(b, t)
        lum = (B * np.array([0.3, 0.59, 0.11], np.float32)).sum(2, keepdims=True)
        thr = lerp(1.15, -0.3, ease_io(p))
        k = np.clip((lum - thr) / 0.18, 0, 1)
        return A * (1 - k) + B * k
    if tr == "split":  # three vertical panels: B slides in staggered, alternating from top and bottom
        A, B = frame_for(a, t), frame_for(b, t)
        A = A * lerp(1, 0.55, ease(p))
        out = A.copy()
        n = 3
        for j in range(n):
            q = ease_out((p - j * 0.14) / 0.6, 3)
            if q <= 0: continue
            x0, x1 = j * W // n, (j + 1) * W // n
            off = int((1 - q) * H) * (1 if j % 2 == 0 else -1)
            col = np.roll(B[:, x0:x1], off, axis=0)
            mask = np.ones((H, 1, 1), np.float32)
            if off > 0: mask[:off] = 0
            elif off < 0: mask[H + off:] = 0
            out[:, x0:x1] = out[:, x0:x1] * (1 - mask) + col * mask
            if 0 < q < 1:
                edge_y = off if off > 0 else H + off
                y0, y1 = max(edge_y - 3, 0), min(edge_y + 3, H)
                out[y0:y1, x0:x1] = RED
        return out
    return frame_for(b, t)


# ----------------------------------------------------------------- editorial words: rise out of a clip line, outline -> solid
_fonts, _layout = {}, {}


def font(p, s):
    if (p, s) not in _fonts: _fonts[(p, s)] = ImageFont.truetype(p, s)
    return _fonts[(p, s)]


TX = 120   # left margin of the words
TY = 230   # top of the text block


def layout(word):
    if word not in _layout:
        lines = word.split()
        size = 200
        while max(font(F_BIG, size).getlength(l) + 0.02 * size * len(l) for l in lines) > W * 0.78:
            size -= 4
        f = font(F_BIG, size)
        l, tp, r, bt = f.getbbox("HG")
        lh = bt - tp
        out = []
        for li, ln in enumerate(lines):
            glyphs, x = [], 0.0
            for ch in ln:
                adv = f.getlength(ch)
                if ch != " ":
                    sol = Image.new("L", (int(adv + 16), lh + 16), 0)
                    ImageDraw.Draw(sol).text((8, 8 - tp), ch, font=f, fill=255)
                    ol = Image.new("L", sol.size, 0)
                    ImageDraw.Draw(ol).text((8, 8 - tp), ch, font=f, fill=255, stroke_width=3, stroke_fill=255)
                    ol = Image.fromarray(np.clip(np.asarray(ol).astype(int) - np.asarray(sol.filter(ImageFilter.MinFilter(5))).astype(int), 0, 255).astype(np.uint8))
                    glyphs.append((x, sol, ol))
                x += adv + 0.02 * size
            out.append(dict(glyphs=glyphs, width=x, y=TY + li * int(lh * 1.12)))
        _layout[word] = dict(lines=out, lh=lh)
    return _layout[word]


def word_overlay(img, t, t0, t1, word):
    d = t - t0
    hold = min(2.4, t1 - t0 - 0.4)
    if d < 0 or d > hold + 0.5: return img
    L = layout(word); lh = L["lh"]
    sol_m = Image.new("L", (W, H), 0); out_m = Image.new("L", (W, H), 0)
    n_all = sum(len(l["glyphs"]) for l in L["lines"])
    k = 0
    maxw = max(l["width"] for l in L["lines"])
    fill_x = lerp(-60, maxw + 60, ease_io((d - 0.45) / 0.6))
    for li, line in enumerate(L["lines"]):
        box_y = line["y"] - 8
        for gx, sol, ol in line["glyphs"]:
            rise = ease_out((d - 0.05 - k * 0.028 - li * 0.08) / 0.5, 4)
            fall = ease_in((d - hold - k * 0.015) / 0.32, 3)
            dy = int((1 - rise) * (lh + 20)) + int(fall * (lh + 20))
            k += 1
            if dy >= lh + 16: continue
            # clip to the line box: crop the glyph's visible top part
            vis_h = sol.height - dy
            if vis_h <= 0: continue
            px, py = int(TX + gx - 8), box_y + dy
            sol_c, ol_c = sol.crop((0, 0, sol.width, vis_h)), ol.crop((0, 0, ol.width, vis_h))
            # left->right fill: solid where x < fill_x
            fx = int(clamp(fill_x - (gx - 8), 0, sol.width))
            if fx > 0: sol_m.paste(sol_c.crop((0, 0, fx, vis_h)), (px, py), sol_c.crop((0, 0, fx, vis_h)))
            if fx < sol.width: out_m.paste(ol_c.crop((fx, 0, sol.width, vis_h)), (px + fx, py), ol_c.crop((fx, 0, sol.width, vis_h)))
    s = to_np(sol_m)[..., None]; o = to_np(out_m)[..., None]
    vis = ease_out(d / 0.3) * (1 - ease((d - hold - 0.1) / 0.4))
    # top shade for legibility
    blk_h = len(L["lines"]) * lh * 1.12
    band = np.clip(1 - (ROWS - (TY + blk_h + 120)) / 380, 0, 1)[:, None, None] ** 1.5
    img = img * (1 - 0.42 * band * vis)
    sh = to_np(sol_m.resize((W // 4, H // 4)).filter(ImageFilter.GaussianBlur(5)).resize((W, H)))[..., None]
    img = img * (1 - 0.5 * np.clip(sh * 1.6, 0, 1))
    a = np.clip(s + o, 0, 1)
    img = img * (1 - a) + a * WHITE
    # red bar on the left of the block grows down, retracts up on exit
    grow = ease_out((d - 0.0) / 0.5, 3) * (1 - ease_in((d - hold) / 0.35, 2))
    bh = int(blk_h * grow)
    if bh > 2:
        img[TY:TY + bh, TX - 52:TX - 40] = RED
    return img


WORDS = []
for i, s in enumerate(SHOTS):
    if s["word"]:
        nxt = [o["t"][0] for o in SHOTS[i + 1:] if o["word"]]
        WORDS.append((s["t"][0] + 0.06, (nxt[0] if nxt else END_T), s["word"]))


# ----------------------------------------------------------------- end card: silhouette traces itself, logo rises
_logo = {}


def logo():
    if not _logo:
        for n in ("bar", "orchid", "spare"):
            _logo[n] = to_np(Image.open(os.path.join(LOGO, n + ".png")))
        m = sil_mask(W / 2, H * 0.46, H * 0.52, 0)
        _logo["sil"] = to_np(m)[..., None]
        _logo["edge"] = edge_of(m, 7)[..., None]
        ys_, xs_ = np.where(to_np(m) > 0.5)
        _logo["ang"] = ((np.arctan2(yy - ys_.mean(), xx - xs_.mean()) + math.pi / 2) % (2 * math.pi))[..., None]
    return _logo


def end_frame(t):
    u = t - END_T
    last = len(SHOTS) - 1
    a, b = SHOTS[last]["src"]
    fr = sample(last, lerp(b - 0.6, b, clamp(u / 4.0)))
    q = quad(lerp(1.78, 1.95, clamp(u / 4.0)), 60, 210, lerp(-0.4, 0.4, clamp(u / 4.0)), 0.02, 0)
    im = Image.fromarray(fr).transform((W, H), Image.QUAD, [c for pt in q for c in pt], Image.BICUBIC)
    sharp = to_np(im)
    blur = to_np(im.resize((W // 6, H // 6), Image.BILINEAR).filter(ImageFilter.GaussianBlur(5)).resize((W, H), Image.BILINEAR))
    bl = ease_io(u / 0.7)
    L = logo()
    # silhouette window: sharp footage inside the part's outline, dark blur outside
    win_a = ease_out(u / 0.6) * (1 - ease((u - 1.3) / 0.5))
    bg = (sharp * (1 - bl) + blur * bl) * lerp(1.0, 0.2, bl)
    img = bg * (1 - L["sil"] * win_a) + sharp * L["sil"] * win_a
    sweep = 2 * math.pi * ease_io(u / 1.1)
    e = L["edge"] * (L["ang"] <= sweep) * (1 - ease((u - 1.4) / 0.5))
    img = img * (1 - e) + RED * e
    # logo
    lh, lw = L["bar"].shape
    sc = lerp(1.0, 1.035, ease(u / 4.0)) * 1.08
    tw_, th_ = min(int(lw * sc), W - 40), int(lh * sc)
    ox, oy = (W - tw_) // 2, int(H * 0.47) - th_ // 2

    def up(a_):
        return to_np(to_pil(a_).resize((tw_, th_), Image.LANCZOS))[..., None]
    mo, ms, mb = up(L["orchid"]), up(L["spare"]), up(L["bar"])
    r1 = ease_out((u - 1.35) / 0.55, 4)
    dy = int((1 - r1) * th_ * 0.9)
    mo2 = np.zeros_like(mo)
    if r1 > 0:
        mo2[:th_ - dy] = mo[dy:] if dy > 0 else mo  # rises out of the baseline (clipped)
    r2 = ease_out((u - 1.75) / 0.6, 3)
    dx = int((1 - r2) * -60)
    ms2 = np.roll(ms, dx, axis=1) * r2
    pb = ease_out((u - 1.55) / 0.5, 4)
    bx = np.where((mb[..., 0] > 0.05).any(0))[0]
    bm = mb.copy()
    if len(bx):
        bm[:, int(bx[0] + (bx[-1] - bx[0] + 2) * pb):] = 0
    xs = np.arange(tw_, dtype=np.float32)[None, :, None]
    gx = xs + np.arange(th_, dtype=np.float32)[:, None, None] * 0.6
    gl = np.exp(-((gx - lerp(-200, tw_ + 200, ease((u - 2.5) / 0.9))) / 45) ** 2) * 0.35
    mt = np.clip(mo2 + ms2, 0, 1)
    reg = img[oy:oy + th_, ox:ox + tw_]
    reg = reg * (1 - mt) + mt * (WHITE + gl)
    reg = reg * (1 - bm) + (RED + gl * 0.5) * bm
    img[oy:oy + th_, ox:ox + tw_] = reg
    rl = int(280 * ease_out((u - 2.1) / 0.7))
    if rl > 1:
        y = oy + th_ + 50
        img[y:y + 2, W // 2 - rl:W // 2 + rl] = img[y:y + 2, W // 2 - rl:W // 2 + rl] * 0.3 + RED * 0.7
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
    if len(sys.argv) > 7 and sys.argv[6] == "preview":
        for tt in [float(x) for x in sys.argv[7].split(",")]:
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
