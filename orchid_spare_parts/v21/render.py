#!/usr/bin/env python3
"""Orchid Spare Parts - spot #20 "Carousel" (factory tour, full reel re-edit, people kept, no on-screen text).

The film is a walk through the plant, department by department, so each department change is a
carousel: the frame pulls back into a card in a row of cards floating in depth (the shot before,
the current one, the next department and the one after), the row slides one card across with the
side cards smaller and darker, and the next card pushes in until it fills the frame. A thin red
bar sits under the centre card while the row moves. Other cuts are a shear (the frame splits at
the middle, the halves slide apart in opposite directions over the next shot) or a hard cut with
a punch-in on the beat. At the end the row slides onto a card with the real logo. No labels, as
asked. 120 BPM synthwave score. The whole reel is kept in order and in its original colour; only
the source's two whip-blur frames, its fade to black and its old logo slate are dropped. Each
shot is retimed slightly to whole beats.
usage: render.py SOURCE.mp4 WORKDIR OUT_SILENT.mp4 LOGO_DIR [preview t,..]
"""
import math, os, subprocess, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SRC, WORK, OUT, LOGO = sys.argv[1:5]
W, H, FPS = 1080, 1920, 30
SW, SH = 720, 1280
BEAT = 60 / 120
RED = np.array([196, 22, 28], np.float32) / 255
WHITE = np.array([0.97, 0.97, 0.96], np.float32)

# every shot of the reel, in order (two whip-blur frames, the fade to black and the old slate left out)
CUTS = [0, 4.217, 9.783, 11.267, 12.767, 14.167, 15.70, 17.267, 18.767, 20.283, 21.783, 23.333, 24.70, 26.267,
        27.733, 29.267, 30.733, 32.267, 33.767, 35.25, 36.833, 38.267, 39.817, 41.567, 43.42]
BOUNDS = list(zip(CUTS, CUTS[1:])) + [
    (43.55, 44.233), (44.233, 45.75), (45.75, 47.283), (47.283, 48.80), (48.80, 50.317), (50.317, 51.55),
    (51.55, 53.233), (53.233, 53.95), (54.30, 54.90), (54.90, 56.283), (56.283, 57.75), (57.75, 59.25),
    (59.25, 60.70), (60.70, 62.25), (62.25, 63.767), (63.767, 65.15)]
SECTIONS = {3, 19, 24, 34}   # machining floor, laser cutting, assembly hall, store department
EXTRA = {1: 2, 30: 1, 37: 1, 39: 1}       # nudges so each department lands on a bar
TRANS_CYCLE = ["kick", "shear", "kick", "kick"]

SHOTS, t = [], 0.0
for i, (a, b) in enumerate(BOUNDS):
    a2, b2 = a + (0.04 if a > 0 else 0), b - 0.04
    beats = max(1, int(math.floor((b2 - a2) / BEAT + 0.5))) + EXTRA.get(i, 0)
    sec = i in SECTIONS
    tr = "open" if i == 0 else ("carousel" if sec else TRANS_CYCLE[i % 4])
    sgn = 1 if i % 2 == 0 else -1
    mode = i % 3
    if mode == 0:
        cam = dict(s=(1.05, 1.12), cx=(-12 * sgn, 12 * sgn), cy=(4, -4), r=(-0.5 * sgn, 0.4 * sgn), k=(0.02 * sgn, -0.01 * sgn))
    elif mode == 1:
        cam = dict(s=(1.11, 1.05), cx=(0, 0), cy=(-12, 12), r=(0.4 * sgn, -0.3 * sgn), kx=(0.02 * sgn, -0.015 * sgn))
    else:
        cam = dict(s=(1.07, 1.10), cx=(16 * sgn, -16 * sgn), cy=(0, 0), r=(0.2 * sgn, -0.3 * sgn), k=(-0.025 * sgn, 0.02 * sgn))
    SHOTS.append(dict(t=(t, t + beats * BEAT), src=(a2, b2), tr=tr, sec=sec, cam=cam, beats=beats))
    t += beats * BEAT
END_T = t
END_BEATS = 12
DUR = END_T + END_BEATS * BEAT
NF = int(round(DUR * FPS))
HITS = [s["t"][0] for s in SHOTS if s["sec"]] + [END_T]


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
PX, PY = xx - W / 2, yy - H / 2
PR = np.sqrt(PX ** 2 + PY ** 2)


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
TW = {"carousel": 0.6, "shear": 0.24, "kick": 0.0, "open": 0.0}
XS = np.arange(W, dtype=np.float32)[None, :]
YS = np.arange(H, dtype=np.float32)[:, None]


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


def still(i, at_end):
    """a plain still of shot i (its last or first frame), full frame, for the side cards."""
    if i < 0 or i >= len(SHOTS): return None
    a, b = SHOTS[i]["src"]
    fr = sample(i, b if at_end else a)
    return to_np(Image.fromarray(fr).resize((W, H), Image.BILINEAR))


def carousel(cards, p):
    """cards: images for row slots -1, 0, 1, 2 (None = empty). Slot 0 is centred at p=0, slot 1 at p=1."""
    if p < 0.33: s = lerp(1.0, 0.54, ease_io(p / 0.33))
    elif p < 0.67: s = 0.54
    else: s = lerp(0.54, 1.0, ease_io((p - 0.67) / 0.33))
    sl = ease_io((p - 0.22) / 0.56)
    centre = cards[1] if sl < 0.5 else cards[2]
    small = to_np(to_pil(centre).resize((27, 48), Image.BILINEAR).filter(ImageFilter.GaussianBlur(2)).resize((W, H), Image.BILINEAR))
    out = small * 0.2 + 0.015
    cw0 = W * s
    order = sorted(range(4), key=lambda k: -abs((k - 1) - sl))    # far cards first
    for k in order:
        img = cards[k]
        if img is None: continue
        off = (k - 1) - sl
        dz = 1 - 0.12 * min(abs(off), 2)
        cw, ch = int(cw0 * dz), int(H * s * dz)
        if cw < 4: continue
        cx = W / 2 + off * cw0 * 1.1
        x0, y0 = int(cx - cw / 2), int(H / 2 - ch / 2)
        if x0 >= W or x0 + cw <= 0: continue
        card = to_np(to_pil(img).resize((cw, ch), Image.BILINEAR)) * (1 - 0.4 * min(abs(off), 1.5) / 1.5)
        # soft drop shadow
        sx0, sx1 = max(x0 + 10, 0), min(x0 + cw + 24, W); sy0, sy1 = max(y0 + 18, 0), min(y0 + ch + 30, H)
        if sx1 > sx0 and sy1 > sy0: out[sy0:sy1, sx0:sx1] *= 0.55
        cx0, cx1 = max(x0, 0), min(x0 + cw, W)
        out[y0:y0 + ch, cx0:cx1] = card[:, cx0 - x0:cx1 - x0]
        if s < 0.999:     # hairline edge
            e = 0.35 * (1 - s) / 0.46
            for sl_ in (np.s_[y0:y0 + 2, cx0:cx1], np.s_[y0 + ch - 2:y0 + ch, cx0:cx1]):
                out[sl_] = out[sl_] * (1 - e) + WHITE * e
    # red bar under the centre slot while the row is pulled back
    a = clamp((0.54 - s) / 0.0001 + 1) if s <= 0.54 + 1e-6 else clamp(1 - (s - 0.54) / 0.12)
    if a > 0.01:
        bw = int(W * 0.54 * 0.28 * (0.4 + 0.6 * a)); by = int(H / 2 + H * 0.54 / 2 + 46)
        out[by:by + 6, W // 2 - bw // 2:W // 2 + bw // 2] = out[by:by + 6, W // 2 - bw // 2:W // 2 + bw // 2] * (1 - a) + RED * a
    return out


def shear(A, B, p):
    q = ease_io(p)
    out = B.copy()
    dx = int(q * W * 1.02); mid = H // 2
    if dx < W:
        out[:mid, :W - dx] = A[:mid, dx:]            # top half slides left
        out[mid:, dx:] = A[mid:, :W - dx]            # bottom half slides right
        out[mid - 2:mid + 2] = out[mid - 2:mid + 2] * 0.2 + RED * 0.8
        if dx > 0:
            out[:mid, max(W - dx - 30, 0):W - dx] *= np.linspace(1, 0.6, min(30, W - dx))[None, :, None]
            out[mid:, dx:dx + 30] *= np.linspace(0.6, 1, min(30, W - dx))[None, :, None]
    return out


def trans(tr, a, b, t, p):
    p = clamp(p)
    if tr == "carousel":
        A = frame_for(a, t) if p < 0.67 else still(a, True)
        B = frame_for(b, t) if p > 0.33 else still(b, False)
        return carousel([still(a - 1, True), A, B, still(b + 1, False)], p)
    if tr == "shear":
        A = frame_for(a, t); B = frame_for(b, t, lerp(1.08, 1.0, ease_out(p)))
        return shear(A, B, p)
    return frame_for(b, t)


# ----------------------------------------------------------------- end card
_logo = {}


def logo():
    if not _logo:
        for n in ("bar", "orchid", "spare"):
            _logo[n] = to_np(Image.open(os.path.join(LOGO, n + ".png")))
    return _logo


def blur(img, r):
    small = to_pil(img).resize((W // 4, H // 4), Image.BILINEAR).filter(ImageFilter.GaussianBlur(r / 4))
    return to_np(small.resize((W, H), Image.BILINEAR))






def logo_card(u, bg):
    L = logo()
    lh, lw = L["bar"].shape
    sc = 1.08 * lerp(1.0, 1.03, ease(u / 6))
    tw_, th_ = min(int(lw * sc), W - 40), int(lh * sc)
    ox, oy = (W - tw_) // 2, int(H * 0.47) - th_ // 2

    def up(a_):
        return to_np(to_pil(a_).resize((tw_, th_), Image.LANCZOS))
    mt = np.clip(up(L["orchid"]) + up(L["spare"]), 0, 1)
    mb = up(L["bar"])
    pb = ease_out((u - 1.3) / 0.45, 3)
    bys, bxs = np.nonzero(mb > 0.05)
    bx0, bx1 = bxs.min(), bxs.max() + 1
    cols = np.arange(tw_, dtype=np.float32)[None, :]
    a2 = (mb * np.clip(bx0 + (bx1 - bx0) * pb - cols + 0.5, 0, 1))[..., None]     # bar grows left to right
    a1 = mt[..., None]
    gx = cols[..., None] + np.arange(th_)[:, None, None] * 0.6
    gl = np.exp(-((gx - lerp(-200, tw_ + 200, ease((u - 2.3) / 0.9))) / 45) ** 2) * 0.35
    card = bg.copy()
    reg = card[oy:oy + th_, ox:ox + tw_]
    shd = to_np(to_pil(np.clip(a1[..., 0] + a2[..., 0], 0, 1)).filter(ImageFilter.GaussianBlur(6)))[..., None]
    reg = reg * (1 - 0.5 * np.roll(shd, 6, 0))
    reg = reg * (1 - a1) + a1 * (WHITE + gl)
    reg = reg * (1 - a2) + a2 * (RED + gl * 0.5)
    card[oy:oy + th_, ox:ox + tw_] = reg
    return card



def end_frame(t):
    u = t - END_T
    last = len(SHOTS) - 1
    a, b = SHOTS[last]["src"]
    fr = sample(last, b)
    q = quad(lerp(1.10, 1.16, clamp(u / 5)), 0, 0, lerp(-0.3, 0.3, clamp(u / 5)), 0.02, 0)
    sharp = to_np(Image.fromarray(fr).transform((W, H), Image.QUAD, [c for pt in q for c in pt], Image.BICUBIC))
    bg = blur(sharp, 44) * 0.16
    if u < 1.2:                                     # the row slides from the last shot onto the logo card
        card = logo_card(max(u - 1.2, -5), bg)
        return carousel([still(last - 1, True), sharp, card, None], u / 1.2)
    card = logo_card(u - 1.2, bg)
    return card * (1 - ease((u - (END_BEATS * BEAT - 0.6)) / 0.6))


# ----------------------------------------------------------------- assembly
def render_frame(n):
    t = n / FPS
    if t < END_T:
        img = footage(t) * VIGN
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
    print("cut beats", [round(s['t'][0] / BEAT) for s in SHOTS], "sections", [round(s['t'][0] / BEAT) for s in SHOTS if s['sec']])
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





