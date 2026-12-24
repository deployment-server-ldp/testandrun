#!/usr/bin/env python3
"""Orchid Spare Parts - spot #17 "Louvre" (full reel re-edit, people kept, no on-screen text).

The frame is a wall of vertical louvre slats: at each section change the slats turn one after
another in 3D, left to right, each edge turning toward the camera with a thin red rim, and the
next shot is printed on their backs. Other cuts are a rack (the new shot slides up as a card
over the old one, which lifts more slowly behind it) or a hard cut with a punch-in on the beat.
At the end the slats turn once more onto a dark card with the real logo. No labels, as asked.
140 BPM half-time cinematic trap score. The whole reel is kept in order and in its original
colour; only the source's white flashes, its blend frames, its fade to white and its old logo
slate are dropped. Each shot is retimed slightly to whole beats.
usage: render.py SOURCE.mp4 WORKDIR OUT_SILENT.mp4 LOGO_DIR [preview t,..]
"""
import math, os, subprocess, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SRC, WORK, OUT, LOGO = sys.argv[1:5]
W, H, FPS = 1080, 1920, 30
SW, SH = 720, 1280
BEAT = 60 / 140
RED = np.array([196, 22, 28], np.float32) / 255
WHITE = np.array([0.97, 0.97, 0.96], np.float32)

# every shot of the reel, in order (source flashes / blends / fade / old slate left out)
BOUNDS = [(0.00, 2.78), (2.90, 5.58), (5.85, 8.70), (8.98, 11.92), (12.12, 14.62), (14.95, 17.58),
          (17.63, 20.60), (20.60, 23.58)]
SECTIONS = {2, 4, 6}   # coolant milling, CAD, finished part in hand
TRANS_CYCLE = ["kick", "rack"]
EXTRA = {}

SHOTS, t = [], 0.0
for i, (a, b) in enumerate(BOUNDS):
    a2, b2 = a + (0.04 if a > 0 else 0), b - 0.04
    beats = max(2, 2 * round((b2 - a2) / BEAT / 2)) + EXTRA.get(i, 0)
    sec = i in SECTIONS
    tr = "open" if i == 0 else ("louvre" if sec else TRANS_CYCLE[(i // 2) % 2] if i % 2 else "kick")
    sgn = 1 if i % 2 == 0 else -1
    mode = i % 3
    if mode == 0:
        cam = dict(s=(1.05, 1.13), cx=(-12 * sgn, 12 * sgn), cy=(4, -4), r=(-0.5 * sgn, 0.4 * sgn), k=(0.025 * sgn, -0.01 * sgn))
    elif mode == 1:
        cam = dict(s=(1.12, 1.05), cx=(0, 0), cy=(-12, 12), r=(0.4 * sgn, -0.3 * sgn), kx=(0.02 * sgn, -0.015 * sgn))
    else:
        cam = dict(s=(1.07, 1.11), cx=(18 * sgn, -18 * sgn), cy=(0, 0), r=(0.2 * sgn, -0.3 * sgn), k=(-0.03 * sgn, 0.02 * sgn))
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
TW = {"louvre": 0.42, "rack": 0.24, "kick": 0.0, "open": 0.0}
XS = np.arange(W, dtype=np.float32)[None, :]
YS = np.arange(H, dtype=np.float32)[:, None]
NSL = 8
SLW = W / NSL
GAP = np.array([0.03, 0.03, 0.035], np.float32)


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


def louvre(A, B, p, spread=0.45):
    """NSL vertical slats turn about their own vertical axes, left to right; A on the front, B on the back."""
    x = np.arange(W, dtype=np.float32)
    j = np.minimum((x // SLW).astype(np.int32), NSL - 1)
    c = (j + 0.5) * SLW
    lag = j / (NSL - 1) * spread
    pj = np.clip((p - lag) / (1 - spread), 0, 1)
    pj = np.where(pj < 0.5, 4 * pj ** 3, 1 - (-2 * pj + 2) ** 3 / 2)
    phi = np.pi * pj
    cs = np.abs(np.cos(phi)) + 1e-4
    sn = np.sin(phi)
    rel = (x - c) / (SLW / 2)                       # -1..1 across the slat
    rn = rel / cs                                   # position on the slat's own face
    valid = np.abs(rn) <= 1.0
    back = phi > np.pi / 2
    u = np.clip(c + (x - c) / cs, 0, W - 1).astype(np.int32)
    # the edge turning toward the camera grows taller (perspective), the other shrinks
    s = 1 + 0.10 * sn * rn * np.where(back, -1, 1)
    yy = H / 2 + (YS - H / 2) / s[None, :]
    vy = (yy >= 0) & (yy <= H - 1)
    yi = np.clip(yy, 0, H - 1).astype(np.int32)
    ui = np.broadcast_to(u[None, :], (H, W))
    fa = A[yi, ui]; fb = B[yi, ui]
    out = np.where(back[None, :, None], fb, fa)
    shade = (0.5 + 0.5 * cs) * (1 + 0.12 * sn * rn * np.where(back, -1, 1))
    out = out * shade[None, :, None]
    rim = ((np.abs(rn) > 0.93) & (sn > 0.08))[None, :, None] & np.ones((H, 1, 1), bool)
    out = np.where(rim, RED * (0.7 + 0.3 * np.abs(sn))[None, :, None], out)
    ok = (valid[None, :] & vy)[..., None]
    return np.where(ok, out, GAP)


def seams(img, t):
    """after a louvre hit the slat seams stay visible for a moment as hairlines, then fade."""
    for ti in HITS[:-1]:
        d = t - ti
        if 0 <= d < 0.9:
            a = 0.35 * (1 - ease(d / 0.9))
            for k in range(1, NSL):
                x0 = int(k * SLW)
                img[:, x0 - 1:x0 + 1] = img[:, x0 - 1:x0 + 1] * (1 - a) + 0.02 * a
    return img


def trans(tr, a, b, t, p):
    p = clamp(p)
    if tr == "louvre":
        A = frame_for(a, t, lerp(1.0, 1.04, p)); B = frame_for(b, t, lerp(1.05, 1.0, p))
        return louvre(A, B, p)
    if tr == "rack":  # B rises from below as a card; A lifts more slowly and dims behind it
        q = ease_io(p)
        A = frame_for(a, t, lerp(1.0, 1.05, q)) * lerp(1, 0.45, q)
        B = frame_for(b, t)
        oy = int((1 - q) * H)
        out = np.roll(A, -int(q * H * 0.3), axis=0)
        if oy < H:
            out[oy:] = B[:H - oy]
            if oy > 0:
                sh = np.linspace(0.55, 1, min(40, oy))[:, None, None]
                out[oy - len(sh):oy] *= sh
                out[oy:oy + 4] = RED
        return out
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
    q = quad(lerp(1.12, 1.2, clamp(u / 5)), 0, 0, lerp(-0.3, 0.3, clamp(u / 5)), 0.02, 0)
    sharp = to_np(Image.fromarray(fr).transform((W, H), Image.QUAD, [c for pt in q for c in pt], Image.BICUBIC))
    bg = blur(sharp, 44) * 0.16
    card = logo_card(u, bg)
    if u < 0.9:                                     # the slats turn from the last shot onto the logo card
        return louvre(sharp, card, ease(u / 0.9) * 0.999 + 0.0005 if u > 0 else 0)
    return card * (1 - ease((u - (END_BEATS * BEAT - 0.6)) / 0.6))


# ----------------------------------------------------------------- assembly
def render_frame(n):
    t = n / FPS
    if t < END_T:
        img = seams(footage(t), t) * VIGN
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




